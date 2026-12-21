"""Per-seed GNN error deltas between input configurations: Pagel's lambda, trait quantiles and LIPA.

Python port of the historical collaborator R analyses (deltas, Pagel's lambda,
quantiles and local Moran's I), reading benchmark predictions through
:mod:`analysis_utils`.

Pipeline (one value per seed, species, trait, bound and contrast)::

    predictions = load_gnn_predictions(results_dir)          # analysis_utils loader + cutoff
    deltas = compute_log_ratio_deltas(predictions)            # Delta = log((|e_ref|+eps)/(|e_new|+eps))
    lam = lambda_by_seed(deltas, tree)  ->  summarize_lambda(lam)
    qnt = quantile_by_seed(deltas)      ->  summarize_quantiles(qnt)
    lipa = lipa_by_seed(deltas, tree)   ->  lipa_species_summary(lipa, p_column=..., threshold=...)

    # seed-mean aggregation: statistics of the delta averaged over seeds
    lambda_seed_mean(deltas, tree)      # lambda + LRT p + seed-bootstrap interval + systematic share
    lipa_seed_mean(deltas, tree)        ->  lipa_seed_mean_summary(table, p_column="p_adj" | "p_adj_all")

    # training variability (notebook 04, section 2b; not cached)
    seed_variability(deltas, tree)      # between-seed Spearman correlation + systematic share per slice
    lambda_by_seed_count(deltas, tree, seed_counts)  # lambda of deltas averaged over k random seeds

``Delta > 0``: the treatment configuration has the lower absolute error;
``eps`` is 1% of the trait-bound IQR of the observed cohort values.

A per-seed delta compares two independently trained networks and is dominated
by training noise (only 12-30% of its variance is systematic across seeds), so
the ``seed_mean`` functions average it over seeds before estimating lambda or
testing LIPA; the ``by_seed`` functions keep the collaborator's per-seed scheme.

Statistical routines follow the R implementations they replace:

* :func:`pagel_lambda` = ``phytools::phylosig(method="lambda", test=TRUE)`` (2.5.x):
  ML over ``[0, maxLambda]`` split into ``niter`` Brent searches, LRT against lambda = 0.
* :func:`lipa_moran` = ``phylosignal::lipaMoran(alternative="two-sided")`` with
  ``adephylo::proxTips(method="patristic")`` weights (1/patristic distance,
  row-normalized, then symmetrized). Permutation p-values use NumPy's RNG, so
  they differ from an R run by Monte Carlo error only.
* Quadrants (hotspot/coldspot/outliers) and the per-slice BH correction follow
  "Moran's I test.R" (z-scored delta against the z-scored row-normalized
  inverse-distance lag).
* Trait quantiles follow ``dplyr::ntile`` (>= 1.1: larger bins first, ties by
  row order).
"""
from __future__ import annotations

import hashlib
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats

import analysis_utils as au
from analysis_utils import AnalysisConsistencyError

# ---------------------------------------------------------------------------
# Constants (defaults of the R scripts)
# ---------------------------------------------------------------------------

EPSILON_IQR_FRACTION = 0.01
N_QUANTILES = 6
P_CUTOFF = 0.05
LIPA_REPS = 9999
# Seed-mean LIPA runs one test per species and slice (12,684 tests): with 9,999 permutations the
# smallest p (1e-4) cannot pass BH over all tests, so the seed-mean test uses 999,999 (2026-12-18).
LIPA_SEED_MEAN_REPS = 999_999
LIPA_RNG_SEED = 20261209
LAMBDA_NITER = 10
SUMMARY_DIRNAME = "analysis_summaries/phylo_delta"

NOT_SIGNIFICANT = "Not Significant"
MIXED_CATEGORY = "Mixed categories (tie)"
NONSIGNIFICANT_POINT = "Non-significant / inconsistent"
LIPA_QUADRANTS = ("High-High (Hotspot)", "Low-Low (Coldspot)", "High-Low (Outlier)", "Low-High (Outlier)")
LIPA_CLASSES = (*LIPA_QUADRANTS, MIXED_CATEGORY, NONSIGNIFICANT_POINT)

SLICE = ["reference", "treatment", "comparison", "trait", "variable"]


# ---------------------------------------------------------------------------
# Phylogeny
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Phylogeny:
    """Tip labels, root-to-MRCA covariance (``ape::vcv.phylo``) and tip depths of a rooted tree."""

    tips: tuple[str, ...]
    vcv: np.ndarray
    fingerprint: str

    @property
    def index(self) -> dict[str, int]:
        return {tip: i for i, tip in enumerate(self.tips)}

    def patristic(self) -> np.ndarray:
        depth = np.diag(self.vcv)
        return depth[:, None] + depth[None, :] - 2.0 * self.vcv

    def subset(self, species) -> tuple[list[str], np.ndarray]:
        """Tips among ``species`` (tree order) and the vcv of the tree pruned to them.

        Like ``ape::drop.tip``, the pruned tree is rooted at the MRCA of the kept tips,
        so depths are measured from that node.
        """
        index = self.index
        keep = [tip for tip in self.tips if tip in set(species)]
        idx = [index[t] for t in keep]
        sub = self.vcv[np.ix_(idx, idx)]
        if len(keep) > 1:
            sub = sub - sub.min()
        return keep, sub


def read_phylogeny(newick: str | Path) -> Phylogeny:
    """Parse a Newick file or string. Duplicate tips or zero patristic distances raise."""
    from Bio import Phylo

    text = Path(newick).read_text() if Path(str(newick)).is_file() else str(newick)
    tree = Phylo.read(io.StringIO(text), "newick")
    tips: list[str] = []
    tip_depth: list[float] = []
    internal: list[tuple[float, list[list[int]]]] = []

    def walk(clade, depth: float) -> list[int]:
        if clade.is_terminal():
            tips.append(str(clade.name))
            tip_depth.append(depth)
            return [len(tips) - 1]
        groups = [walk(child, depth + (child.branch_length or 0.0)) for child in clade.clades]
        internal.append((depth, groups))
        return [i for g in groups for i in g]

    walk(tree.root, 0.0)  # a root edge is ignored, as in vcv.phylo
    if len(set(tips)) != len(tips):
        raise AnalysisConsistencyError("Duplicate tip labels in the phylogeny.")
    n = len(tips)
    vcv = np.zeros((n, n))
    for depth, groups in internal:
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                vcv[np.ix_(groups[a], groups[b])] = depth
                vcv[np.ix_(groups[b], groups[a])] = depth
    vcv[np.diag_indices(n)] = tip_depth
    phylo = Phylogeny(tuple(tips), vcv, hashlib.sha256(text.strip().encode()).hexdigest()[:16])
    dist = phylo.patristic()
    if n > 1 and (dist[~np.eye(n, dtype=bool)] <= 0).any():
        raise AnalysisConsistencyError("Zero patristic distance between distinct tips: inverse-distance weights are undefined.")
    return phylo


def benchmark_tree_path(results_dir: Path = au.DEFAULT_RESULTS_DIR) -> Path:
    """The reconstructed FTOL tree saved by the benchmark (identical across seeds, else raise)."""
    paths = sorted(Path(results_dir).glob("runs/seed_*/baselines/ftol_tree_*.nwk"))
    paths += sorted(Path(results_dir).glob("runs/seed_*/gnn/*/*/ftol_tree_*.nwk"))
    if not paths:
        raise AnalysisConsistencyError(f"No saved ftol_tree_*.nwk below {results_dir}/runs.")
    if len({p.read_bytes() for p in paths}) != 1:
        raise AnalysisConsistencyError(f"Saved FTOL trees differ between runs below {results_dir}.")
    return paths[0]


def is_ultrametric(vcv: np.ndarray, tol: float = np.finfo(float).eps ** 0.5) -> bool:
    """``ape::is.ultrametric`` (option 1): relative spread of root-to-tip depths <= tol."""
    depth = np.diag(vcv)
    return bool((depth.max() - depth.min()) / depth.max() <= tol)


# ---------------------------------------------------------------------------
# Pagel's lambda (phytools::phylosig, method = "lambda", test = TRUE)
# ---------------------------------------------------------------------------

def max_lambda(vcv: np.ndarray) -> float:
    """``phytools:::maxLambda``: tree height / deepest internal node if ultrametric, else 1."""
    if not is_ultrametric(vcv):
        return 1.0
    off = vcv[~np.eye(len(vcv), dtype=bool)]
    return float(np.diag(vcv).max() / off.max())


def _lambda_loglik_factory(vcv: np.ndarray, y: np.ndarray):
    n = len(y)
    d = np.diag(vcv)
    const = -n * np.log(2 * np.pi) / 2
    if np.allclose(d, d[0], rtol=1e-10, atol=0):
        # C_lambda = lambda * C + (1 - lambda) * h * I shares C's eigenvectors.
        evals, evecs = linalg.eigh(vcv)
        py, p1 = evecs.T @ y, evecs.T @ np.ones(n)
        h = d[0]

        def loglik(lam: float) -> float:
            e = lam * evals + (1 - lam) * h
            a = np.sum(p1 * py / e) / np.sum(p1 * p1 / e)
            r = py - a * p1
            q = np.sum(r * r / e)
            sig2 = q / n
            return float(-q / sig2 / 2 + const - (n * np.log(sig2) + np.sum(np.log(e))) / 2)
    else:
        off = vcv - np.diag(d)

        def loglik(lam: float) -> float:
            cl = lam * off + np.diag(d)
            factor = linalg.cho_factor(cl, lower=True)
            ones = np.ones(n)
            a = (ones @ linalg.cho_solve(factor, y)) / (ones @ linalg.cho_solve(factor, ones))
            r = y - a
            q = r @ linalg.cho_solve(factor, r)
            sig2 = q / n
            logdet = 2 * np.sum(np.log(np.diag(factor[0])))
            return float(-q / sig2 / 2 + const - (n * np.log(sig2) + logdet) / 2)
    return loglik


def _maximize_lambda(loglik, maxlam: float, niter: int) -> tuple[float, float]:
    """phytools search: ``niter`` Brent maximizations over consecutive sub-intervals of [0, maxlam]."""
    edges = np.linspace(0.0, maxlam, niter + 1)
    tol = np.finfo(float).eps ** 0.25  # R optimize() default
    best = None
    for lo, hi in zip(edges[:-1], edges[1:]):
        fit = optimize.minimize_scalar(lambda t: -loglik(t), bounds=(lo, hi), method="bounded",
                                       options={"xatol": tol})
        if best is None or -fit.fun > best[1]:
            best = (float(fit.x), float(-fit.fun))
    return best


def pagel_lambda(vcv: np.ndarray, y: np.ndarray, niter: int = LAMBDA_NITER) -> dict[str, float]:
    """ML Pagel's lambda and likelihood-ratio p-value against lambda = 0."""
    y = np.asarray(y, dtype=float)
    loglik = _lambda_loglik_factory(np.asarray(vcv, dtype=float), y)
    lam, logl = _maximize_lambda(loglik, max_lambda(vcv), niter)
    logl0 = loglik(0.0)
    p = float(stats.chi2.sf(2 * (logl - logl0), df=1))
    return {"Lambda": lam, "logL": logl, "logL0": logl0, "p_value": p}


class _BootstrapLambda:
    """Fast ML lambda for many response vectors on one tree (bootstrap replicates).

    Tip depths are set to their mean, which removes the ~1e-8 relative
    non-ultrametricity of the FTOL tree and lets one eigendecomposition serve
    every replicate; ``maxlam`` is taken from the exact tree so the search
    interval matches :func:`pagel_lambda`. Larger depth spreads raise.
    """

    def __init__(self, vcv: np.ndarray, maxlam: float, niter: int = LAMBDA_NITER):
        d = np.diag(vcv)
        if (d.max() - d.min()) / d.mean() > 1e-6:
            raise AnalysisConsistencyError("Bootstrap lambda needs an (almost) ultrametric tree.")
        c = vcv.copy()
        np.fill_diagonal(c, d.mean())
        self.h, self.maxlam, self.niter = d.mean(), maxlam, niter
        self.evals, self.evecs = linalg.eigh(c)
        self.p1 = self.evecs.T @ np.ones(len(d))

    def fit(self, y: np.ndarray) -> float:
        n, py, p1 = len(y), self.evecs.T @ y, self.p1

        def loglik(lam: float) -> float:
            e = lam * self.evals + (1 - lam) * self.h
            a = np.sum(p1 * py / e) / np.sum(p1 * p1 / e)
            r = py - a * p1
            q = np.sum(r * r / e)
            return float(-n / 2 - n * np.log(2 * np.pi) / 2 - (n * np.log(q / n) + np.sum(np.log(e))) / 2)
        return _maximize_lambda(loglik, self.maxlam, self.niter)[0]


# ---------------------------------------------------------------------------
# Local Moran's I (phylosignal::lipaMoran) and quadrants
# ---------------------------------------------------------------------------

def proximity_patristic(dist: np.ndarray) -> np.ndarray:
    """``adephylo::proxTips(method="patristic")``: 1/d, zero diagonal, row-normalized, symmetrized."""
    with np.errstate(divide="ignore"):
        prox = 1.0 / dist
    np.fill_diagonal(prox, 0.0)
    prox = prox / prox.sum(axis=1, keepdims=True)
    return 0.5 * (prox + prox.T)


def lipa_moran(x: np.ndarray, weights: np.ndarray, reps: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Local Moran's I per tip and two-sided permutation p-values (full random permutations)."""
    xc = np.asarray(x, dtype=float) - np.mean(x)
    s2 = np.var(xc, ddof=1)
    lipa = (weights @ xc) * xc / s2
    perm = rng.permuted(np.broadcast_to(xc, (reps, len(xc))), axis=1)
    lipa_perm = (perm @ weights.T) * perm / s2
    centre = lipa_perm.mean(axis=0)
    exceed = (np.abs(lipa_perm - centre) >= np.abs(lipa - centre)).sum(axis=0)
    return lipa, (exceed + 1) / (reps + 1)


def lipa_quadrants(x: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Quadrant of the z-scored value against its z-scored row-normalized inverse-distance lag."""
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore"):
        inv = 1.0 / dist
    np.fill_diagonal(inv, 0.0)
    rows = inv.sum(axis=1, keepdims=True)
    inv = inv / np.where(rows == 0, 1.0, rows)
    z = (x - x.mean()) / x.std(ddof=1)
    lag = inv @ x
    zl = (lag - lag.mean()) / lag.std(ddof=1)
    out = np.full(len(x), NOT_SIGNIFICANT, dtype=object)
    out[(z > 0) & (zl > 0)] = LIPA_QUADRANTS[0]
    out[(z < 0) & (zl < 0)] = LIPA_QUADRANTS[1]
    out[(z > 0) & (zl < 0)] = LIPA_QUADRANTS[2]
    out[(z < 0) & (zl > 0)] = LIPA_QUADRANTS[3]
    return out


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """``p.adjust(method="BH")``."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)[::-1]
    ranked = p[order] * n / np.arange(n, 0, -1)
    adjusted = np.minimum(1.0, np.minimum.accumulate(ranked))
    out = np.empty(n)
    out[order] = adjusted
    return out


# ---------------------------------------------------------------------------
# Predictions -> per-seed log error-ratio deltas
# ---------------------------------------------------------------------------

def load_gnn_predictions(results_dir: Path = au.DEFAULT_RESULTS_DIR, *, apply_cutoff: bool = True,
                         seeds=None) -> pd.DataFrame:
    """Original-scale GNN predictions of all four configurations, checked by analysis_utils.

    With ``apply_cutoff`` the evaluation cutoff of notebooks 01/03
    (:func:`analysis_utils.apply_evaluation_cutoff`) is applied first.
    """
    predictions = au.load_benchmark_predictions(results_dir, include_baselines=False)
    predictions = predictions.loc[predictions["model"] == "gnn"]
    if seeds is not None:
        missing = sorted(set(seeds) - set(predictions["seed"]))
        if missing:
            raise AnalysisConsistencyError(f"Requested seeds without complete GNN runs: {missing}")
        predictions = predictions.loc[predictions["seed"].isin(seeds)]
    configs = predictions.groupby("seed")["configuration_id"].nunique()
    if (configs != len(au.CONFIGURATION_ORDER)).any():
        raise AnalysisConsistencyError(f"Seeds without all four GNN configurations: {configs[configs != 4].index.tolist()}")
    if apply_cutoff:
        predictions = au.apply_evaluation_cutoff(predictions)
    return predictions.reset_index(drop=True)


def observed_values(predictions: pd.DataFrame) -> pd.DataFrame:
    """One observed value per species, trait and bound; must be identical across seeds and runs."""
    obs = predictions.loc[predictions["observed"].notna(), ["species", "trait", "variable", "observed"]]
    spread = obs.groupby(["species", "trait", "variable"])["observed"].agg(["min", "max"])
    if not np.allclose(spread["min"], spread["max"], rtol=1e-9, atol=0):
        raise AnalysisConsistencyError("Observed values differ between seeds or runs.")
    return spread["min"].rename("observed").reset_index()


def epsilon_table(observed: pd.DataFrame, fraction: float = EPSILON_IQR_FRACTION) -> pd.DataFrame:
    """Offset per trait and bound: ``fraction`` x IQR, else x median |value|, else 1e-6."""
    rows = []
    for (trait, variable), g in observed.groupby(["trait", "variable"]):
        v = g["observed"].to_numpy(dtype=float)
        iqr = np.subtract(*np.percentile(v, [75, 25]))
        med = np.median(np.abs(v))
        eps = fraction * iqr if iqr > 0 else (fraction * med if med > 0 else 1e-6)
        rows.append({"trait": trait, "variable": variable, "IQR": iqr, "median_abs": med, "epsilon": eps})
    return pd.DataFrame(rows)


def compute_log_ratio_deltas(predictions: pd.DataFrame, contrasts=au.CONFIGURATION_CONTRASTS,
                             fraction: float = EPSILON_IQR_FRACTION) -> pd.DataFrame:
    """Per seed x species x trait x bound x contrast: ``log((|e_ref| + eps) / (|e_new| + eps))``.

    Only evaluated cells (held-out, observed) enter; each species has one
    out-of-fold prediction per seed and configuration.
    """
    cells = predictions.loc[predictions["evaluated"].astype(bool)]
    eps = epsilon_table(observed_values(predictions), fraction)
    errors = (cells.assign(abs_error=(cells["predicted"] - cells["observed"]).abs())
              .pivot_table(index=["seed", "species", "trait", "variable", "observed"],
                           columns="configuration_id", values="abs_error", aggfunc="first")
              .reset_index()
              .merge(eps[["trait", "variable", "epsilon"]], on=["trait", "variable"], how="left", validate="many_to_one"))
    frames = []
    for reference, treatment in contrasts:
        pair = errors.dropna(subset=[reference, treatment])
        if len(pair) != len(errors):
            raise AnalysisConsistencyError(f"Configurations {reference}/{treatment} are evaluated on different cells.")
        frames.append(pd.DataFrame({
            "seed": pair["seed"], "species": pair["species"], "trait": pair["trait"], "variable": pair["variable"],
            "reference": reference, "treatment": treatment, "comparison": au.contrast_label(reference, treatment),
            "observed": pair["observed"], "epsilon": pair["epsilon"],
            "abs_error_reference": pair[reference], "abs_error_treatment": pair[treatment],
            "delta": np.log((pair[reference] + pair["epsilon"]) / (pair[treatment] + pair["epsilon"])),
        }))
    deltas = pd.concat(frames, ignore_index=True)
    if not np.isfinite(deltas["delta"]).all():
        raise AnalysisConsistencyError("Non-finite log error-ratio deltas.")
    return deltas


def add_display_labels(frame: pd.DataFrame) -> pd.DataFrame:
    """Columns used by the figures: Comparison, Trait, Trait_Display, Bound (canonical labels)."""
    out = frame.copy()
    out.insert(0, "Comparison", out["comparison"])
    out.insert(1, "Trait", out["trait"])
    out.insert(2, "Trait_Display", out["trait"].map(au.TRAIT_LABELS))
    out.insert(3, "Bound", out["variable"].map(au.BOUND_LABELS))
    return out


def _slices(deltas: pd.DataFrame):
    return deltas.groupby([*SLICE, "seed"], sort=True)


# ---------------------------------------------------------------------------
# Pagel's lambda per seed
# ---------------------------------------------------------------------------

def lambda_by_seed(deltas: pd.DataFrame, tree: Phylogeny, niter: int = LAMBDA_NITER) -> pd.DataFrame:
    rows = []
    for key, g in _slices(deltas):
        species, vcv = tree.subset(g["species"])
        x = g.set_index("species").loc[species, "delta"].to_numpy(dtype=float)
        row = dict(zip([*SLICE, "seed"], key), N_Species=len(x))
        if len(x) < 3 or np.std(x) == 0:
            row.update(Lambda=np.nan, logL=np.nan, logL0=np.nan, p_value=np.nan)
        else:
            row.update(pagel_lambda(vcv, x, niter))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_lambda(by_seed: pd.DataFrame, p_cutoff: float = P_CUTOFF) -> pd.DataFrame:
    g = by_seed.groupby(SLICE, sort=False)
    out = g.agg(N_Seeds_Total=("seed", "size"), N_Seeds_Valid=("Lambda", "count"),
                Mean_Lambda=("Lambda", "mean"), SD_Lambda=("Lambda", "std"),
                Median_p_value=("p_value", "median"), Mean_N_Species=("N_Species", "mean")).reset_index()
    out["SE_Lambda"] = out["SD_Lambda"] / np.sqrt(out["N_Seeds_Valid"])
    sig = by_seed.dropna(subset=["p_value"]).assign(sig=lambda d: d["p_value"] < p_cutoff)
    out = out.merge(sig.groupby(SLICE)["sig"].mean().rename("Proportion_Significant").reset_index(), on=SLICE, how="left")
    return add_display_labels(out)


def seed_matrix(group: pd.DataFrame, tips) -> tuple[list[str], np.ndarray]:
    """Species (tree order) x seed matrix of one slice's deltas; species absent from ``tips`` are dropped."""
    wide = group.pivot(index="species", columns="seed", values="delta")
    species = [t for t in tips if t in wide.index]
    return species, wide.loc[species].to_numpy(dtype=float)


def systematic_share(matrix: np.ndarray) -> float:
    """Share of a species' delta variance that is systematic across seeds (one-way random-effects ICC).

    ``(var_between - var_within / S) / (var_between - var_within / S + var_within)``,
    with ``var_between`` the variance of the species means over ``S`` seeds.
    """
    s = np.sum(~np.isnan(matrix), axis=1).mean()
    within = np.nanmean(np.nanvar(matrix, axis=1, ddof=1))
    between = np.nanvar(np.nanmean(matrix, axis=1), ddof=1) - within / s
    return float(between / (between + within))


def lambda_seed_mean(deltas: pd.DataFrame, tree: Phylogeny, niter: int = LAMBDA_NITER, n_boot: int = 1000,
                     boot_seed: int = LIPA_RNG_SEED, ci: float = 0.95) -> pd.DataFrame:
    """Pagel's lambda of the per-species delta averaged over seeds, one estimate per slice.

    Averaging over seeds removes the training noise of the two GNN fits that a
    per-seed delta contains, so lambda describes the systematic part of the
    improvement. ``Lambda`` and ``p_value`` (LRT against 0) are exact
    (:func:`pagel_lambda`); ``Lambda_Low``/``Lambda_High`` are percentile
    intervals over ``n_boot`` resamplings of the seeds (with replacement).
    """
    rng = np.random.default_rng(boot_seed)
    rows = []
    for key, g in deltas.groupby(SLICE, sort=True):
        species, mat = seed_matrix(g, tree.tips)
        _, vcv = tree.subset(species)
        mean = np.nanmean(mat, axis=1)
        row = dict(zip(SLICE, key), N_Species=len(species), N_Seeds=mat.shape[1],
                   Systematic_Share=systematic_share(mat))
        row.update(pagel_lambda(vcv, mean, niter))
        if n_boot:
            fast = _BootstrapLambda(vcv, max_lambda(vcv), niter)
            draws = rng.integers(0, mat.shape[1], size=(n_boot, mat.shape[1]))
            boots = np.array([fast.fit(np.nanmean(mat[:, d], axis=1)) for d in draws])
            row["Lambda_Low"], row["Lambda_High"] = np.quantile(boots, [(1 - ci) / 2, (1 + ci) / 2])
        rows.append(row)
    return add_display_labels(pd.DataFrame(rows))


def between_seed_correlation(matrix: np.ndarray) -> float:
    """Mean pairwise Spearman correlation of the species deltas between seeds (columns of ``matrix``).

    Near 0: the species ranking of the improvement is not reproduced by
    another training seed; near 1: every seed gives the same ranking.
    """
    corr = pd.DataFrame(matrix).corr(method="spearman").to_numpy()
    return float(np.nanmean(corr[np.triu_indices_from(corr, k=1)]))


def seed_variability(deltas: pd.DataFrame, tree: Phylogeny) -> pd.DataFrame:
    """Per slice: ``Systematic_Share`` (ICC) and ``Between_Seed_Spearman`` of the tree species' deltas."""
    rows = []
    for key, g in deltas.groupby(SLICE, sort=True):
        _, mat = seed_matrix(g, tree.tips)
        rows.append(dict(zip(SLICE, key), N_Seeds=mat.shape[1], Systematic_Share=systematic_share(mat),
                         Between_Seed_Spearman=between_seed_correlation(mat)))
    return add_display_labels(pd.DataFrame(rows))


def lambda_by_seed_count(deltas: pd.DataFrame, tree: Phylogeny, seed_counts, n_rep: int = 200,
                         rng_seed: int = LIPA_RNG_SEED, niter: int = LAMBDA_NITER) -> pd.DataFrame:
    """Pagel's lambda of the delta averaged over random subsets of ``k`` seeds, for each ``k``.

    For every slice of ``deltas`` and every ``k`` in ``seed_counts``, ``n_rep``
    subsets of ``k`` seeds are drawn without replacement (a single one when
    ``k`` equals the number of seeds) and lambda is fitted to the species
    means with the fast fit used for the bootstrap (:class:`_BootstrapLambda`).
    ``k = 1`` is the per-seed analysis; the spread across replicates shows
    how much lambda depends on which seeds were trained.
    """
    rng = np.random.default_rng(rng_seed)
    rows = []
    for key, g in deltas.groupby(SLICE, sort=True):
        species, mat = seed_matrix(g, tree.tips)
        _, vcv = tree.subset(species)
        fast = _BootstrapLambda(vcv, max_lambda(vcv), niter)
        n_seeds = mat.shape[1]
        for k in seed_counts:
            if not 1 <= k <= n_seeds:
                raise ValueError(f"Seed count {k} outside 1..{n_seeds}")
            reps = 1 if k == n_seeds else n_rep
            for r in range(reps):
                cols = rng.choice(n_seeds, size=k, replace=False)
                rows.append(dict(zip(SLICE, key), N_Seeds_Used=k, Replicate=r,
                                 Lambda=fast.fit(np.nanmean(mat[:, cols], axis=1))))
    return add_display_labels(pd.DataFrame(rows))


# ---------------------------------------------------------------------------
# Trait quantiles
# ---------------------------------------------------------------------------

def ntile(values: np.ndarray, n: int) -> np.ndarray:
    """``dplyr::ntile`` (>= 1.1): bins by row number (ties in input order), larger bins first."""
    values = np.asarray(values, dtype=float)
    out = np.full(len(values), np.nan)
    ok = ~np.isnan(values)
    length = int(ok.sum())
    if length == 0:
        return out
    order = np.argsort(values[ok], kind="stable")
    x = np.empty(length)
    x[order] = np.arange(1, length + 1)
    n_larger = length % n
    larger, smaller = int(np.ceil(length / n)), int(np.floor(length / n))
    threshold = larger * n_larger
    bins = np.where(x <= threshold, (x + larger - 1) // larger,
                    (x - threshold + smaller - 1) // max(smaller, 1) + n_larger)
    out[ok] = bins
    return out


def observed_quantiles(observed: pd.DataFrame, n_quantiles: int = N_QUANTILES) -> pd.DataFrame:
    parts = []
    for _, g in observed.sort_values(["trait", "variable", "species"]).groupby(["trait", "variable"], sort=False):
        parts.append(g.assign(Quantile=ntile(g["observed"].to_numpy(), n_quantiles).astype(int)))
    return pd.concat(parts, ignore_index=True)


def quantile_by_seed(deltas: pd.DataFrame, n_quantiles: int = N_QUANTILES) -> pd.DataFrame:
    quantiles = observed_quantiles(deltas[["species", "trait", "variable", "observed"]].drop_duplicates(), n_quantiles)
    merged = deltas.merge(quantiles[["species", "trait", "variable", "Quantile"]],
                          on=["species", "trait", "variable"], how="inner", validate="many_to_one")
    return (merged.groupby([*SLICE, "Quantile", "seed"])["delta"]
            .agg(Mean_Delta_Seed="mean", SD_Delta_Seed="std", N_Species_Seed="count").reset_index())


def summarize_quantiles(by_seed: pd.DataFrame) -> pd.DataFrame:
    keys = [*SLICE, "Quantile"]
    out = (by_seed.groupby(keys, sort=False)
           .agg(N_Seeds_Total=("seed", "size"), N_Seeds_Valid=("Mean_Delta_Seed", "count"),
                Mean_Delta=("Mean_Delta_Seed", "mean"), SD_Delta=("Mean_Delta_Seed", "std"),
                Mean_N_Species=("N_Species_Seed", "mean")).reset_index())
    out["SE_Delta"] = out["SD_Delta"] / np.sqrt(out["N_Seeds_Valid"])
    return add_display_labels(out)


# ---------------------------------------------------------------------------
# LIPA per seed, consistency across seeds
# ---------------------------------------------------------------------------

def lipa_by_seed(deltas: pd.DataFrame, tree: Phylogeny, reps: int = LIPA_REPS, rng_seed: int = LIPA_RNG_SEED,
                 progress: bool = False) -> pd.DataFrame:
    """Local Moran's I, permutation p-value, BH-adjusted p (within each slice) and quadrant per species."""
    rng = np.random.default_rng(rng_seed)
    dist_full = tree.patristic()
    index = tree.index
    frames = []
    groups = list(_slices(deltas))
    start = time.time()
    for i, (key, g) in enumerate(groups):
        species = [t for t in tree.tips if t in set(g["species"])]
        x = g.set_index("species").loc[species, "delta"].to_numpy(dtype=float)
        frame = pd.DataFrame(dict(zip([*SLICE, "seed"], key)), index=range(len(species)))
        frame["species"], frame["delta"] = species, x
        if len(x) < 3 or np.std(x) == 0:
            frame["Local_I"], frame["p_value"], frame["Raw_Quad"] = np.nan, 1.0, NOT_SIGNIFICANT
        else:
            idx = [index[s] for s in species]
            dist = dist_full[np.ix_(idx, idx)]
            frame["Local_I"], frame["p_value"] = lipa_moran(x, proximity_patristic(dist), reps, rng)
            frame["Raw_Quad"] = lipa_quadrants(x, dist)
        frame["p_adj"] = bh_adjust(frame["p_value"].to_numpy())
        frames.append(frame)
        if progress and ((i + 1) % 200 == 0 or i + 1 == len(groups)):
            print(f"LIPA slice {i + 1}/{len(groups)} ({time.time() - start:.0f} s)")
    return pd.concat(frames, ignore_index=True)


def lipa_species_summary(per_seed: pd.DataFrame, *, p_column: str = "p_adj", p_cutoff: float = P_CUTOFF,
                         threshold: float = 0.80) -> pd.DataFrame:
    """One row per contrast x trait x bound x species with its across-seed consistency.

    A species is *consistent* when it falls in the same significant quadrant
    (``p_column < p_cutoff``) in at least ``threshold`` of the seeds in which it
    was evaluated; several qualifying quadrants become ``Mixed categories (tie)``.
    ``Median_p`` is the across-seed median of ``p_column``: a descriptive
    summary, not a pooled test.
    """
    if p_column not in ("p_adj", "p_value"):
        raise ValueError("p_column must be 'p_adj' (BH within slice) or 'p_value' (unadjusted)")
    keys = [*SLICE, "species"]
    work = per_seed.assign(Category=np.where((per_seed[p_column] < p_cutoff) & (per_seed["Raw_Quad"] != NOT_SIGNIFICANT),
                                             per_seed["Raw_Quad"], NOT_SIGNIFICANT))
    summary = (work.groupby(keys, sort=False)
               .agg(N_Evaluable_Seeds=("seed", "nunique"), Mean_Delta=("delta", "mean"), SD_Delta=("delta", "std"),
                    Mean_Local_I=("Local_I", "mean"), Median_p=(p_column, "median"),
                    N_Seeds_Significant=("Category", lambda c: int((c != NOT_SIGNIFICANT).sum())))
               .reset_index())
    counts = (work.loc[work["Category"] != NOT_SIGNIFICANT].groupby([*keys, "Category"])["seed"].nunique()
              .rename("N_Seeds_In_Category").reset_index()
              .merge(summary[[*keys, "N_Evaluable_Seeds"]], on=keys))
    counts["Consistency_Proportion"] = counts["N_Seeds_In_Category"] / counts["N_Evaluable_Seeds"]
    hits = counts.loc[counts["Consistency_Proportion"] >= threshold]
    hits = (hits.groupby(keys, sort=False)
            .agg(Consistent_Category=("Category", lambda c: c.iloc[0] if len(c) == 1 else MIXED_CATEGORY),
                 N_Seeds_In_Category=("N_Seeds_In_Category", "max"),
                 Consistency_Proportion=("Consistency_Proportion", "max")).reset_index())
    out = summary.merge(hits, on=keys, how="left")
    out["Is_Consistent"] = out["Consistent_Category"].notna()
    out["Plot_Category"] = out["Consistent_Category"].fillna(NONSIGNIFICANT_POINT)
    out["Consistency_Percent"] = 100 * out["Consistency_Proportion"]
    out["Is_Hit"], out["P_Plot"] = out["Is_Consistent"], out["Median_p"]
    out.attrs.update(p_column=p_column, p_cutoff=p_cutoff, threshold=threshold)
    return add_display_labels(out)


def lipa_seed_mean(deltas: pd.DataFrame, tree: Phylogeny, reps: int = LIPA_SEED_MEAN_REPS,
                   rng_seed: int = LIPA_RNG_SEED) -> pd.DataFrame:
    """One LIPA test per species and slice on the delta averaged over seeds.

    ``p_adj``: BH within the slice (species of one contrast x trait x bound);
    ``p_adj_all``: BH over every test of the table (all contrasts, traits and bounds).
    """
    rng = np.random.default_rng(rng_seed)
    dist_full, index = tree.patristic(), tree.index
    frames = []
    for key, g in deltas.groupby(SLICE, sort=True):
        species, mat = seed_matrix(g, tree.tips)
        x = np.nanmean(mat, axis=1)
        frame = pd.DataFrame(dict(zip(SLICE, key)), index=range(len(species)))
        frame["species"], frame["Mean_Delta"] = species, x
        frame["SD_Delta"], frame["N_Seeds"] = np.nanstd(mat, axis=1, ddof=1), np.sum(~np.isnan(mat), axis=1)
        if len(x) < 3 or np.std(x) == 0:
            frame["Local_I"], frame["p_value"], frame["Raw_Quad"] = np.nan, 1.0, NOT_SIGNIFICANT
        else:
            idx = [index[s] for s in species]
            dist = dist_full[np.ix_(idx, idx)]
            frame["Local_I"], frame["p_value"] = lipa_moran(x, proximity_patristic(dist), reps, rng)
            frame["Raw_Quad"] = lipa_quadrants(x, dist)
        frame["p_adj"] = bh_adjust(frame["p_value"].to_numpy())
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    out["p_adj_all"] = bh_adjust(out["p_value"].to_numpy())
    return out


def lipa_seed_mean_summary(table: pd.DataFrame, *, p_column: str = "p_adj", p_cutoff: float = P_CUTOFF) -> pd.DataFrame:
    """Species retained when the seed-mean LIPA test is significant (``p_column < p_cutoff``) in a non-null quadrant."""
    if p_column not in ("p_adj", "p_adj_all", "p_value"):
        raise ValueError("p_column must be 'p_adj' (BH within slice), 'p_adj_all' (BH over all tests) or 'p_value'")
    out = table.copy()
    hit = (out[p_column] < p_cutoff) & (out["Raw_Quad"] != NOT_SIGNIFICANT)
    out["Is_Hit"] = hit
    out["Plot_Category"] = np.where(hit, out["Raw_Quad"], NONSIGNIFICANT_POINT)
    out["P_Plot"] = out[p_column]
    out["Consistency_Percent"] = np.nan
    out.attrs.update(p_column=p_column, p_cutoff=p_cutoff)
    return add_display_labels(out)


# ---------------------------------------------------------------------------
# End-to-end with on-disk cache
# ---------------------------------------------------------------------------

def _frame_hash(frame: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()).hexdigest()[:16]


AGGREGATIONS = ("per_seed", "seed_mean")


def run_phylo_delta_analysis(results_dir: Path = au.DEFAULT_RESULTS_DIR, *, out_dir: Path | None = None,
                             apply_cutoff: bool = True, seeds=None, aggregations=AGGREGATIONS,
                             lipa_reps: int = LIPA_REPS, lipa_seed_mean_reps: int = LIPA_SEED_MEAN_REPS,
                             rng_seed: int = LIPA_RNG_SEED,
                             n_quantiles: int = N_QUANTILES, n_boot: int = 1000,
                             force: bool = False, progress: bool = True) -> dict[str, pd.DataFrame]:
    """Compute (or reload) the delta, lambda, quantile and LIPA tables of a benchmark.

    ``aggregations``: ``"per_seed"`` (statistic per seed, then summarized across
    seeds: ``lambda_by_seed``, ``lipa_by_seed``) and/or ``"seed_mean"`` (statistic
    of the delta averaged over seeds: ``lambda_seed_mean``, ``lipa_seed_mean``).
    ``lipa_reps`` sets the permutations of the per-seed LIPA tests, ``lipa_seed_mean_reps``
    those of the seed-mean tests. Quantile tables are always computed. Tables go to
    ``<results_dir>/analysis_summaries/phylo_delta`` with ``metadata.json``; a
    table is reloaded when the shared inputs (seeds, cutoff, tree, delta hash)
    and its own parameters are unchanged, otherwise recomputed.
    """
    unknown = set(aggregations) - set(AGGREGATIONS)
    if unknown:
        raise ValueError(f"Unknown aggregations {sorted(unknown)}; choose from {AGGREGATIONS}")
    results_dir = Path(results_dir)
    out_dir = Path(out_dir) if out_dir is not None else results_dir / SUMMARY_DIRNAME
    predictions = load_gnn_predictions(results_dir, apply_cutoff=apply_cutoff, seeds=seeds)
    deltas = compute_log_ratio_deltas(predictions)
    tree_path = benchmark_tree_path(results_dir)
    tree = read_phylogeny(tree_path)
    base = {
        "results_dir": str(results_dir.resolve()), "seeds": sorted(int(s) for s in deltas["seed"].unique()),
        "contrasts": [list(c) for c in au.CONFIGURATION_CONTRASTS], "apply_cutoff": apply_cutoff,
        "n_cutoff_cells": int(predictions.get("cutoff_applied", pd.Series(dtype=bool)).sum()),
        "epsilon_fraction_of_iqr": EPSILON_IQR_FRACTION,
        "tree": str(tree_path.relative_to(results_dir)), "tree_fingerprint": tree.fingerprint,
        "n_tree_tips": len(tree.tips), "deltas_hash": _frame_hash(deltas),
    }
    lipa = {"lipa_reps": lipa_reps, "lipa_rng_seed": rng_seed}
    specs = {"quantile_by_seed": ({"n_quantiles": n_quantiles}, lambda: quantile_by_seed(deltas, n_quantiles))}
    if "per_seed" in aggregations:
        specs["lambda_by_seed"] = ({"lambda_niter": LAMBDA_NITER}, lambda: lambda_by_seed(deltas, tree))
        specs["lipa_by_seed"] = (lipa, lambda: lipa_by_seed(deltas, tree, reps=lipa_reps, rng_seed=rng_seed,
                                                            progress=progress))
    if "seed_mean" in aggregations:
        specs["lambda_seed_mean"] = ({"lambda_niter": LAMBDA_NITER, "n_boot": n_boot, "boot_seed": rng_seed},
                                     lambda: lambda_seed_mean(deltas, tree, n_boot=n_boot, boot_seed=rng_seed))
        specs["lipa_seed_mean"] = ({"lipa_reps": lipa_seed_mean_reps, "lipa_rng_seed": rng_seed},
                                   lambda: lipa_seed_mean(deltas, tree, reps=lipa_seed_mean_reps, rng_seed=rng_seed))
    meta_path = out_dir / "metadata.json"
    stored = json.loads(meta_path.read_text()) if meta_path.is_file() and not force else {}
    if stored.get("base") != base:
        stored = {"base": base, "tables": {}}
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {"deltas": deltas}
    for name, (params, compute) in specs.items():
        path = out_dir / f"{name}.parquet"
        if stored["tables"].get(name, {}).get("params") == params and path.is_file():
            tables[name] = pd.read_parquet(path)
            continue
        start = time.time()
        tables[name] = compute()
        tables[name].to_parquet(path, index=False)
        stored["tables"][name] = {"params": params, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                  "seconds": round(time.time() - start)}
        if progress:
            print(f"{name}: computed in {time.time() - start:.0f} s")
    deltas.to_parquet(out_dir / "deltas.parquet", index=False)
    tables["quantile_summary"] = summarize_quantiles(tables["quantile_by_seed"])
    tables["quantile_summary"].to_csv(out_dir / "quantile_summary.csv", index=False)
    if "lambda_by_seed" in tables:
        tables["lambda_summary"] = summarize_lambda(tables["lambda_by_seed"])
        tables["lambda_summary"].to_csv(out_dir / "lambda_summary.csv", index=False)
    if "lambda_seed_mean" in tables:
        tables["lambda_seed_mean"].to_csv(out_dir / "lambda_seed_mean.csv", index=False)
    meta_path.write_text(json.dumps(stored, indent=2))
    tables["metadata"] = {**base, "tables": stored["tables"]}
    return tables
