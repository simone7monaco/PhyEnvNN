"""Shared naming, ordering, loading and consistency checks for the analysis notebooks.

Single source of truth for how traits, bounds, input configurations and models
are named and ordered in every notebook, table and figure, and for how
benchmark predictions are loaded, checked and scored.

Consistency checks raise an exception: an unknown model directory,
an unexpected label, normalized predictions, mismatched folds or observed
values, or a species set that differs from the expected tree coverage stop the
analysis before a table can be produced.

Typical use in a notebook::

    from analysis_utils import load_benchmark_predictions, baseline_comparison_cells, global_metrics
    predictions = load_benchmark_predictions(results_dir)
    cells = baseline_comparison_cells(predictions, models=...)
    metrics = global_metrics(cells, scales=cohort_scales(predictions))
"""
from __future__ import annotations

import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Project location
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = PROJECT_ROOT / "results"
DEFAULT_RESULTS_DIR = RESULTS_ROOT / "benchmark_results_gnn_v2"
GROUPED_RESULTS_DIR = RESULTS_ROOT / "benchmark_results_grouped"
DEFAULT_TRAITS_FILE = PROJECT_ROOT / "data" / "Ferns" / "FernTraits.xlsx"
PAPER_ROOT = PROJECT_ROOT / "Paper"


def find_project_root(start: Path | None = None) -> Path:
    """Locate the repository root from a notebook working directory and make it importable."""
    start = Path.cwd() if start is None else Path(start)
    for parent in (start, *start.parents):
        if (parent / "analysis_utils.py").is_file():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            return parent
    raise FileNotFoundError(f"Could not locate analysis_utils.py from {start}")


# ---------------------------------------------------------------------------
# Canonical names and orderings
# ---------------------------------------------------------------------------

TRAIT_ORDER = ("Alt", "Ferstipe", "SterileStipe", "FertileFrond", "SterileFrond", "Spore")
TRAIT_LABELS = {
    "Alt": "Altitude range",
    "Ferstipe": "Fertile stipe length",
    "SterileStipe": "Sterile stipe length",
    "FertileFrond": "Fertile frond length",
    "SterileFrond": "Sterile frond length",
    "Spore": "Spore size",
}

# Table 1 uses the manuscript's historical presentation order.
MANUSCRIPT_TRAIT_ORDER = ("Alt", "Ferstipe", "FertileFrond", "Spore", "SterileFrond", "SterileStipe")
MANUSCRIPT_BOUND_ORDER = ("max", "min")
MANUSCRIPT_MODEL_ORDER = ("training_mean", "training_median", "phylo_nn", "phylo_knn", "mice", "rphylopars_bm", "missforest", "random_forest", "xgboost", "mlp", "gnn")

BOUND_ORDER = ("min", "max")
BOUND_LABELS = {"min": "Minimum value", "max": "Maximum value"}
BOUND_SHORT_LABELS = {"min": "min", "max": "max"}

# Benchmark directory name -> configuration id (shared by GNN and covariate baselines).
CONFIGURATION_DIRS = {
    "no_env_no_phylo": "baseline",
    "env_only": "environment",
    "phylo_only": "phylogeny",
    "env_phylo": "full",
}
CONFIGURATION_ORDER = ("baseline", "environment", "phylogeny", "full")
CONFIGURATION_LABELS = {
    "baseline": "No additional inputs",
    "environment": "Environment only",
    "phylogeny": "Phylogeny only",
    "full": "Environment + phylogeny",
}
# Short labels used by the R lambda/LIPA/quantile summaries.
CONFIGURATION_SHORT_LABELS = {
    "baseline": "Base",
    "environment": "Env",
    "phylogeny": "Phylo",
    "full": "Phylo_Env",
}
CONFIGURATION_INPUTS = {
    "baseline": (False, False),
    "environment": (True, False),
    "phylogeny": (False, True),
    "full": (True, True),
}


def configuration_from_inputs(use_env: bool, use_phylo: bool) -> str:
    return {inputs: config for config, inputs in CONFIGURATION_INPUTS.items()}[(bool(use_env), bool(use_phylo))]


def contrast_label(reference: str, treatment: str, short: bool = True) -> str:
    labels = CONFIGURATION_SHORT_LABELS if short else CONFIGURATION_LABELS
    return f"{labels[reference]} → {labels[treatment]}"


# (reference, treatment) contrasts of the GNN error-delta analyses (Pagel's lambda,
# trait quantiles, LIPA; ablations/phylo_delta_analysis.py), in display order.
CONFIGURATION_CONTRASTS = (
    ("baseline", "environment"),
    ("baseline", "phylogeny"),
    ("environment", "phylogeny"),
    ("phylogeny", "full"),
    ("environment", "full"),
    ("baseline", "full"),
)


# Contrasts and column order of the manuscript's input ablation heatmap.
INPUT_ABLATION_CONTRASTS = (
    ("Environment without phylogeny", "baseline", "environment"),
    ("Environment with phylogeny", "phylogeny", "full"),
    ("Phylogeny without environment", "baseline", "phylogeny"),
    ("Phylogeny with environment", "environment", "full"),
    ("Phylogeny and environment vs. baseline", "baseline", "full"),
)


# Spatial-resolution sensitivity (benchmark_results_spatial): spectral location clusters and the
# k of the location kNN graph. The reference is the benchmark graph (50 clusters, 6 neighbours).
SPATIAL_SETTINGS = {
    "cl50_sk6": (50, 6),
    "cl20_sk6": (20, 6),
    "cl75_sk6": (75, 6),
    "cl100_sk6": (100, 6),
    "cl50_sk3": (50, 3),
    "cl50_sk9": (50, 9),
    "cl50_sk12": (50, 12),
}
SPATIAL_SETTING_ORDER = tuple(SPATIAL_SETTINGS)
SPATIAL_REFERENCE = "cl50_sk6"
SPATIAL_SETTING_LABELS = {key: f"{n} clusters, k = {k}" for key, (n, k) in SPATIAL_SETTINGS.items()}
SPATIAL_RESULTS_DIR = RESULTS_ROOT / "benchmark_results_spatial"
# Manuscript figure: one varied parameter per row (cluster count at k = 6, neighbours at 50 clusters).
SPATIAL_FIGURE_ROWS = (("cl20_sk6", "cl75_sk6", "cl100_sk6"), ("cl50_sk3", "cl50_sk9", "cl50_sk12"))
# Outputs left out of the spatial figure: the altitude minimum has a degenerate IQR (see cohort_scales).
SPATIAL_FIGURE_EXCLUDED_OUTPUTS = (("Alt", "min"),)

# Component ablation (ablations/run_component_ablation.py; ablation_results/): four independently switched
# inputs. Configuration names are the runner's ("+"-joined active components, in this order).
ABLATION_COMPONENTS = ("family", "emb", "edges", "env")
ABLATION_COMPONENT_LABELS = {
    "family": "Family", "emb": "Phylogenetic embeddings", "edges": "Species edges", "env": "Environment",
}
ABLATION_FULL = "family+emb+edges+env"
ABLATION_CONFIG_ORDER = (
    "traits_only", "family", "family+emb", "family+emb+edges", ABLATION_FULL,   # incremental path
    "emb+edges+env", "family+edges+env", "family+emb+env",                       # full minus family / emb / edges (minus env = family+emb+edges)
)
ABLATION_CONFIG_LABELS = {
    "traits_only": "Traits only", "family": "+ Family", "family+emb": "+ Family, embeddings",
    "family+emb+edges": "+ Family, embeddings, edges", ABLATION_FULL: "Full model",
    "emb+edges+env": "Full − Family", "family+edges+env": "Full − embeddings", "family+emb+env": "Full − edges",
}
# (reference, treatment, design, component added by the treatment), in display order. delta = treatment - reference.
ABLATION_CONTRASTS = (
    ("traits_only", "family", "incremental", "family"),
    ("family", "family+emb", "incremental", "emb"),
    ("family+emb", "family+emb+edges", "incremental", "edges"),
    ("family+emb+edges", ABLATION_FULL, "incremental", "env"),
    ("emb+edges+env", ABLATION_FULL, "leave-one-out", "family"),
    ("family+edges+env", ABLATION_FULL, "leave-one-out", "emb"),
    ("family+emb+env", ABLATION_FULL, "leave-one-out", "edges"),
)  # leave-one-out "env" is the last incremental step (full minus env = family+emb+edges)


ENV_MONTHS = ("January", "February", "March", "April", "May", "June", "July",
              "August", "September", "October", "November", "December")
# Location-node covariates (PlantDataset.spatial_global_feature_names) and positional encodings.
ENV_FEATURE_LABELS = {
    "wc2.1_2.5m_bio_1_1": "Annual mean temperature",
    "wc2.1_2.5m_bio_12_1": "Annual precipitation",
    "wc2.1_2.5m_bio_7_1": "Temperature annual range",
    "wc2.1_2.5m_bio_2_1": "Mean diurnal temperature range",
    "wc2.1_2.5m_bio_15_1": "Precipitation seasonality",
    **{f"wc2.1_2.5m_srad_{m:02d}_1": f"Solar radiation - {name}" for m, name in enumerate(ENV_MONTHS, 1)},
    **{f"wc2.1_2.5m_vapr_{m:02d}_1": f"Water vapour pressure - {name}" for m, name in enumerate(ENV_MONTHS, 1)},
    "NZ population density layer_1": "Population density",
    "wc2.1_2.5m_elev_1": "Elevation above sea level",
    "calciumraster_1": "Exchangeable soil calcium",
    "drainageraster_1": "Soil drainage capacity",
    "ecoraster_1": "Ecological raster 1",
    "ecoraster_2": "Ecological raster 2",
    "hardnessraster_1": "Soil induration (hardness)",
    "limiation_to_growthraster_1": "Chemical limitations to plant growth",
    "pHraster_1": "Soil pH",
    "particle_sizeraster_1": "Soil particle size",
    "phosphorousraster_1": "Acid-soluble soil phosphorus",
    "soil_ageraster_1": "Soil age",
    **{f"pos_{i}": f"Position encoding {i}" for i in range(4)},
}
# Order in the manuscript's climate distribution figure.
CLIMATE_DISTRIBUTION_FEATURES = (
    "wc2.1_2.5m_bio_1_1", "wc2.1_2.5m_bio_12_1", "wc2.1_2.5m_bio_15_1",
    "wc2.1_2.5m_bio_2_1", "wc2.1_2.5m_bio_7_1",
)
ENV_DOMAIN_ORDER = ("Climate", "Soil", "Elevation", "Density", "Position")
CATEGORICAL_PREFIX_LABELS = {"Family_": "Family", "Habitat_": "Habitat"}


def _env_key(name: str) -> str:
    name = str(name)
    if name in ENV_FEATURE_LABELS:
        return name
    if f"{name}_1" in ENV_FEATURE_LABELS:  # raw raster names without the band suffix
        return f"{name}_1"
    raise AnalysisConsistencyError(f"Unknown environmental feature: {name!r}")


def env_feature_label(name: str) -> str:
    """Publication label of a location covariate; unknown names raise."""
    return ENV_FEATURE_LABELS[_env_key(name)]


def environment_domain(name: str) -> str:
    """Climate, Soil, Elevation, Density or Position for a location covariate."""
    key = _env_key(name)
    if key.startswith("pos_"):
        return "Position"
    if key.startswith("wc2.1_2.5m_elev"):
        return "Elevation"
    if key.startswith("wc2.1_2.5m_"):
        return "Climate"
    if key.startswith("NZ population density"):
        return "Density"
    return "Soil"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    family: str
    uses_tree: bool = False
    uses_covariates: bool = False


MODEL_SPECS = {spec.key: spec for spec in (
    ModelSpec("training_mean", "Training mean", "reference"),
    ModelSpec("training_median", "Training median", "reference"),
    ModelSpec("phylo_nn", "Phylo NN", "phylogenetic", uses_tree=True),
    ModelSpec("phylo_knn", "Phylo KNN", "phylogenetic", uses_tree=True),
    ModelSpec("rphylopars_bm", "Rphylopars (BM)", "phylogenetic", uses_tree=True),
    ModelSpec("mice", "MICE", "imputation", uses_covariates=True),
    ModelSpec("missforest", "MissForest", "imputation", uses_covariates=True),
    ModelSpec("random_forest", "Random forest", "machine learning", uses_covariates=True),
    ModelSpec("xgboost", "XGBoost", "machine learning", uses_covariates=True),
    ModelSpec("mlp", "MLP", "machine learning", uses_covariates=True),
    ModelSpec("gnn", "PhyEnv-NN", "graph"),
)}
MODEL_ORDER = tuple(MODEL_SPECS)
TREE_ONLY_MODELS = tuple(key for key, spec in MODEL_SPECS.items() if spec.uses_tree)

# FTOL placements for which no tip was added to the reconstructed tree (ftol_tree.R).
UNRESOLVED_PLACEMENTS = (
    "genus absent", "genus non-monophyletic", "shared FTOL tip unresolved",
    "invalid terminal length", "ambiguous", "unmatched",
)


class AnalysisConsistencyError(ValueError):
    """Raised when benchmark outputs violate an invariant required by the analyses."""


@dataclass(frozen=True)
class ModelRun:
    """Parsed identity of one saved model directory."""
    model: str
    configuration_id: str
    training_protocol: int | None = None
    occlusion: str | None = None
    include_unobserved: bool = False
    categorical: bool = True

    @property
    def use_env(self) -> bool:
        return CONFIGURATION_INPUTS[self.configuration_id][0]

    @property
    def use_phylo(self) -> bool:
        return CONFIGURATION_INPUTS[self.configuration_id][1]

    @property
    def label(self) -> str:
        return model_label(self.model, self.configuration_id)


_BASELINE_DIR = re.compile(
    # The occlusion suffix is absent only in historical (pre-paired-protocol) runs.
    r"^(?P<model>[A-Z_]+?)_prot(?P<protocol>\d+)(?:_occlusion-(?P<occlusion>paired|individual))?"
    r"(?P<unobserved>_include-unobserved)?(?P<env>_env)?(?P<phylo>_phylo)?(?P<nocat>_nocat)?$"
)


def parse_baseline_dir(name: str) -> ModelRun:
    """Parse a directory written by r_baselines_fit.model_dir_suffix; unknown names raise."""
    match = _BASELINE_DIR.fullmatch(name)
    if match is None:
        raise AnalysisConsistencyError(f"Unrecognized baseline directory name: {name!r}")
    model = match["model"].lower()
    spec = MODEL_SPECS.get(model)
    if spec is None or model == "gnn":
        raise AnalysisConsistencyError(f"Unknown baseline model {model!r} in directory {name!r}")
    use_env, use_phylo = bool(match["env"]), bool(match["phylo"])
    if (use_env or use_phylo) and not spec.uses_covariates:
        raise AnalysisConsistencyError(f"{spec.label} cannot use environmental/phylogenetic inputs: {name!r}")
    if match["nocat"] and spec.family != "machine learning":
        raise AnalysisConsistencyError(f"Only ML baselines have a no-categorical variant: {name!r}")
    return ModelRun(
        model=model,
        configuration_id=configuration_from_inputs(use_env, use_phylo),
        training_protocol=int(match["protocol"]),
        occlusion=match["occlusion"],
        include_unobserved=bool(match["unobserved"]),
        categorical=not match["nocat"],
    )


def parse_gnn_dir(combination: str) -> ModelRun:
    if combination not in CONFIGURATION_DIRS:
        raise AnalysisConsistencyError(f"Unknown GNN configuration directory: {combination!r}")
    return ModelRun(model="gnn", configuration_id=CONFIGURATION_DIRS[combination])


def model_label(model: str, configuration_id: str | None = None, with_inputs: bool | None = None) -> str:
    """Display label; input configuration is appended for models that can vary it."""
    spec = MODEL_SPECS.get(model)
    if spec is None:
        raise AnalysisConsistencyError(f"Unknown model key: {model!r}")
    if with_inputs is None:
        with_inputs = spec.uses_covariates or model == "gnn"
    if not with_inputs or configuration_id is None:
        return spec.label
    return f"{spec.label} ({CONFIGURATION_LABELS[configuration_id].lower()})"


def output_label(trait: str, variable: str) -> str:
    return f"{TRAIT_LABELS[trait]} · {BOUND_SHORT_LABELS[variable]}"


def require_known(values, allowed, what: str) -> None:
    """Raise if a column contains labels outside the canonical set."""
    unknown = sorted(set(pd.Series(values).dropna().astype(str)) - set(map(str, allowed)))
    if unknown:
        raise AnalysisConsistencyError(f"Unknown {what}: {unknown}; allowed: {list(allowed)}")


def order_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert known identity columns to ordered categoricals (and validate them)."""
    out = frame.copy()
    for column, order in (("trait", TRAIT_ORDER), ("variable", BOUND_ORDER),
                          ("configuration_id", CONFIGURATION_ORDER), ("model", MODEL_ORDER)):
        if column in out:
            require_known(out[column], order, column)
            out[column] = pd.Categorical(out[column].astype(str), categories=list(order), ordered=True)
    return out


def ordered_output_columns(columns: pd.MultiIndex | None = None) -> pd.MultiIndex:
    """(trait, variable) columns in canonical order; validates an existing column set."""
    canonical = pd.MultiIndex.from_product([TRAIT_ORDER, BOUND_ORDER], names=["trait", "variable"])
    if columns is None:
        return canonical
    unknown = set(columns) - set(canonical)
    if unknown:
        raise AnalysisConsistencyError(f"Unknown output columns: {sorted(unknown)}")
    return pd.MultiIndex.from_tuples([c for c in canonical if c in set(columns)], names=columns.names)


# ---------------------------------------------------------------------------
# Loading original-scale predictions
# ---------------------------------------------------------------------------

LONG_FILE = "predictions_long.csv"
TREE_COVERAGE_FILE = "ftol_mapping.csv"
N_FOLDS = 5


def load_location_missingness_sensitivity(results_dir: Path = DEFAULT_RESULTS_DIR) -> pd.DataFrame:
    """Load complete five-fold sensitivity runs; absent historical exports are not zeros.

    Configurations/seeds are reported individually, not silently paired. Partial
    runs, duplicate cells, unknown labels and invalid values are errors.
    """
    runs = Path(results_dir) / 'runs'
    if not runs.is_dir():
        raise AnalysisConsistencyError(f'No benchmark runs directory: {runs}')
    filename = 'location_missingness_sensitivity.csv'
    experiments = sorted({p.parent.parent for p in runs.glob(f'seed_*/gnn/*/*/fold_*/{filename}')})
    frames = []
    for experiment in experiments:
        config = parse_gnn_dir(experiment.parent.name).configuration_id
        if not CONFIGURATION_INPUTS[config][0]:
            raise AnalysisConsistencyError(f'Sensitivity export in a no-environment run: {experiment}')
        match = re.fullmatch(r'seed_(\d+)', experiment.parents[2].name)
        if match is None:
            raise AnalysisConsistencyError(f'Invalid seed directory: {experiment}')
        for fold in range(N_FOLDS):
            path = experiment / f'fold_{fold}' / filename
            if not path.is_file():
                raise AnalysisConsistencyError(f'Incomplete sensitivity run: missing {path}')
            frame = pd.read_csv(path)
            required = {'species', 'trait', 'variable', 'scale', 'observed', 'predicted_reference',
                        'predicted_flags_off', 'prediction_change', 'absolute_prediction_change',
                        'absolute_error_change', 'directly_exposed'}
            if not required.issubset(frame.columns) or frame.empty:
                raise AnalysisConsistencyError(f'Invalid sensitivity schema or empty export: {path}')
            require_known(frame.trait, TRAIT_ORDER, 'trait')
            require_known(frame.variable, BOUND_ORDER, 'bound')
            numeric = ['observed', 'predicted_reference', 'predicted_flags_off', 'prediction_change',
                       'absolute_prediction_change', 'absolute_error_change']
            if (not frame.scale.eq('original').all() or not np.isfinite(frame[numeric].to_numpy(dtype=float)).all()
                    or not frame.directly_exposed.isin([True, False]).all()):
                raise AnalysisConsistencyError(f'Invalid sensitivity scale, exposure or values: {path}')
            delta = frame.predicted_flags_off - frame.predicted_reference
            error_delta = (frame.predicted_flags_off - frame.observed).abs() - (frame.predicted_reference - frame.observed).abs()
            for column, expected in [('prediction_change', delta), ('absolute_prediction_change', delta.abs()),
                                     ('absolute_error_change', error_delta)]:
                if not np.allclose(frame[column], expected):
                    raise AnalysisConsistencyError(f'Inconsistent {column}: {path}')
            frames.append(frame.assign(seed=int(match[1]), fold=fold, configuration_id=config))
    if not frames:
        return pd.DataFrame()
    result = pd.concat(frames, ignore_index=True)
    if result.duplicated(['seed', 'configuration_id', 'species', 'trait', 'variable']).any():
        raise AnalysisConsistencyError('Duplicate sensitivity cells across folds or experiments.')
    return order_frame(result)


ATTRIBUTION_SPATIAL_FILE = "attributions_spatial_all.parquet"


def load_env_attribution_shares(results_dir: Path = DEFAULT_RESULTS_DIR, configuration: str = "full",
                                seeds=None) -> pd.DataFrame:
    """Per-seed environmental IG shares of one GNN configuration (notebook 03 definition).

    For every seed x species x output, each location covariate's |IG| is divided by the
    total |IG| over the location covariates (positional encodings excluded), then the
    shares are averaged over species within the seed. Species whose environmental |IG|
    is zero (no location edges) carry no share and are dropped. Returns one row per
    seed x trait x variable x feature with ``share``, ``mean_abs_ig`` (species mean of
    |IG|, original output units) and ``n_species``. Missing or duplicate exports, unknown
    labels and non-finite attributions raise.
    """
    require_known([configuration], CONFIGURATION_ORDER, "configuration")
    folder = {v: k for k, v in CONFIGURATION_DIRS.items()}[configuration]
    if not CONFIGURATION_INPUTS[configuration][0]:
        raise AnalysisConsistencyError(f"Configuration {configuration!r} has no environmental inputs.")
    seeds = benchmark_seeds(results_dir) if seeds is None else list(seeds)
    frames = []
    for seed in seeds:
        paths = sorted((Path(results_dir) / "runs" / f"seed_{seed}" / "gnn" / folder).glob(f"*/{ATTRIBUTION_SPATIAL_FILE}"))
        if len(paths) != 1:
            raise AnalysisConsistencyError(f"Expected one {ATTRIBUTION_SPATIAL_FILE} for seed {seed}/{folder}, found {len(paths)}.")
        raw = pd.read_parquet(paths[0])
        features = [c for c in raw.columns if c not in {"species", "target_trait", "variable"}]
        env = [c for c in features if environment_domain(c) != "Position"]
        require_known(raw.target_trait, TRAIT_ORDER, "trait")
        require_known(raw.variable, BOUND_ORDER, "bound")
        if raw.duplicated(["species", "target_trait", "variable"]).any():
            raise AnalysisConsistencyError(f"Duplicate attribution rows: {paths[0]}")
        values = raw[env].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise AnalysisConsistencyError(f"Non-finite attributions: {paths[0]}")
        absolute = np.abs(values)
        total = absolute.sum(axis=1, keepdims=True)
        keep = total[:, 0] > 0
        shares = pd.DataFrame(absolute[keep] / total[keep], columns=env)
        mags = pd.DataFrame(absolute[keep], columns=env)
        ids = raw.loc[keep, ["target_trait", "variable"]].reset_index(drop=True)
        share_seed = pd.concat([ids, shares], axis=1).groupby(["target_trait", "variable"]).mean()
        mag_seed = pd.concat([ids, mags], axis=1).groupby(["target_trait", "variable"]).mean()
        n_species = ids.groupby(["target_trait", "variable"]).size()
        long = share_seed.stack().rename("share").to_frame().join(mag_seed.stack().rename("mean_abs_ig"))
        long = long.reset_index().rename(columns={"target_trait": "trait", "level_2": "raw_feature"})
        long["n_species"] = long.set_index(["trait", "variable"]).index.map(n_species)
        frames.append(long.assign(seed=seed))
    if not frames:
        return pd.DataFrame()
    result = pd.concat(frames, ignore_index=True)
    result["feature"] = result.raw_feature.map(env_feature_label)
    result["domain"] = result.raw_feature.map(environment_domain)
    result["configuration_id"] = configuration
    if not np.allclose(result.groupby(["seed", "trait", "variable"]).share.sum(), 1.0):
        raise AnalysisConsistencyError("Environmental attribution shares do not sum to one.")
    return order_frame(result)


def kendall_w(ranks: np.ndarray) -> float:
    """Kendall's coefficient of concordance for an (m raters x n items) rank matrix, without tie correction."""
    ranks = np.asarray(ranks, dtype=float)
    m, n = ranks.shape
    if m < 2 or n < 2:
        raise AnalysisConsistencyError("Kendall's W needs at least two raters and two items.")
    sums = ranks.sum(axis=0)
    return float(12 * ((sums - sums.mean()) ** 2).sum() / (m ** 2 * (n ** 3 - n)))


def _read_long(fold_dir: Path) -> pd.DataFrame:
    path = fold_dir / LONG_FILE
    if not path.is_file():
        raise AnalysisConsistencyError(
            f"{path} is missing. Results produced before original-scale long exports cannot be "
            "used; rerun the benchmark with the current code."
        )
    return pd.read_csv(path)


def complete_folds(model_dir: Path, filename: str) -> bool:
    """Warn and skip runs without all five required fold artifacts."""
    expected = {f"fold_{k}" for k in range(N_FOLDS)}
    actual = {p.name for p in model_dir.glob("fold_*") if p.is_dir()}
    if actual != expected or any(not (model_dir / fold / filename).is_file() for fold in expected):
        warnings.warn(f"Skipping incomplete run {model_dir}: expected {N_FOLDS} folds with {filename}; found {sorted(actual)}.", UserWarning, stacklevel=2)
        return False
    return True


def _read_run(model_dir: Path, run: ModelRun, seed: int) -> pd.DataFrame | None:
    if not complete_folds(model_dir, LONG_FILE):
        return None
    fold_dirs = [model_dir / f"fold_{k}" for k in range(N_FOLDS)]
    frame = pd.concat([_read_long(d) for d in fold_dirs], ignore_index=True)
    frame.insert(0, "seed", seed)
    frame.insert(1, "model", run.model)
    frame.insert(2, "configuration_id", run.configuration_id)
    frame.insert(3, "model_label", run.label)
    frame.insert(4, "run_dir", model_dir.name)
    return frame


def benchmark_seeds(results_dir: Path = DEFAULT_RESULTS_DIR) -> list[int]:
    """Seeds present in a run_benchmark.py output directory (the manifest holds the configuration, not the seeds)."""
    runs_dir = Path(results_dir) / "runs"
    return sorted(int(p.name.split("_")[1]) for p in runs_dir.glob("seed_*") if p.is_dir() and p.name.split("_")[1].isdigit())


def spatial_run_file(setting: str, seed: int, configuration: str = "env_phylo",
                     results_dir: Path = DEFAULT_RESULTS_DIR, spatial_dir: Path = SPATIAL_RESULTS_DIR) -> Path | None:
    """Fold-pooled GNN predictions of one spatial setting and seed; None if the run is incomplete.

    The reference setting and every non-full configuration come from the benchmark directory;
    other settings from ``spatial_dir/<setting>``. Several experiment directories raise.
    """
    if setting not in SPATIAL_SETTINGS:
        raise AnalysisConsistencyError(f"Unknown spatial setting {setting!r}")
    root = results_dir if setting == SPATIAL_REFERENCE or configuration != "env_phylo" else Path(spatial_dir) / setting
    hits = sorted((root / "runs" / f"seed_{seed}" / "gnn" / configuration).glob("*/predictions_long_all.parquet"))
    if len(hits) > 1:
        raise AnalysisConsistencyError(f"Several {configuration} runs for {setting}, seed {seed}: {hits}")
    return hits[0] if hits and len(list(hits[0].parent.glob("fold_*"))) == N_FOLDS else None


def per_seed_nrmse_deltas(metrics: pd.DataFrame, group: str, reference: str, treatments,
                          value: str = "NRMSE_IQR") -> pd.DataFrame:
    """Per seed and output, ``value`` of each treatment minus the reference (from ``global_metrics``).

    The mean over seeds equals the point estimate of ``seed_mean_nrmse_contrasts``. Seeds or outputs
    missing for any group raise.
    """
    treatments = [treatments] if isinstance(treatments, str) else list(treatments)
    wide = metrics.assign(**{group: metrics[group].astype(str)}).pivot_table(
        index=["seed", "trait", "variable"], columns=group, values=value, observed=True)
    missing = {reference, *treatments} - set(wide.columns)
    if missing or wide[[reference, *treatments]].isna().any().any():
        raise AnalysisConsistencyError(f"Per-seed deltas need every seed and output for all groups; missing {sorted(missing)}")
    out = wide[treatments].sub(wide[reference], axis=0).rename_axis(columns="treatment").stack().rename("delta").reset_index()
    return order_frame(out.assign(reference=reference))


def keep_seeds_with_all_runs(frames: list[pd.DataFrame]) -> tuple[list[pd.DataFrame], dict[int, list[str]]]:
    """Keep only seeds that have every model run found in any seed.

    All seeds in a directory share one configuration (enforced by the manifest), so a seed that lacks a run
    other seeds have (still running, failed or not yet started) would bias seed-averaged comparisons.
    Returns the kept frames and, per excluded seed, its missing run directories.
    """
    runs_by_seed: dict[int, set[str]] = {}
    for frame in frames:
        runs_by_seed.setdefault(int(frame["seed"].iloc[0]), set()).add(str(frame["run_dir"].iloc[0]))
    expected = set().union(*runs_by_seed.values())
    excluded = {seed: sorted(expected - runs) for seed, runs in sorted(runs_by_seed.items()) if runs != expected}
    if len(excluded) == len(runs_by_seed):
        raise AnalysisConsistencyError(f"No seed has all {len(expected)} model runs: missing per seed {excluded}")
    return [f for f in frames if int(f["seed"].iloc[0]) not in excluded], excluded


def load_benchmark_predictions(results_dir: Path = DEFAULT_RESULTS_DIR, *, include_gnn: bool = True,
                               include_baselines: bool = True, allow_nonfinite: bool = False) -> pd.DataFrame:
    """Load every model's original-scale long predictions from a run_benchmark.py output directory.

    Returns one row per seed x model run x species x trait x bound and runs
    :func:`check_predictions` before returning.
    """
    runs_dir = Path(results_dir) / "runs"
    if not runs_dir.is_dir():
        raise AnalysisConsistencyError(f"{runs_dir} does not exist; expected run_benchmark.py output.")
    frames = []
    for seed_dir in sorted(runs_dir.glob("seed_*")):
        match = re.fullmatch(r"seed_(\d+)", seed_dir.name)
        if match is None:
            raise AnalysisConsistencyError(f"Unexpected directory in runs/: {seed_dir.name}")
        seed = int(match.group(1))
        if include_baselines:
            for model_dir in sorted(p for p in (seed_dir / "baselines").glob("*") if p.is_dir()):
                frames.append(_read_run(model_dir, parse_baseline_dir(model_dir.name), seed))
        if include_gnn:
            for combination_dir in sorted(p for p in (seed_dir / "gnn").glob("*") if p.is_dir()):
                run = parse_gnn_dir(combination_dir.name)
                experiment_dirs = [p for p in combination_dir.iterdir() if p.is_dir()]
                if not experiment_dirs:
                    warnings.warn(f"Skipping incomplete run {combination_dir}: no experiment directory.", UserWarning, stacklevel=2)
                    continue
                if len(experiment_dirs) != 1:
                    raise AnalysisConsistencyError(f"Expected one GNN experiment below {combination_dir}, found {experiment_dirs}")
                frames.append(_read_run(experiment_dirs[0], run, seed))
    frames = [frame for frame in frames if frame is not None]
    if not frames:
        raise AnalysisConsistencyError(f"No predictions found below {runs_dir}")
    frames, excluded = keep_seeds_with_all_runs(frames)
    if excluded:
        warnings.warn(
            "Seeds left out because they lack model runs present in other seeds (incomplete or not yet run): "
            + "; ".join(f"seed {seed} lacks {len(missing)} runs" for seed, missing in excluded.items()),
            UserWarning, stacklevel=2)
    predictions = pd.concat(frames, ignore_index=True)
    predictions.attrs["excluded_seeds"] = excluded
    check_predictions(predictions, allow_nonfinite=allow_nonfinite)
    return predictions


def check_predictions(predictions: pd.DataFrame, *, allow_nonfinite: bool = False, rtol: float = 1e-6) -> None:
    """Invariants shared by all model comparisons. Raises AnalysisConsistencyError."""
    required = {"seed", "model", "configuration_id", "run_dir", "species", "fold", "trait",
                "variable", "observed", "predicted", "evaluated", "scale"}
    missing = required - set(predictions.columns)
    if missing:
        raise AnalysisConsistencyError(f"Prediction table lacks columns {sorted(missing)}")
    scales = set(predictions["scale"].unique())
    if scales != {"original"}:
        raise AnalysisConsistencyError(f"Predictions must all be on the original scale, found {sorted(scales)}")
    require_known(predictions["trait"], TRAIT_ORDER, "trait")
    require_known(predictions["variable"], BOUND_ORDER, "bound")
    require_known(predictions["model"], MODEL_ORDER, "model")
    require_known(predictions["configuration_id"], CONFIGURATION_ORDER, "configuration")

    key = ["seed", "run_dir", "model", "configuration_id", "species", "trait", "variable"]
    duplicated = predictions.duplicated(key)
    if duplicated.any():
        raise AnalysisConsistencyError(f"Duplicated prediction rows, e.g. {predictions.loc[duplicated, key].head(3).to_dict('records')}")
    labels = predictions.groupby(["seed", "model", "configuration_id"])["run_dir"].nunique()
    if (labels > 1).any():
        raise AnalysisConsistencyError(f"Several directories map to one model/configuration: {labels[labels > 1].index.tolist()}")

    evaluated = predictions["evaluated"].astype(bool)
    if (evaluated & predictions["observed"].isna()).any():
        raise AnalysisConsistencyError("Some evaluated cells have no observed value.")
    bad = evaluated & ~np.isfinite(predictions["predicted"].to_numpy(dtype=float))
    if bad.any() and not allow_nonfinite:
        examples = predictions.loc[bad, ["seed", "model", "configuration_id", "species", "trait", "variable", "predicted"]]
        raise AnalysisConsistencyError(
            f"{int(bad.sum())} evaluated cells have non-finite predictions (e.g. an overflowing inverse transform):\n"
            f"{examples.head(10).to_string(index=False)}"
        )
    # A model may skip observed cells only when it cannot use the species at all (tree-only methods).
    skipped = predictions.loc[predictions["observed"].notna() & ~evaluated]
    unexpected = skipped.loc[~skipped["model"].isin(TREE_ONLY_MODELS)]
    if not unexpected.empty:
        raise AnalysisConsistencyError(
            f"Non-tree models did not score observed cells:\n{unexpected[['seed', 'model', 'species', 'trait', 'variable']].head(10).to_string(index=False)}"
        )

    for seed, group in predictions.groupby("seed"):
        # Folds: same species -> fold assignment for every model run of a seed.
        folds = group.drop_duplicates(["run_dir", "species"]).pivot(index="species", columns="run_dir", values="fold")
        if folds.isna().any().any():
            raise AnalysisConsistencyError(f"Seed {seed}: model runs cover different species sets.")
        if (folds.nunique(axis=1) > 1).any():
            raise AnalysisConsistencyError(f"Seed {seed}: models use different species folds: {folds.index[folds.nunique(axis=1) > 1].tolist()[:5]}")
        # Observed values: identical recorded targets for every model.
        observed = group.pivot_table(index=["species", "trait", "variable"], columns="run_dir", values="observed", aggfunc="first", dropna=False)
        reference = observed.iloc[:, 0].to_numpy(dtype=float)
        for column in observed.columns[1:]:
            values = observed[column].to_numpy(dtype=float)
            same = (np.isnan(reference) & np.isnan(values)) | np.isclose(reference, values, rtol=rtol, atol=0.0)
            if not same.all():
                raise AnalysisConsistencyError(f"Seed {seed}: observed values differ between {observed.columns[0]} and {column}.")


# ---------------------------------------------------------------------------
# Tree coverage and common-species comparisons
# ---------------------------------------------------------------------------

def load_tree_coverage(results_dir: Path = DEFAULT_RESULTS_DIR) -> pd.DataFrame:
    """FTOL placement and tree membership saved by the benchmark; identical across all runs."""
    paths = sorted(Path(results_dir).glob(f"runs/seed_*/baselines/{TREE_COVERAGE_FILE}"))
    paths += sorted(Path(results_dir).glob(f"runs/seed_*/gnn/*/*/{TREE_COVERAGE_FILE}"))
    if not paths:
        raise AnalysisConsistencyError(f"No {TREE_COVERAGE_FILE} found below {results_dir}/runs; rerun with the current code.")
    reference = pd.read_csv(paths[0]).sort_values("species").reset_index(drop=True)
    for path in paths[1:]:
        other = pd.read_csv(path).sort_values("species").reset_index(drop=True)
        if not reference[["species", "placement", "in_tree"]].equals(other[["species", "placement", "in_tree"]]):
            raise AnalysisConsistencyError(f"Tree coverage differs between {paths[0]} and {path}.")
    unresolved = reference["placement"].isin(UNRESOLVED_PLACEMENTS)
    if (unresolved == reference["in_tree"]).any():
        raise AnalysisConsistencyError("FTOL placements and tree membership disagree in the saved coverage table.")
    return reference


def common_species(predictions: pd.DataFrame) -> dict[int, set[str]]:
    """Per seed, the species with every observed cell scored by every model run present."""
    out = {}
    for seed, group in predictions.groupby("seed"):
        observed = group.loc[group["observed"].notna()]
        complete = observed.groupby(["run_dir", "species"])["evaluated"].all().unstack("run_dir")
        out[seed] = set(complete.index[complete.fillna(False).all(axis=1)])
    return out


def baseline_comparison_cells(predictions: pd.DataFrame, coverage: pd.DataFrame | None = None,
                              runs: pd.DataFrame | None = None) -> pd.DataFrame:
    """Restrict a model comparison to the evaluated cells of species common to all compared models.

    Species that a tree-dependent method cannot predict are removed for *every*
    model. When ``coverage`` is given, the removed species must be exactly the
    taxa absent from the reconstructed tree (if any tree-only method is in the
    comparison) or none at all; anything else raises. The GNN's training and
    other analyses are unaffected: this only selects the scored cells.
    """
    if runs is not None:
        predictions = predictions.merge(runs, on=list(runs.columns), how="inner")
    if predictions.empty:
        raise AnalysisConsistencyError("No predictions left for the requested model comparison.")
    all_species = set(predictions["species"])
    shared = common_species(predictions)
    if len({frozenset(species) for species in shared.values()}) != 1:
        raise AnalysisConsistencyError("The common species set differs between seeds.")
    keep = next(iter(shared.values()))
    excluded = all_species - keep
    if coverage is not None:
        absent = set(coverage.loc[~coverage["in_tree"].astype(bool), "species"])
        expected = absent & all_species if predictions["model"].isin(TREE_ONLY_MODELS).any() else set()
        if excluded != expected:
            raise AnalysisConsistencyError(
                f"Common-species filter removed {sorted(excluded)}, but the expected exclusions "
                f"(taxa absent from the tree) are {sorted(expected)}."
            )
    cells = predictions.loc[predictions["species"].isin(keep) & predictions["evaluated"].astype(bool)].copy()
    per_run = cells.groupby(["seed", "run_dir"]).size().unstack("run_dir")
    if (per_run.nunique(axis=1) > 1).any():
        raise AnalysisConsistencyError("Models are scored on different numbers of cells after the common-species filter.")
    cells.attrs["excluded_species"] = sorted(excluded)
    cells.attrs["n_species"] = len(keep)
    return cells


# ---------------------------------------------------------------------------
# Evaluation-level cutoff (numerical stability; analysis only)
# ---------------------------------------------------------------------------

EVALUATION_CUTOFF_FACTOR = 2.0


def apply_evaluation_cutoff(predictions: pd.DataFrame, run_keys=("seed", "run_dir"),
                            factor: float = EVALUATION_CUTOFF_FACTOR) -> pd.DataFrame:
    """Cap every prediction at ``factor`` (default 2) times the largest value observed in the training species of its fold.

    The Yeo-Johnson inverse used at prediction time can return finite but absurd values
    (e.g. 1e13 m for an altitude); ``prediction_bounds.bounded_inverse`` only intervenes for
    non-finite ones. This cutoff is applied at evaluation, to the saved original-scale
    predictions of *every* model alike, and changes neither training nor the exports: for each
    run, fold, trait and bound the cap is ``factor`` times the maximum observed value of the species
    that are not in that fold (the outer-training species, taken from the run's own rows). Lower values are
    untouched (nonnegativity is already enforced upstream). ``predicted_raw`` keeps the saved
    prediction; ``cutoff_applied`` and ``cutoff_value`` document the intervention. Call it on the
    full table, before restricting to common species, so the cap uses all training species.
    """
    keys = [*run_keys, "trait", "variable"]
    needed = {*keys, "fold", "observed", "predicted"}
    if needed - set(predictions.columns):
        raise AnalysisConsistencyError(f"apply_evaluation_cutoff needs columns {sorted(needed - set(predictions.columns))}")
    out = predictions.copy()
    obs = out["observed"].where(out["observed"].notna())
    # max over all folds, and max over the cell's own fold -> the training max is the max of the others
    folds = sorted(out["fold"].unique())
    cap = pd.Series(np.nan, index=out.index, dtype=float)
    for fold in folds:
        in_fold = out["fold"] == fold
        train_max = obs.where(~in_fold).groupby([out[k] for k in keys]).max().rename("cap").reset_index()
        merged = out.loc[in_fold, keys].merge(train_max, on=keys, how="left")
        cap.loc[in_fold] = factor * merged["cap"].to_numpy()
    out["predicted_raw"] = out["predicted"]
    out["cutoff_value"] = cap
    pred = out["predicted"].to_numpy(dtype=float)
    over = np.isfinite(pred) & cap.notna().to_numpy() & (pred > cap.to_numpy())
    out["cutoff_applied"] = over
    out["predicted"] = np.where(over, cap.to_numpy(), pred)
    out.attrs["cutoff_rule"] = f"prediction <= {factor:g} x maximum observed value of the fold's outer-training species"
    return out


def cutoff_summary(cells: pd.DataFrame, group=("model", "configuration_id", "trait", "variable")) -> pd.DataFrame:
    """Evaluated cells changed by the cutoff, per model run family and output, with the largest raw/cap ratio."""
    if "cutoff_applied" not in cells.columns:
        raise AnalysisConsistencyError("Apply apply_evaluation_cutoff first.")
    work = cells.assign(ratio=cells["predicted_raw"] / cells["cutoff_value"])
    summary = (work.groupby(list(group), observed=True)
               .agg(n_cells=("predicted", "size"), n_capped=("cutoff_applied", "sum"), max_ratio=("ratio", "max"))
               .reset_index())
    return summary[summary["n_capped"] > 0].sort_values("n_capped", ascending=False).reset_index(drop=True)


def cap_location_missingness_sensitivity(sensitivity: pd.DataFrame,
                                         factor: float = EVALUATION_CUTOFF_FACTOR) -> pd.DataFrame:
    """Apply the benchmark evaluation cutoff to both predictions of the location-missingness exports.

    The exports are written before any evaluation cutoff, so a single extreme Yeo-Johnson inverse
    (altitude) dominates mean shifts. Each prediction (observed and disabled indicators) is capped
    with ``apply_evaluation_cutoff`` (same rule and cap as Table 1: ``factor`` times the largest
    observed value of the fold's outer-training species of the same run), and the change columns are
    recomputed. ``*_raw`` keep the exported predictions; ``cutoff_applied`` flags rows where either
    prediction was capped.
    """
    if sensitivity.empty:
        raise AnalysisConsistencyError("No location-missingness sensitivity rows to cap.")
    keys = ("seed", "configuration_id")
    out = sensitivity.copy()
    capped_any = np.zeros(len(out), dtype=bool)
    for column in ("predicted_reference", "predicted_flags_off"):
        capped = apply_evaluation_cutoff(out.assign(predicted=out[column]), run_keys=keys, factor=factor)
        out[f"{column}_raw"] = out[column]
        out[column] = capped["predicted"].to_numpy()
        capped_any |= capped["cutoff_applied"].to_numpy()
    out["cutoff_applied"] = capped_any
    delta = out.predicted_flags_off - out.predicted_reference
    out["prediction_change"] = delta
    out["absolute_prediction_change"] = delta.abs()
    out["absolute_error_change"] = ((out.predicted_flags_off - out.observed).abs()
                                    - (out.predicted_reference - out.observed).abs())
    return out


def location_missingness_summary(sensitivity: pd.DataFrame) -> pd.DataFrame:
    """Per configuration and output: seed-level effects of disabling the location-missingness indicators.

    Per seed (folds pooled): mean absolute prediction shift as % of the reference MAE, and change in
    MAE as % of the reference MAE (positive = worse without indicators). Reported as the mean across
    seeds with the seed range (descriptive, not a confidence interval), plus the number of rows changed
    by the cutoff. Call on the output of ``cap_location_missingness_sensitivity``.
    """
    if "cutoff_applied" not in sensitivity.columns:
        raise AnalysisConsistencyError("Apply cap_location_missingness_sensitivity first.")
    work = sensitivity.assign(ref_error=(sensitivity.predicted_reference - sensitivity.observed).abs())
    per_seed = (work.groupby(["configuration_id", "trait", "variable", "seed"], observed=True)
                .agg(mae_ref=("ref_error", "mean"), shift=("absolute_prediction_change", "mean"),
                     d_mae=("absolute_error_change", "mean"), n_capped=("cutoff_applied", "sum"))
                .reset_index())
    if (per_seed.mae_ref <= 0).any():
        raise AnalysisConsistencyError("Zero reference MAE in a sensitivity seed; relative effects undefined.")
    per_seed["shift_pct"] = 100 * per_seed["shift"] / per_seed.mae_ref
    per_seed["d_mae_pct"] = 100 * per_seed.d_mae / per_seed.mae_ref
    summary = (per_seed.groupby(["configuration_id", "trait", "variable"], observed=True)
               .agg(seeds=("seed", "nunique"), shift_pct=("shift_pct", "mean"),
                    d_mae_pct=("d_mae_pct", "mean"), d_mae_pct_min=("d_mae_pct", "min"),
                    d_mae_pct_max=("d_mae_pct", "max"), n_capped=("n_capped", "sum"))
               .reset_index())
    return order_frame(summary)


# ---------------------------------------------------------------------------
# Global (fold-pooled) metrics
# ---------------------------------------------------------------------------

DEGENERATE_IQR_FRACTION = 0.10


def cohort_scales(predictions: pd.DataFrame) -> pd.DataFrame:
    """IQR and range of each output over all observed analytical cells (one value per species).

    Computed from the recorded targets of the full cohort, so the denominator is
    fixed per output and identical for every model, seed and species subset.
    """
    observed = (predictions.loc[predictions["observed"].notna(), ["species", "trait", "variable", "observed"]]
                .drop_duplicates(["species", "trait", "variable"]))
    grouped = observed.groupby(["trait", "variable"])["observed"]
    scales = grouped.agg(
        observed_n="size",
        trait_iqr=lambda v: float(v.quantile(0.75) - v.quantile(0.25)),
        trait_range=lambda v: float(v.max() - v.min()),
    ).reset_index()
    # IQR of the pooled minimum and maximum values of a trait (same unit for both bounds).
    pooled = observed.groupby("trait")["observed"].agg(trait_iqr_pooled=lambda v: float(v.quantile(0.75) - v.quantile(0.25)))
    scales = scales.merge(pooled.reset_index(), on="trait", how="left")
    # A bound whose own IQR is a small fraction of the pooled one (e.g. altitude minimum: 59% of
    # taxa start at 0 m, IQR 10 m against 900 m pooled) gives an unstable NRMSE-IQR denominator.
    scales["degenerate_iqr"] = scales["trait_iqr"] < DEGENERATE_IQR_FRACTION * scales["trait_iqr_pooled"]
    return scales


def _metric_record(group: pd.DataFrame) -> dict[str, float]:
    p = group["predicted"].to_numpy(dtype=float)
    t = group["observed"].to_numpy(dtype=float)
    err = p - t
    n = len(err)
    pearson = float(np.corrcoef(p, t)[0, 1]) if n > 2 and np.std(p) > 1e-12 and np.std(t) > 1e-12 else np.nan
    spearman = float(stats.spearmanr(p, t).statistic) if n > 2 else np.nan
    return {
        "n": n,
        "RMSE": float(np.sqrt(np.mean(err ** 2))) if n else np.nan,
        "MAE": float(np.mean(np.abs(err))) if n else np.nan,
        "MedAE": float(np.median(np.abs(err))) if n else np.nan,
        "Pearson_r": pearson,
        "Spearman_rho": spearman,
    }


def global_metrics(cells: pd.DataFrame, scales: pd.DataFrame,
                   by=("seed", "model", "configuration_id", "model_label")) -> pd.DataFrame:
    """Metrics per seed x model run x output, pooling the evaluated cells of all folds."""
    if not cells["evaluated"].astype(bool).all():
        raise AnalysisConsistencyError("global_metrics expects only evaluated cells.")
    keys = [*by, "trait", "variable"]
    records = [{**dict(zip(keys, key)), **_metric_record(group)} for key, group in cells.groupby(keys, observed=True)]
    metrics = pd.DataFrame(records).merge(scales, on=["trait", "variable"], how="left", validate="many_to_one")
    if metrics["trait_iqr"].isna().any():
        raise AnalysisConsistencyError("Missing IQR denominators for some outputs.")
    iqr = metrics["trait_iqr"].where(metrics["trait_iqr"] > 0)
    metrics["NRMSE_IQR"] = metrics["RMSE"] / iqr
    metrics["NMAE_IQR"] = metrics["MAE"] / iqr
    # Robust variant: the pooled min/max IQR replaces the own IQR for outputs flagged degenerate
    # (see cohort_scales); identical to NRMSE_IQR everywhere else.
    robust = metrics["trait_iqr"].where(~metrics["degenerate_iqr"], metrics["trait_iqr_pooled"])
    metrics["NRMSE_IQR_robust"] = metrics["RMSE"] / robust.where(robust > 0)
    metrics["NMAE_IQR_robust"] = metrics["MAE"] / robust.where(robust > 0)
    metrics["NRMSE_range"] = metrics["RMSE"] / metrics["trait_range"].where(metrics["trait_range"] > 0)
    return order_frame(metrics)


def summarize_seeds(metrics: pd.DataFrame, by=("model", "configuration_id", "model_label"),
                    columns=("NRMSE_IQR", "RMSE", "MAE", "MedAE", "Pearson_r", "Spearman_rho")) -> pd.DataFrame:
    """Mean and SD across seeds for each model run and output; SD is not a prediction interval.

    Project default for seed aggregation: every metric is computed per seed (``global_metrics``,
    folds pooled within the seed) and then averaged across seeds. A median across seeds may be
    shown as a supplement, never as the headline value.
    """
    keys = [*by, "trait", "variable"]
    grouped = metrics.groupby(keys, observed=True)
    summary = grouped[list(columns)].agg(["mean", "std"])
    summary.columns = [f"{c}" if s == "mean" else f"{c}_std" for c, s in summary.columns]
    summary["n_seeds"] = grouped["seed"].nunique()
    summary["n"] = grouped["n"].first()
    if (grouped["n"].nunique() > 1).any():
        raise AnalysisConsistencyError("The number of scored cells changes across seeds for a model/output.")
    summary = summary.reset_index().merge(
        metrics[["trait", "variable", "trait_iqr", "observed_n"]].drop_duplicates(), on=["trait", "variable"])
    return order_frame(summary)


def seed_mean_nrmse_contrasts(cells: pd.DataFrame, scales: pd.DataFrame, group: str, reference: str,
                              treatments, n_boot: int = 2000, rng=None, confidence: float = 0.95,
                              resample_seeds: bool = True) -> pd.DataFrame:
    """Paired NRMSE-IQR differences (treatment - reference) per output with a hierarchical bootstrap interval.

    Uses the project default aggregation: NRMSE-IQR per seed, pooling the evaluated cells of that
    seed's folds, then the mean across seeds. The point estimate therefore equals the difference of
    the ``summarize_seeds`` means. The interval (project default since 2026-12-16) is a two-stage
    percentile bootstrap: each replicate draws species with replacement (one resample shared by every
    seed and group), recomputes the per-seed NRMSE-IQR on it, draws the seeds with replacement (one
    draw shared by every group, so the contrast stays paired by seed) and averages the per-seed values
    with those multiplicities. The interval therefore includes species sampling and variability across
    seeds (training and, for random folds, split assignment). It is not corrected for multiplicity.

    ``resample_seeds=False`` reproduces the earlier species-only interval (seeds held fixed), whose
    output is identical for a given ``rng`` because the species draws are made first.

    ``group`` names the column that identifies the compared runs (e.g. ``configuration_id`` or a
    split strategy). Every group must hold exactly the same evaluated cells (seed, species, trait,
    bound) and targets; anything else raises. Positive ``delta`` means a higher error for the treatment.
    """
    required = {"seed", "species", "trait", "variable", "predicted", "observed", "evaluated", group}
    missing = required - set(cells.columns)
    if missing:
        raise AnalysisConsistencyError(f"Missing columns for seed-mean contrasts: {sorted(missing)}")
    if not cells["evaluated"].astype(bool).all():
        raise AnalysisConsistencyError("seed_mean_nrmse_contrasts expects only evaluated cells.")
    treatments = [treatments] if isinstance(treatments, str) else list(treatments)
    groups = [reference, *treatments]
    present = set(cells[group].astype(str))
    if set(groups) - present:
        raise AnalysisConsistencyError(f"Groups absent from the cells: {sorted(set(groups) - present)}")
    key = ["seed", "species", "trait", "variable"]
    work = cells[cells[group].astype(str).isin(groups)].copy()
    work[group] = work[group].astype(str)
    if work.duplicated([group, *key]).any():
        raise AnalysisConsistencyError("A cell is evaluated more than once within a group.")
    ref = work[work[group] == reference].set_index(key)["observed"].sort_index()
    for g in treatments:
        other = work[work[group] == g].set_index(key)["observed"].sort_index()
        if not ref.index.equals(other.index) or not np.allclose(ref.to_numpy(float), other.to_numpy(float)):
            raise AnalysisConsistencyError(f"Evaluated cells or targets differ between {reference} and {g}.")
    iqr = scales.set_index(["trait", "variable"])["trait_iqr"]
    outputs = list(work[["trait", "variable"]].drop_duplicates().itertuples(index=False, name=None))
    if any(o not in iqr.index for o in outputs):
        raise AnalysisConsistencyError("Missing IQR denominators for some outputs.")

    species = np.array(sorted(work["species"].unique()))
    seeds = sorted(work["seed"].unique())
    sp_idx = {s: i for i, s in enumerate(species)}
    seed_idx = {s: j for j, s in enumerate(seeds)}
    rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    draws = rng.integers(0, len(species), size=(n_boot, len(species)))
    mult = np.stack([np.bincount(r, minlength=len(species)) for r in draws]).astype(float)
    if resample_seeds:
        seed_draws = rng.integers(0, len(seeds), size=(n_boot, len(seeds)))
        seed_w = np.stack([np.bincount(r, minlength=len(seeds)) for r in seed_draws]).astype(float)
    else:
        seed_w = np.ones((n_boot, len(seeds)))
    alpha = (1.0 - confidence) / 2.0
    err2 = (work["predicted"].to_numpy(dtype=float) - work["observed"].to_numpy(dtype=float)) ** 2
    work = work.assign(_e2=err2, _r=work["species"].map(sp_idx).to_numpy(), _c=work["seed"].map(seed_idx).to_numpy())

    records = []
    for trait, variable in outputs:
        scale = float(iqr[(trait, variable)])
        scale = scale if scale > 0 else np.nan
        block = work[(work["trait"] == trait) & (work["variable"] == variable)]
        point, boot = {}, {}
        for g in groups:
            d = block[block[group] == g]
            S = np.zeros((len(species), len(seeds))); C = np.zeros_like(S)
            np.add.at(S, (d["_r"].to_numpy(), d["_c"].to_numpy()), d["_e2"].to_numpy())
            np.add.at(C, (d["_r"].to_numpy(), d["_c"].to_numpy()), 1.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                point[g] = np.nanmean(np.sqrt(S.sum(0) / np.where(C.sum(0) > 0, C.sum(0), np.nan))) / scale
                num, den = mult @ S, mult @ C
                per_seed = np.sqrt(num / np.where(den > 0, den, np.nan))
                w = np.where(np.isfinite(per_seed), seed_w, 0.0)
                boot[g] = np.nansum(per_seed * w, axis=1) / np.where(w.sum(1) > 0, w.sum(1), np.nan) / scale
        for g in treatments:
            diff = boot[g] - boot[reference]
            records.append({
                "trait": trait, "variable": variable, "reference": reference, "treatment": g,
                "reference_value": point[reference], "treatment_value": point[g],
                "delta": point[g] - point[reference],
                "ci_low": float(np.nanpercentile(diff, 100 * alpha)),
                "ci_high": float(np.nanpercentile(diff, 100 * (1 - alpha))),
                "n_seeds": len(seeds), "n_species": int(block["species"].nunique()),
                "resample_seeds": bool(resample_seeds),
            })
    return order_frame(pd.DataFrame(records)).sort_values(["treatment", "trait", "variable"]).reset_index(drop=True)


def comparison_table(summary: pd.DataFrame, value: str = "NRMSE_IQR") -> pd.DataFrame:
    """Models x (trait, bound) table in canonical row and column order."""
    frame = order_frame(summary).sort_values(["model", "configuration_id"])
    rows = list(dict.fromkeys(frame["model_label"].astype(str)))
    if frame.duplicated(["model_label", "trait", "variable"]).any():
        raise AnalysisConsistencyError("Several summary rows share a model label and output.")
    flat = frame.assign(model_label=frame["model_label"].astype(str),
                        trait=frame["trait"].astype(str), variable=frame["variable"].astype(str))
    table = flat.pivot(index="model_label", columns=["trait", "variable"], values=value)
    # Every output present in the summary keeps its column, even if all values are NaN.
    outputs = pd.MultiIndex.from_frame(flat[["trait", "variable"]].drop_duplicates())
    return table.reindex(index=rows, columns=ordered_output_columns(outputs))


def label_output_columns(table: pd.DataFrame) -> pd.DataFrame:
    """Replace (trait, bound) keys with publication labels."""
    out = table.copy()
    out.columns = pd.MultiIndex.from_tuples(
        [(TRAIT_LABELS[t], BOUND_SHORT_LABELS[v]) for t, v in out.columns], names=["Trait", "Bound"])
    return out
