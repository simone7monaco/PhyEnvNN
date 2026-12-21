# PhyEnv-NN

Code for **Where does information about plant trait variation reside? A predictive analysis of phylogenetic and environmental information in New Zealand ferns**, by Riccardo Ciarle and Simone Monaco. The manuscript is prepared for *Ecological Informatics*.

PhyEnv-NN imputes minimum and maximum values for fertile and sterile frond length, fertile and sterile stipe length, spore size, and altitude across 189 New Zealand fern taxa. The graph combines observed traits, phylogenetic links and embeddings from the Fern Tree of Life (FTOL 1.10.0), and environmental covariates aggregated at 50 location nodes. The benchmark compares four combinations of environmental and phylogenetic inputs with nine statistical and machine-learning baselines.

The manuscript benchmark uses seeds 42–141, five outer species folds per seed, and paired masking of fertile and sterile counterparts. Cross-model comparisons use the same observed cells for the 182 taxa covered by the reconstructed tree. GNN input ablations use the full cohort. The primary metric is original-scale RMSE divided by the cohort IQR of each output, computed across the five folds of a seed and averaged across seeds. Phylogeny yielded the largest improvements, mainly for frond length. The manuscript also examines environmental Integrated Gradients and the phylogenetic structure of changes in error.

## Layout

| Path | Role |
| --- | --- |
| [train.py](train.py), [tester.py](tester.py), [models.py](models.py) | Train, evaluate and explain the GNN |
| [tune_gnn.py](tune_gnn.py) | Joint hyperparameter search on inner validation sets |
| [r_baselines_fit.py](r_baselines_fit.py), [r_models.py](r_models.py), [ml_baselines.py](ml_baselines.py) | Fit and evaluate baseline imputers |
| [run_benchmark.py](run_benchmark.py) | Run matched model suites and aggregate outputs across seeds |
| [loader.py](loader.py), [ftol_tree.R](ftol_tree.R) | Load the workbook and raster layers, reconstruct the tree and build graphs |
| [ablations/](ablations/) | Component ablation, spatial clustering and analysis helpers for the paper |
| [notebooks/](notebooks/) | Analysis and manuscript figure and table generation |
| [docs/](docs/index.md), [tests/](tests/) | Protocols, provenance and regression tests |
| `Paper/` | Manuscript and LaTeX assets in an Overleaf Git submodule |

## Installation

Clone the code repository and run the commands below from its root. The locked environment targets Python 3.13 and CUDA 13.0 builds of PyTorch and PyG on Linux. For another platform or accelerator, resolve a compatible set of PyTorch and PyG builds before installing.

```bash
git clone https://github.com/simone7monaco/newzeland-plants.git
cd newzeland-plants
micromamba create -y -f environment.yml
micromamba run -n r-baselines Rscript r-data-dependencies.R
RPY2_CFFI_MODE=ABI uv sync --frozen
```

[environment.yml](environment.yml) fixes R and the direct conda-forge R dependencies at exact versions. [r-data-dependencies.R](r-data-dependencies.R) installs `ftolr` 1.10.0, `taxastand` 2.0.0.9000 and `pteridocat` 1.2.0 from pinned source revisions and verifies FTOL data 1.10.0. The benchmark manifest records the R versions actually loaded. If this checkout already has a `.local/r-library`, the loader and benchmark check it first. The `data` and `baselines` Python dependency groups are enabled by default.

Use this shell function for Python commands that load the dataset or call R via `rpy2`, including direct GNN training. It also starts Jupyter with the required shared-library path.

```bash
rpython() {
  micromamba run -n r-baselines bash -c '
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    exec .venv/bin/python "$@"
  ' _ "$@"
}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

### Jupyter kernel

Register **newzealand-plants (R)** in the project's `.venv` after installing the Python and R dependencies. This kernel sets the R runtime variables when it starts, including when you open JupyterLab outside the R environment.

```bash
micromamba run -n r-baselines bash -c '
  exec .venv/bin/python -m ipykernel install --sys-prefix \
    --name newzealand-plants --display-name "newzealand-plants (R)" \
    --env R_HOME "$(R RHOME)" \
    --env RPY2_CFFI_MODE ABI \
    --env PATH "$PATH" \
    --env LD_LIBRARY_PATH "$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
'
```

Open JupyterLab with `.venv/bin/python -m jupyterlab` and select **newzealand-plants (R)**. Restart any running notebook kernel after registering or updating the kernelspec.

For VS Code, also register the same kernel in the Jupyter user directory on the machine where the Python and Jupyter extensions run. Run this from the project's VS Code terminal if you use Remote SSH.

```bash
.venv/bin/python -m jupyter kernelspec install --user .venv/share/jupyter/kernels/newzealand-plants
```

In the notebook picker, choose **Select Another Kernel… → Jupyter Kernels → newzealand-plants (R)**. If the picker still shows the earlier list, run **Developer: Reload Window** and open the picker again. [VS Code kernel picker documentation](https://code.visualstudio.com/docs/datascience/jupyter-kernel-management)


### Data availability

Download the [species trait workbook](data/Ferns/FernTraits.xlsx) directly from this repository. It contains one row per analytical taxon (189), with the taxon key in `Species`, family and habitat, and the recorded trait bounds. The Methods describe how the authors compiled and screened these records.

The loader reconstructs the study tree from the species keys and FTOL 1.10.0 using the pinned R dependencies and [ftol_tree.R](ftol_tree.R). The tree has 182 tips, and each benchmark run writes `ftol_mapping.csv` with the placement of all 189 taxa. See the [FTOL reconstruction protocol](docs/updates/ftol-reconstruction.md) for the name matching and grafting rules.

#### Raster downloads and local paths

| Local directory | Source and download |
| --- | --- |
| [Distribution layers](data/Ferns/Distribution%20layers/README.md) | Download occurrence records by taxon through [GBIF](https://techdocs.gbif.org/en/data-use/) or [`rgbif`](https://docs.ropensci.org/rgbif/articles/getting_occurrence_data.html). Following the Methods, screen records to the study area, clean coordinates and duplicates, and supplement records with the WELT and AK herbarium data where used. Prepare one occurrence GeoTIFF per species with spatial records and the aggregate `_all_species_distributions.tif`. |
| [Climatic layers](data/Ferns/Complete%20layers/Climatic%20layers/README.md) | From [WorldClim 2.1](https://www.worldclim.org/data/worldclim21.html), download the 2.5 arc-minute ZIPs for [bioclimatic variables](https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_2.5m_bio.zip), [solar radiation](https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_2.5m_srad.zip) and [water vapour pressure](https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_2.5m_vapr.zip). Extract BIO1, BIO2, BIO7, BIO12 and BIO15 and all 12 months of each monthly variable. |
| [Soil NZ layers](data/Ferns/Complete%20layers/Soil%20NZ%20layers/README.md) | Browse the soil and ecosystem layers in Manaaki Whenua's [LRIS Portal](https://lris.scinfo.org.nz/) and use the portal's export options. |
| [Population density and elevation](data/Ferns/Complete%20layers/population%20density%20and%20elevation%20layer/README.md) | In the [WorldPop population density catalogue](https://hub.worldpop.org/project/categories?id=18), select New Zealand and the 30 arc-second GeoTIFF. Download [WorldClim elevation at 2.5 arc-minutes](https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_2.5m_elev.zip). |

These are upstream sources. Use the study's prepared layers for an exact rerun. Exact source matching also requires the WorldPop release year and LRIS layer IDs.

Git tracks the workbook and raster pointers. The reconstructed tree, raster files, derived covariates, occurrence indexes and processed graphs are generated or supplied locally. A species without an occurrence raster stays in the cohort without location edges. See [study data and provenance](docs/methodology/study-and-data.md).

## Train and benchmark

Run a single fold to check the setup. Use `--k -1` for all five folds. Epoch selection uses an inner validation mask, followed by refitting on all outer-training cells. For a direct baseline run, use `r_baselines_fit.py` with the same seed, fold and occlusion protocol.

```bash
rpython train.py --seed 42 --k 0 --compute_xai false --output_dir results/smoke_gnn
rpython r_baselines_fit.py --baseline_models training_mean --seed 42 --k 0 \
  --output_dir results/smoke_baseline
```

To rerun joint GNN tuning, use `rpython tune_gnn.py --seed 7 --n-trials 60 --output-dir results/gnn_tuning`. The current training defaults use the selected configuration. The search uses inner-validation species and writes the study, trial scores and `best_params.yaml`. See [GNN tuning and refit](docs/methodology/gnn-tuning-and-refit.md).

Run the full suite from the repository root. Start in an empty output directory. Set `--models gnn` or pass a comma-separated model list to run part of the suite. Run with all models to refresh cross-model aggregates.

```bash
.venv/bin/python run_benchmark.py 100 --start-seed 42 --output-dir results/benchmark_results_reproduction
```

The runner defaults to `results/benchmark_results/`. Bare benchmark names such as `benchmark_results_reproduction` and old repository-root benchmark paths also resolve under `results/`. To analyze the new run, point the notebooks at that run directory.

The runner invokes Python and R jobs in the R environment and enables Integrated Gradients for the GNN. It resumes existing runs when the manifest and dataset fingerprints match. A fresh run without `hyperparameters.yaml` performs baseline hyperparameter search. The archived runs underlying the manuscript reused baseline fits, so the command above reproduces the benchmark design. For numerical reproduction use the exact input rasters, environment, parameters and archived runs listed in the [benchmark protocol](docs/experiments/benchmark-protocol.md).

Per-fold `predictions_min.csv`, `predictions_max.csv`, and `predictions_long.csv` are in original units. The GNN's normalized predictions carry the `_normalized.csv` suffix. Each run also records tree coverage in `ftol_mapping.csv`. The notebooks consume the merged per-run Parquet files under `runs/seed_*/`. See the [benchmark protocol](docs/experiments/benchmark-protocol.md#local-result-directories) for the local final, appendix and pre-revision results.

## Appendix experiments

Run the component ablation across seeds 42–51. The combined incremental and leave-one-out designs produce eight configurations. The `seeds*` directory name is used by notebook 05. Use `--dry-run` to print the commands.

```bash
rpython -m ablations.run_component_ablation 10 --start-seed 42 \
  --design incremental,leave-one-out --output-dir ablation_results/seeds42-51
```

Run the descriptive spatial analysis, then fit the six spatial sensitivity settings and the genus-blocked GNN. Compare these runs with the matching random-split seeds of the main benchmark. Both experiments use paired masking. Use fresh output directories for new fits.

```bash
rpython -m ablations.spatial_cluster_knee \
  --clusters 5,10,20,30,40,50,60,80,100 --output-dir results/spatial_knee_analysis

for seed in $(seq 42 61); do
  rpython train.py --seed "$seed" --k -1 --split_strategy genus --compute_xai false \
    --output_dir "results/benchmark_results_grouped/genus/runs/seed_${seed}/gnn/env_phylo"
done

for setting in 20:6 75:6 100:6 50:3 50:9 50:12; do
  clusters=${setting%:*}
  neighbours=${setting#*:}
  for seed in $(seq 42 51); do
    rpython train.py --seed "$seed" --k -1 --n_clusters "$clusters" --spatial_k "$neighbours" \
      --compute_xai false \
      --output_dir "results/benchmark_results_spatial/cl${clusters}_sk${neighbours}/runs/seed_${seed}/gnn/env_phylo"
  done
done
```

## Generate figures and tables

Launch JupyterLab and select [newzealand-plants (R)](#jupyter-kernel). Notebooks 01–05 default to `results/benchmark_results_gnn_v2` for the main benchmark. Notebook 05 needs the appendix outputs listed above. Enter the desired paths in the notebook setup cells if using another output location.

| Notebook | Manuscript outputs |
| --- | --- |
| [00 · Data characterization](notebooks/00_data_characterization.ipynb) | Trait and environmental distributions, reconstructed phylogeny |
| [01 · Benchmark](notebooks/01_benchmark_analysis.ipynb) | Main comparison table, robust altitude scale, paired baseline contrasts and observed-versus-predicted figures |
| [02 · Input ablation](notebooks/02_ablation_analysis.ipynb) | Environment × phylogeny contrasts and location-missingness sensitivity table |
| [03 · Explainability](notebooks/03_xai_benchmark_analysis.ipynb) | Environmental attribution heatmap and domain bubble matrix |
| [04 · Phylogenetic error structure](notebooks/04_lambda_plots.ipynb) | Pagel's λ, trait quantiles and Local Moran's I figures |
| [05 · Appendix experiments](notebooks/05_appendix_experiments.ipynb) | Genus-blocked and component-ablation figures, two spatial sensitivity figures, and the attribution stability table |

The notebooks write into `Paper/` and can overwrite previously generated figures and tables. Notebook 04 caches its statistical tables under `analysis_summaries/phylo_delta/` in the selected results directory. See [analysis conventions](docs/experiments/analysis-conventions.md) for aggregation, comparisons and safeguards.

With access to the Overleaf submodule, run `git submodule update --init Paper` before regenerating its artifacts. Install pdfLaTeX, BibTeX and the LaTeX packages imported by the manuscript. Build from the repository root with the following commands.

```bash
cd Paper
pdflatex -jobname=main "'main.tex"
bibtex main
pdflatex -jobname=main "'main.tex"
pdflatex -jobname=main "'main.tex"
```

## Tests

```bash
rpython -m unittest discover -s tests
```
