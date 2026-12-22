# PhyEnv-NN

Code for **Where does information about plant trait variation reside? A predictive analysis of phylogenetic and environmental information in New Zealand ferns**, by Riccardo Ciarle and Simone Monaco, submitted to *Ecological Informatics*.

PhyEnv-NN imputes minimum and maximum values for biological traits across 189 New Zealand fern taxa. The graph combines observed traits, phylogenetic links and embeddings from the Fern Tree of Life (FTOL 1.10.0), and environmental covariates aggregated at 50 location nodes. The benchmark compares four combinations of environmental and phylogenetic inputs with nine statistical and machine-learning baselines.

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

## Installation

Clone the code repository and run the commands below from its root. The locked environment targets Python 3.13 and CUDA 13.0 builds of PyTorch and PyG on Linux. For another platform or accelerator, resolve a compatible set of PyTorch and PyG builds before installing.

```bash
git clone https://github.com/simone7monaco/PhyEnvNN.git
cd PhyEnvNN
micromamba create -y -f environment.yml
micromamba run -n r-baselines Rscript r-data-dependencies.R
RPY2_CFFI_MODE=ABI uv sync --frozen
```

[environment.yml](environment.yml) fixes R and the direct conda-forge R dependencies at exact versions. The `data` and `baselines` Python dependency groups are enabled by default.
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

Register **phyenvnn (R)** in the project's `.venv` after installing the Python and R dependencies. This kernel sets the R runtime variables when it starts, including when you open JupyterLab outside the R environment.

```bash
micromamba run -n r-baselines bash -c '
  exec .venv/bin/python -m ipykernel install --sys-prefix \
    --name phyenvnn --display-name "phyenvnn (R)" \
    --env R_HOME "$(R RHOME)" \
    --env RPY2_CFFI_MODE ABI \
    --env PATH "$PATH" \
    --env LD_LIBRARY_PATH "$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
'
```

Open JupyterLab with `.venv/bin/python -m jupyterlab` and select **phyenvnn (R)**. Restart any running notebook kernel after registering or updating the kernelspec.

For VS Code, also register the same kernel in the Jupyter user directory on the machine where the Python and Jupyter extensions run. Run this from the project's VS Code terminal if you use Remote SSH.

```bash
.venv/bin/python -m jupyter kernelspec install --user .venv/share/jupyter/kernels/phyenvnn
```

In the notebook picker, choose **Select Another Kernel… → Jupyter Kernels → phyenvnn (R)**. If the picker still shows the earlier list, run **Developer: Reload Window** and open the picker again. [VS Code kernel picker documentation](https://code.visualstudio.com/docs/datascience/jupyter-kernel-management)


### Data availability

Download the [species trait workbook](data/Ferns/FernTraits.xlsx) directly from this repository. It contains one row per analytical taxon (189), with the taxon key in `Species`, family and habitat, and the recorded trait bounds. The Methods describe how the authors compiled and screened these records.

The loader reconstructs the study tree from the species keys and FTOL 1.10.0 using the pinned R dependencies and [ftol_tree.R](ftol_tree.R). The tree has 182 tips, and each benchmark run writes `ftol_mapping.csv` with the placement of all 189 taxa.

#### Raster downloads and local paths

| Local directory | Source and download |
| --- | --- |
| [Distribution layers](data/Ferns/Distribution%20layers/README.md) | Download occurrence records by taxon through [GBIF](https://techdocs.gbif.org/en/data-use/) or [`rgbif`](https://docs.ropensci.org/rgbif/articles/getting_occurrence_data.html). Following the Methods, screen records to the study area, clean coordinates and duplicates, and supplement records with the WELT and AK herbarium data where used. Prepare one occurrence GeoTIFF per species with spatial records and the aggregate `_all_species_distributions.tif`. |
| [Climatic layers](data/Ferns/Complete%20layers/Climatic%20layers/README.md) | From [WorldClim 2.1](https://www.worldclim.org/data/worldclim21.html), download the 2.5 arc-minute ZIPs for [bioclimatic variables](https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_2.5m_bio.zip), [solar radiation](https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_2.5m_srad.zip) and [water vapour pressure](https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_2.5m_vapr.zip). Extract BIO1, BIO2, BIO7, BIO12 and BIO15 and all 12 months of each monthly variable. |
| [Soil NZ layers](data/Ferns/Complete%20layers/Soil%20NZ%20layers/README.md) | Browse the soil and ecosystem layers in Manaaki Whenua's [LRIS Portal](https://lris.scinfo.org.nz/) and use the portal's export options. |
| [Population density and elevation](data/Ferns/Complete%20layers/population%20density%20and%20elevation%20layer/README.md) | In the [WorldPop population density catalogue](https://hub.worldpop.org/project/categories?id=18), select New Zealand and the 30 arc-second GeoTIFF. Download [WorldClim elevation at 2.5 arc-minutes](https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_2.5m_elev.zip). |

## Train and benchmark

Run a single fold to check the setup. Use `--k -1` for all five folds. Epoch selection uses an inner validation mask, followed by refitting on all outer-training cells. For a direct baseline run, use `r_baselines_fit.py` with the same seed, fold and occlusion protocol.

```bash
rpython train.py --seed 42 --k 0 --compute_xai false --output_dir results/smoke_gnn
rpython r_baselines_fit.py --baseline_models training_mean --seed 42 --k 0 \
  --output_dir results/smoke_baseline
```

To rerun joint GNN tuning, use `rpython tune_gnn.py --seed 7 --n-trials 60 --output-dir results/gnn_tuning`. The current training defaults use the selected configuration. The search uses inner-validation species and writes the study, trial scores and `best_params.yaml`.

Run the full suite from the repository root. Start in an empty output directory. Set `--models gnn` or pass a comma-separated model list to run part of the suite. Run with all models to refresh cross-model aggregates.

```bash
.venv/bin/python run_benchmark.py 100 --start-seed 42 --output-dir results/benchmark_results
```

The runner invokes Python and R jobs in the R environment and enables Integrated Gradients for the GNN. A fresh run without `hyperparameters.yaml` performs baseline hyperparameter search.
Per-fold `predictions_min.csv`, `predictions_max.csv`, and `predictions_long.csv` are in original units. The GNN's normalized predictions carry the `_normalized.csv` suffix. Each run also records tree coverage in `ftol_mapping.csv`. The notebooks consume the merged per-run Parquet files under `runs/seed_*/`.

## Generate figures and tables

Launch JupyterLab and select [phyenvnn (R)](#jupyter-kernel). Notebooks 01–05 expect the run results in `results/benchmark_results_gnn_v2` for the main benchmark. Notebook 05 needs the appendix outputs listed above. Enter the desired paths in the notebook setup cells when using a different output location.

| Notebook | Manuscript outputs |
| --- | --- |
| [00 · Data characterization](notebooks/00_data_characterization.ipynb) | Trait and environmental distributions, reconstructed phylogeny |
| [01 · Benchmark](notebooks/01_benchmark_analysis.ipynb) | Main comparison table, robust altitude scale, paired baseline contrasts and observed-versus-predicted figures |
| [02 · Input ablation](notebooks/02_ablation_analysis.ipynb) | Environment × phylogeny contrasts and location-missingness sensitivity table |
| [03 · Explainability](notebooks/03_xai_benchmark_analysis.ipynb) | Environmental attribution heatmap and domain bubble matrix |
| [04 · Phylogenetic error structure](notebooks/04_lambda_plots.ipynb) | Pagel's λ, trait quantiles and Local Moran's I figures |
| [05 · Appendix experiments](notebooks/05_appendix_experiments.ipynb) | Genus-blocked and component-ablation figures, two spatial sensitivity figures, and the attribution stability table |
