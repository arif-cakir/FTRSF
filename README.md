# FTRSF · Federated Transfer Learning via Random Survival Forests

FTRSF predicts time to an event at a target site using random survival forests (RSFs) trained at auxiliary sites. In one round, the target receives the fitted auxiliary forests. Each forest estimates the cumulative hazard for each target patient at a shared time horizon. The target site adds those estimates to its covariates as pseudo-features and fits a final RSF on its own training outcomes. The same auxiliary forests generate the pseudo-features for held-out target patients.

The experiments simulate sites using separate data partitions. They compare FTRSF with **RSF-Tar** (target training data alone), **RSF-Agg** (pooled target and auxiliary training data), and **FedSurF** (an ensemble of trees sampled from site-specific forests, labeled `FedSurf` in the code and CSVs). [Model implementations](models.py) · [Evaluation code](evaluation.py)

## Inspect the recorded results

The repository includes the LaTeX sources for the study tables and PNGs of the paired forest plots. [SUPPORT table](paper_revised_nov26/tables/real/real_support.tex) · [Synthetic tables](paper_revised_nov26/tables/synth) · [Forest plots](figures/forest_plots)

To check one table entry, run this Python example from the repository root with pandas installed. For SUPPORT with three uniformly partitioned sites, the mean FTRSF C-index is **0.7104** across 20 target train/test splits, reported as **71.04%** in the table.

```python
import pandas as pd

runs = pd.read_csv("results/detailed_results_real.csv")
setting = runs.query("dataset == 'SUPPORT' and partition == 'uniform_split' and num_sites == 3")
print(setting.groupby("model")["c_index"].agg(["count", "mean"]).round(4))
```

For uniform partitions with **10 sites**, run 17 appears twice for `RSF-Tar`, `FTRSF`, and `FedSurf`. Each pair has identical metric values. The saved SUPPORT table includes these extra rows. For a new summary, count each `(dataset, partition, num_sites, model, run_number)` combination once.

## Installation

The notebooks record Python 3.12.0 and `pycox` 0.3.0. The commands below create a Python 3.12 environment on macOS or Linux. The remaining package versions are unpinned.

```bash
git clone https://github.com/arif-cakir/FTRSF.git
cd FTRSF
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scipy scikit-learn scikit-survival joblib matplotlib torch pycox==0.3.0
python main.py --help
```

## Fit one FTRSF model

This example generates one target site and four auxiliary sites. It uses two-fold cross-validation and 20 trees per forest. [Synthetic data generator](data_generation.py)

```python
from data_generation import federated_data_generation
from evaluation import experiment_eval

target, auxiliary = federated_data_generation(test_size=100, random_state=1773)
scores = experiment_eval(
    target_site=target,
    aux_sites=auxiliary,
    model_name="FTRSF",
    cv=2,
    param_grid={"randomsurvivalforest__n_estimators": [20]},
    random_state=1773,
)
print({metric: values[0] for metric, values in scores.items()})
```

All four metrics use the target test set. Harrell’s C-index and the IPCW C-index use scalar risk scores. Mean cumulative/dynamic AUC uses time-specific cumulative hazards, and the integrated Brier score (IBS) uses survival probabilities. Higher concordance and AUC indicate better discrimination. Lower IBS indicates smaller prediction error.

## Run the experiments

| Command | Experiment | Saved run-level results |
|---|---|---|
| `python main.py synth` | Five sites under linear proportional hazards (PH), nonlinear PH, and non-PH, with varying site sizes, censoring, and coefficient heterogeneity | [Synthetic CSV](results/detailed_results_synth.csv) |
| `python main.py real` | SUPPORT with 3, 6, or 10 sites under uniform or label-skewed partitioning | [SUPPORT CSV](results/detailed_results_real.csv) |
| `python main.py pseudo` | Sensitivity to the time horizon used to construct the auxiliary pseudo-features | [Horizon CSV](results/detailed_results_pseudo_feature.csv) |
| `python main.py risk` | Negative-transfer analysis using all, no, compatible, or conflicting auxiliary-site predictions | [Transfer CSV](results/detailed_results_transfer_risk.csv) |

The SUPPORT experiment loads 8,873 records using `pycox.datasets.support.read_df()` and requires network access on the first download. The smallest partition is the target site. Each repetition holds out 30% of its records, stratified by event status. [Original SUPPORT study](https://pubmed.ncbi.nlm.nih.gov/7474243/) · [Dataset distributed by pycox](https://github.com/havakv/pycox#datasets) · [Site partitioning](data_splits.py)

Experiment settings are in `Config`. The `real` command defaults to 100 repetitions. For the 20-split SUPPORT design, call `run_real_experiments(Config(repeats=20))` from `main`. The `pseudo` default is non-PH. For the saved linear-PH design, call `run_pseudo_feature_sensitivity_analysis(Config(pseudo_ph_type_list=("linear",)))` from the same module. The `risk` runner holds the simulated data fixed across repetitions and varies the model seed. [Experiment configuration and runners](main.py)

The current synthetic generator draws the five binary covariates with the same seed, so their values are identical within each site. [Covariate generation](data_generation.py#L28-L43)

New runs write timestamped CSVs under `results/`. The reporting notebook reads the four named CSVs above and generates LaTeX tables and forest plots. To open it from the repository root, install JupyterLab with `python -m pip install jupyterlab` and run `jupyter lab testing.ipynb`. [Reporting notebook](testing.ipynb)

## References

- Archetti and Matteucci (2023). *Federated Survival Forests*. [Paper](https://doi.org/10.1109/IJCNN54540.2023.10190999)
- Archetti et al. (2023). *Heterogeneous Datasets for Federated Survival Analysis Simulation*. [Paper](https://arxiv.org/abs/2301.12166)

When citing this implementation, include the repository URL and the commit used for the analysis. Run `git rev-parse HEAD` to obtain the commit identifier.
