# FTRSF · Federated Transfer Learning via Random Survival Forests

FTRSF predicts time to an event at a target site using random survival forests (RSFs) trained at auxiliary sites. In one round, the target receives the fitted auxiliary forests. Each forest estimates the cumulative hazard for each target patient at a shared time horizon. The target site adds those estimates to its covariates as pseudo-features and fits a final RSF on its own training outcomes. The same auxiliary forests generate the pseudo-features for held-out target patients.

The experiments simulate sites using separate data partitions. They compare FTRSF with **RSF-Tar** (target training data alone), **RSF-Agg** (pooled target and auxiliary training data), and **FedSurF** (an ensemble of trees sampled from site-specific forests, labeled `FedSurf` in the code and CSVs). [Model implementations](models.py) · [Evaluation code](evaluation.py)

## Run the experiments

| Command | Experiment |
|---|---|
| `python main.py synth` | Five sites under linear proportional hazards (PH), nonlinear PH, and non-PH, with varying site sizes, censoring, and coefficient heterogeneity | 
| `python main.py real` | SUPPORT with 3, 6, or 10 sites under uniform or label-skewed partitioning | 
| `python main.py pseudo` | Sensitivity to the time horizon used to construct the auxiliary pseudo-features |
| `python main.py risk` | Negative-transfer analysis using all, no, compatible, or conflicting auxiliary-site predictions |


## References

- Archetti and Matteucci (2023). *Federated Survival Forests*. [Paper](https://doi.org/10.1109/IJCNN54540.2023.10190999)
- Archetti et al. (2023). *Heterogeneous Datasets for Federated Survival Analysis Simulation*. [Paper](https://arxiv.org/abs/2301.12166)