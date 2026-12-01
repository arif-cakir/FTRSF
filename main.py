"""Run federated survival experiments using the project's existing helpers.

Usage (place this file beside the existing project modules):
    python main_refactored.py synth
    python main_refactored.py real
    python main_refactored.py pseudo

The explicit project imports below assume the module locations indicated by
those names; adjust them if the functions are defined elsewhere in the project.
"""

from __future__ import annotations

import argparse
import logging
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.model_selection import train_test_split

from data_generation import federated_data_generation
from evaluation import experiment_eval
from utils import add_line_to_csv_real, add_line_to_csv_synth, add_line_to_csv_pseudo, add_line_to_csv_transfer_risk, get_site_data

logger = logging.getLogger(__name__)


@dataclass
class Config:
    # General settings.
    random_state: int = 1773
    repeats: int = 100
    n_jobs: int = 1
    results_dir: str = "./results"
    model_list: tuple[str, ...] = (
        "RSF-Tar", 
        "FedSurf", 
        "FTRSF", 
        "RSF-Agg"
        )
    num_time_points_train: int = 100
    cv_folds: int = 5
    use_scaler: bool = False

    # Synthetic settings. The earlier generator expects an integer test count.
    synthetic_test_size: int = 1000
    n_list: tuple[tuple[int, ...], ...] = (
        (200, 200, 200, 200, 200),
        (50, 200, 200, 200, 200),
    )
    p: tuple[int, ...] = (10, 10, 10, 10, 10)
    censoring_rate_list: tuple[tuple[float, ...], ...] = (
        (0.5, 0.26, 0.32, 0.3, 0.31),
        (0.3, 0.3, 0.3, 0.3, 0.3),
    )
    sigma_square_list: tuple[float, ...] = (0.1, 1.0)
    ph_type_list: tuple[str, ...] = ("linear", "nonlinear", "non-ph")

    # pseudo-feature horizon sensitivity analysis setting. 4 different terminal time selection
    
    pseudo_repeats: int = 100
    pseudo_n_jobs: int = -4
    pseudo_results_dir: str = "./results/pseudo_feature_sensitivity_analysis"
    pseudo_model_list: tuple[str, ...] = ("FTRSF",)
    pseudo_num_time_points_train: int = 100
    pseudo_cv_folds: int = 5
    pseudo_use_scaler: bool = False

    # Synthetic settings. The earlier generator expects an integer test count.
    pseudo_synthetic_test_size: int = 1000
    pseudo_n_list: tuple[tuple[int, ...], ...] = (
        (50, 200, 200, 200, 200),
    )
    pseudo_p: tuple[int, ...] = (10, 10, 10, 10, 10)
    pseudo_censoring_rate_list: tuple[tuple[float, ...], ...] = (
        (0.3, 0.3, 0.3, 0.3, 0.3),
    )
    pseudo_sigma_square_list: tuple[float, ...] = (1.0,)
    pseudo_ph_type_list: tuple[str, ...] = (
        #"linear",
        "non-ph",)
    pseudo_sensitivity_analysis_type: tuple[str, ...] = (None, "single_horizon_1","single_horizon_2", "two_horizons")

  
    # negative transfer risk sensitivity analysis setting. 4 different terminal time selection
    
    transfer_risk_repeats: int = 100
    transfer_risk_n_jobs: int = -4
    transfer_risk_results_dir: str = "./results/transfer_risk_sensitivity_analysis"
    transfer_risk_model_list: tuple[str, ...] = ("FTRSF",)
    transfer_risk_num_time_points_train: int = 100
    transfer_risk_cv_folds: int = 5
    transfer_risk_use_scaler: bool = False

    # Synthetic settings. The earlier generator expects an integer test count.
    transfer_risk_synthetic_test_size: int = 1000
    transfer_risk_n_list: tuple[tuple[int, ...], ...] = (
        (50, 200, 200, 200, 200),
    )
    transfer_risk_p: tuple[int, ...] = (10, 10, 10, 10, 10)
    transfer_risk_censoring_rate_list: tuple[tuple[float, ...], ...] = (
        (0.6, 0.3, 0.3, 0.3, 0.3),
    )
    transfer_risk_sigma_square_list: tuple[float, ...] = (1.0,)
    transfer_risk_ph_type_list: tuple[str, ...] = ("linear",)
    transfer_risk_scenario: tuple[str, ...] = (None, "target_only","compatible", "conflicting")
    
    # Real-data settings. Only the target train/test split varies by repetition.
    real_test_size: float = 0.3
    client_list: tuple[int, ...] = (3, 6, 10)
    real_world_dataset_list: tuple[str, ...] = ("SUPPORT",)
    split_type_list: tuple[str, ...] = ("label_skewed_split","uniform_split")
    alpha: float = 0.1
    num_bins: int = 10

    param_grid: dict[str, list] = field(default_factory=lambda: {
        "randomsurvivalforest__n_estimators": [50, 100, 200],
        "randomsurvivalforest__max_depth": [5, 10, None],
        "randomsurvivalforest__min_samples_split": [2, 10],
        "randomsurvivalforest__min_samples_leaf": [1, 5],
    })

    def __post_init__(self) -> None:
        if self.repeats < 1:
            raise ValueError("repeats must be positive.")
        if not isinstance(self.synthetic_test_size, int) or self.synthetic_test_size < 1:
            raise ValueError("synthetic_test_size must be a positive integer.")
        if not 0 < self.real_test_size < 1:
            raise ValueError("real_test_size must be a fraction between 0 and 1.")
        if not self.p or len(set(self.p)) != 1:
            raise ValueError("All synthetic sites must have the same feature count.")
        for values in (*self.n_list, *self.censoring_rate_list):
            if len(values) != len(self.p):
                raise ValueError("Each synthetic scenario must match the number of sites in p.")


def start_experiment(config: Config, prefix: str) -> str:
    Path(config.results_dir).mkdir(parents=True, exist_ok=True)
    name = f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}"
    logger.info("Results: %s", Path(config.results_dir) / f"{name}.csv")
    return name


def evaluate_models(
    config: Config,
    target_site: dict,
    aux_sites: dict,
    seed: int,
    *,
    ph_type: str | None = None,
    pseudo_feature_sensitivity_analysis: str | None = None,
    transfer_risk_scenario: str | None = None,
):
    """Evaluate every model on equivalent, isolated copies of one dataset."""

    for model in config.model_list:
        # Copies protect shared data if an existing model helper mutates inputs.
        target_copy = deepcopy(target_site)
        aux_copy = deepcopy(aux_sites)
        param_grid = deepcopy(config.param_grid)
        np.random.seed(seed)  # Compatibility with helpers using NumPy's global RNG.
        start = perf_counter()
        results = experiment_eval(
            target_site=target_copy,
            aux_sites=aux_copy,
            model_name=model,
            param_grid=param_grid,
            cv=config.cv_folds,
            use_scaler=config.use_scaler,
            num_time_points_train=config.num_time_points_train,
            pseudo_feature_sensitivity_analysis=pseudo_feature_sensitivity_analysis,
            transfer_risk_scenario = transfer_risk_scenario,
            random_state=seed,
            n_jobs = config.n_jobs
        )
        elapsed = perf_counter() - start
        yield model, results, elapsed


def log_result(config, repeat, model, seed, results, elapsed, context):
    logger.info(
        "%03d/%03d | Model: %s | C-Index: %.2f | Seed: %d | %.2f s | %s",
        repeat + 1, config.repeats, model, results["C-Index"][0],
        seed, elapsed, context,
    )


def log_data_summary(target_site: dict, aux_sites: dict) -> None:
    outcomes = {
        "target/train": target_site["y_train"],
        "target/test": target_site["y_test"],
        **{name: site["y"] for name, site in aux_sites.items()},
    }
    for name, y in outcomes.items():
        logger.info(
            "%s | n=%d | Censored: %.1f%% | Median observed time: %.2f",
            name, len(y), 100 * (1 - np.mean(y["event"])),
            np.median(y["time"]),
        )
    if aux_sites:
        logger.info(
            "Auxiliary median of site medians: %.2f",
            np.median([np.median(site["y"]["time"]) for site in aux_sites.values()]),
        )

def run_pseudo_feature_sensitivity_analysis(config: Config) -> None:
    """Evaluate each FTRSF horizon strategy on identical data per repetition.

    The existing CSV schema has no sensitivity column. Each variant is stored
    under a distinct model label, while experiment_eval always receives the
    actual model name 'FTRSF'. This retains compatibility with CSV utilities
    and permits run-paired comparisons using model + run_number + scenario.
    """
    # Use pseudo_* options without changing the ordinary synth/real settings.
    pseudo_config = replace(
        config,
        repeats=config.pseudo_repeats,
        n_jobs=config.pseudo_n_jobs,
        results_dir=config.pseudo_results_dir,
        model_list=config.pseudo_model_list,
        num_time_points_train=config.pseudo_num_time_points_train,
        cv_folds=config.pseudo_cv_folds,
        use_scaler=config.pseudo_use_scaler,
        synthetic_test_size=config.pseudo_synthetic_test_size,
        n_list=config.pseudo_n_list,
        p=config.pseudo_p,
        censoring_rate_list=config.pseudo_censoring_rate_list,
        sigma_square_list=config.pseudo_sigma_square_list,
        ph_type_list=config.pseudo_ph_type_list,
    )
    experiment_name = start_experiment(
        pseudo_config, "detailed_results_pseudo_feature_sensitivity_analysis"
    )

    scenarios = product(
        pseudo_config.censoring_rate_list,
        pseudo_config.sigma_square_list,
        pseudo_config.n_list,
        pseudo_config.ph_type_list,
    )

    for censoring_rates, sigma_square, sample_sizes, ph_type in scenarios:
        context = (
            f"PH: {ph_type} | Size: {sample_sizes} | "
            f"Censoring: {censoring_rates} | sigma^2: {sigma_square}"
        )

        for repeat in range(pseudo_config.repeats):
            seed = pseudo_config.random_state + repeat * 1000
            np.random.seed(seed)
            # Generate data ONCE per repetition; all horizon settings see the
            # same target train/test split and the same auxiliary observations.
            target_site, aux_sites = federated_data_generation(
                n=list(sample_sizes),
                p=list(pseudo_config.p),
                censoring_rate=list(censoring_rates),
                sigma_square=sigma_square,
                test_size=pseudo_config.synthetic_test_size,
                ph_type=ph_type,
                random_state=seed,
            )

            for horizon in config.pseudo_sensitivity_analysis_type:
                for model, results, elapsed in evaluate_models(
                    pseudo_config,
                    target_site,
                    aux_sites,
                    seed,
                    ph_type=ph_type,
                    pseudo_feature_sensitivity_analysis=horizon,
                ):
                    # Distinct labels avoid overwriting/mixing the variants
                    # without requiring changes to add_line_to_csv_synth().
                    variant_label = model if horizon is None else f"{model}_{horizon}"
                    add_line_to_csv_pseudo(
                        run_number=repeat + 1,
                        sample_size=list(sample_sizes),
                        censoring_rates=list(censoring_rates),
                        sigma_square=sigma_square,
                        elapsed=elapsed,
                        model=model,
                        ph_type=ph_type,
                        sensitivity_analysis=horizon,
                        results=results,
                        experiment_name=experiment_name,
                        save_path=pseudo_config.results_dir,
                    )
                    log_result(
                        pseudo_config, repeat, variant_label, seed, results,
                        elapsed, f"{context} | Horizon: {horizon or 'default'}",
                    )


def run_transfer_risk_sensitivity_analysis(config: Config) -> None:
    """Evaluate each FTRSF horizon strategy on identical data per repetition.

    The existing CSV schema has no sensitivity column. Each variant is stored
    under a distinct model label, while experiment_eval always receives the
    actual model name 'FTRSF'. This retains compatibility with CSV utilities
    and permits run-paired comparisons using model + run_number + scenario.
    """
    # Use pseudo_* options without changing the ordinary synth/real settings.
    transfer_risk_config = replace(
        config,
        repeats=config.transfer_risk_repeats,
        n_jobs=config.transfer_risk_n_jobs,
        results_dir=config.transfer_risk_results_dir,
        model_list=config.transfer_risk_model_list,
        num_time_points_train=config.transfer_risk_num_time_points_train,
        cv_folds=config.transfer_risk_cv_folds,
        use_scaler=config.transfer_risk_use_scaler,
        synthetic_test_size=config.transfer_risk_synthetic_test_size,
        n_list=config.transfer_risk_n_list,
        p=config.transfer_risk_p,
        censoring_rate_list=config.transfer_risk_censoring_rate_list,
        sigma_square_list=config.transfer_risk_sigma_square_list,
        ph_type_list=config.transfer_risk_ph_type_list,
        transfer_risk_scenario = config.transfer_risk_scenario
    )
    experiment_name = start_experiment(
        transfer_risk_config, "detailed_results_transfer_risk_sensitivity_analysis"
    )

    scenarios = product(
        transfer_risk_config.censoring_rate_list,
        transfer_risk_config.sigma_square_list,
        transfer_risk_config.n_list,
        transfer_risk_config.ph_type_list,
    )

    for censoring_rates, sigma_square, sample_sizes, ph_type in scenarios:
        context = (
            f"PH: {ph_type} | Size: {sample_sizes} | "
            f"Censoring: {censoring_rates} | sigma^2: {sigma_square}"
        )

        for repeat in range(transfer_risk_config.repeats):
            seed = transfer_risk_config.random_state + repeat * 1000
            np.random.seed(seed)
            # Generate data ONCE per repetition; all horizon settings see the

            target_site, aux_sites = federated_data_generation(
                n=list(sample_sizes),
                p=list(transfer_risk_config.p),
                censoring_rate=list(censoring_rates),
                sigma_square=sigma_square,
                test_size=transfer_risk_config.synthetic_test_size,
                ph_type=ph_type,
                random_state=transfer_risk_config.random_state,
                transfer_risk_scenario = transfer_risk_config.transfer_risk_scenario
            )

            for transfer_risk_scenario in transfer_risk_config.transfer_risk_scenario:
                for model, results, elapsed in evaluate_models(
                    transfer_risk_config,
                    target_site,
                    aux_sites,
                    seed,
                    ph_type=ph_type,
                    transfer_risk_scenario = transfer_risk_scenario,
                ):
                    # Distinct labels avoid overwriting/mixing the variants
                    # without requiring changes to add_line_to_csv_synth().
                    variant_label = model if transfer_risk_scenario is None else f"{model}_{transfer_risk_scenario}"
                    add_line_to_csv_transfer_risk(
                        run_number=repeat + 1,
                        sample_size=list(sample_sizes),
                        censoring_rates=list(censoring_rates),
                        sigma_square=sigma_square,
                        elapsed=elapsed,
                        model=model,
                        ph_type=ph_type,
                        transfer_risk_scenario=transfer_risk_scenario,
                        results=results,
                        experiment_name=experiment_name,
                        save_path=transfer_risk_config.results_dir,
                    )
                    log_result(
                        transfer_risk_config, repeat, variant_label, seed, results,
                        elapsed, f"{context} | Transfer Risk Scenerio: {transfer_risk_scenario or 'default'}",
                    )

def run_synthetic_experiments(config: Config) -> None:
    experiment_name = start_experiment(config, "detailed_results_synth")
    scenarios = product(
        config.censoring_rate_list,
        config.sigma_square_list,
        config.n_list,
        config.ph_type_list,
    )

    for censoring_rates, sigma_square, sample_sizes, ph_type in scenarios:
        censoring_type = "heterogeneous" if np.std(censoring_rates) > 0.01 else "homogeneous"
        size_type = "heterogeneous" if np.std(sample_sizes) > 0.01 else "homogeneous"
        context = (
            f"PH: {ph_type} | Size: {size_type} | "
            f"Censoring: {censoring_type} | sigma^2: {sigma_square}"
        )

        for repeat in range(config.repeats):
            seed = config.random_state + repeat * 1000
            np.random.seed(seed)
            target_site, aux_sites = federated_data_generation(
                n=list(sample_sizes),
                p=list(config.p),
                censoring_rate=list(censoring_rates),
                sigma_square=sigma_square,
                test_size=config.synthetic_test_size,
                ph_type=ph_type,
                random_state=seed,
            )

            for model, results, elapsed in evaluate_models(
                config, target_site, aux_sites, seed, ph_type=ph_type,
            ):
                add_line_to_csv_synth(
                    run_number=repeat + 1,
                    sample_size=list(sample_sizes),
                    censoring_rates=list(censoring_rates),
                    sigma_square=sigma_square,
                    ph_type=ph_type,
                    model=model,
                    elapsed = elapsed,
                    results=results,
                    experiment_name=experiment_name,
                    save_path=config.results_dir,
                )
                log_result(config, repeat, model, seed, results, elapsed, context)


def run_real_experiments(config: Config) -> None:
    experiment_name = start_experiment(config, "detailed_real_results")
    scenarios = product(
        config.real_world_dataset_list,
        config.split_type_list,
        config.client_list,
    )

    for dataset, split_type, num_sites in scenarios:
        context = f"Dataset: {dataset} | Split: {split_type} | Sites: {num_sites}"
        logger.info(context)
        sites = get_site_data(
            dataset_name=dataset,
            num_sites=num_sites,
            split_type=split_type,
            split_seed=config.random_state,
            min_samples=2,
            alpha=config.alpha,
            num_bins=config.num_bins,
            random_state=config.random_state,
        )
        target = sites["site_0"]
        aux_sites = {name: data for name, data in sites.items() if name != "site_0"}

        for repeat in range(config.repeats):
            seed = config.random_state + repeat * 1000
            X_train, X_test, y_train, y_test = train_test_split(
                target["X"],
                target["y"],
                test_size=config.real_test_size,
                random_state=seed,
                stratify=target["y"]["event"],
            )
            target_site = dict(
                X_train=X_train, X_test=X_test,
                y_train=y_train, y_test=y_test,
            )
            log_data_summary(target_site, aux_sites)

            for model, results, elapsed in evaluate_models(
                config, target_site, aux_sites, seed,
            ):
                add_line_to_csv_real(
                    run_number=repeat + 1,
                    dataset=dataset,
                    time_spent=elapsed,
                    partition=split_type,
                    num_sites=num_sites,
                    model=model,
                    results=results,
                    experiment_name=experiment_name,
                    save_path=config.results_dir,
                )
                log_result(config, repeat, model, seed, results, elapsed, context)


def main() -> None:
    parser = argparse.ArgumentParser(description="Federated survival experiment runner")
    parser.add_argument("dataset", choices=("synth", "real", "pseudo", "risk"))
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    config = Config()
    runners = {
        "synth": run_synthetic_experiments,
        "real": run_real_experiments,
        "pseudo": run_pseudo_feature_sensitivity_analysis,
        "risk": run_transfer_risk_sensitivity_analysis,
    }
    runner = runners[args.dataset]
    start = perf_counter()
    runner(config)
    logger.info("Experiments completed in %.2f seconds.", perf_counter() - start)


if __name__ == "__main__":
    main()
