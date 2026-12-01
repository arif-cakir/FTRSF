"""Dataset, evaluation, prediction, and CSV helpers for survival experiments."""

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pycox import datasets
from sklearn.utils.validation import check_is_fitted
from sksurv.nonparametric import CensoringDistributionEstimator

from data_splits import label_skewed_split


_METRIC_NAMES = ("C-Index", "C-Index IPCW", "IBS", "AUC")


def load_dataset(name: str) -> pd.DataFrame:
    """Load a pycox dataset with standardized ``time`` and ``event`` columns.

    FLCHAIN additionally receives the original missing-value filtering,
    categorical conversions, and positional feature names (``x0``, ``x1``, ...).
    """
    name = name.lower()

    try:
        dataset = getattr(datasets, name)
    except AttributeError as exc:
        available = ", ".join(getattr(datasets, "__all__", ()))
        raise ValueError(
            f"Dataset '{name}' is not available in pycox.datasets. "
            f"Available datasets: {available}"
        ) from exc

    if name == "flchain":
        df = dataset.read_df(processed=False)
        df = (
            df.drop(columns=["chapter"])
            .loc[lambda frame: frame["creatinine"].notna()]
            .reset_index(drop=True)
            .assign(sex=lambda frame: frame["sex"] == "M")
        )

        categorical = ["sample.yr", "flc.grp"]
        for column in categorical:
            df[column] = df[column].astype("category")
        for column in df.columns.drop(categorical):
            df[column] = df[column].astype("float32")

        df.columns = [f"x{i}" for i in range(len(df.columns) - 2)] + [
            "duration",
            "event",
        ]
    else:
        df = dataset.read_df()

    df["time"] = df["duration"].astype("float32")
    return df.drop(columns=["duration"])


def get_site_data(
    dataset_name: str = "metabric",
    num_sites: int = 5,
    split_type: str = "uniform_split",
    split_seed: int = 1773,
    min_samples: int = 2,
    alpha: float = 0.5,
    test_size: float = 0.3,
    num_bins: int = 10,
    random_state: int = 1773,
):
    """Load a dataset and return the site structure from ``label_skewed_split``.

    Supported modes are ``uniform_split`` and ``label_skewed_split``.
    Uniform splitting retains the existing large-alpha approximation and uses
    the splitter's default number of bins. ``num_bins`` applies to label skew.
    ``split_seed`` seeds NumPy's global generator; ``random_state`` is forwarded
    separately to the splitter.
    """
    if split_type == "quantity_skewed_split":
        raise NotImplementedError(
            "quantity_skewed_split is not implemented in get_site_data."
        )
    if split_type not in {"uniform_split", "label_skewed_split"}:
        raise ValueError(
            "split_type must be 'uniform_split' or 'label_skewed_split'."
        )

    dataset = load_dataset(dataset_name)
    X = dataset.drop(columns=["time", "event"]).to_numpy()
    y = np.array(
        list(zip(dataset["event"], dataset["time"])),
        dtype=[("event", bool), ("time", float)],
    )

    split_kwargs = {
        "num_sites": num_sites,
        "X": X,
        "y": y,
        "min_samples": min_samples,
        "alpha": 1e11 if split_type == "uniform_split" else alpha,
        "test_size": test_size,
        "random_state": random_state,
    }
    if split_type == "label_skewed_split":
        split_kwargs["num_bins"] = num_bins

    np.random.seed(split_seed)
    return label_skewed_split(**split_kwargs)


def time_calc(target_site, aux_sites, num_time_points: int = 10, type: str = "train"):
    """Build a time grid from the common observed follow-up range across sites.

    Training grids span the 10th to 99th percentiles of unique observed times
    inside that range, including censored observations. Empty auxiliary sites
    are ignored; at least one auxiliary site must contain observations.

    For ``type='train'``, return the time grid. For ``type='test'``, return
    ``(times, y_test_eval)``, where the test outcomes are administratively.
    censored on a copy at the training-derived cutoff. The test grid excludes
    its upper endpoint. The ``type`` keyword is retained for existing callers.
    """
    if type not in {"train", "test"}:
        raise ValueError("type must be 'train' or 'test'.")
    if num_time_points < 1:
        raise ValueError("num_time_points must be at least 1.")
    if type == "test" and num_time_points < 2:
        raise ValueError("At least two evaluation times are required for IBS.")

    #Sadece training yaparken eventlar alınacak, testte hepsi alınacak

    target_y_train = target_site["y_train"]

    if type == "train":
        # Only observed event times
        target_times = target_y_train["time"][target_y_train["event"]]

        aux_times = [
            site["y"]["time"][site["y"]["event"]]
            for site in aux_sites.values()
            if np.any(site["y"]["event"])
        ]

    else:
        # All observed times, including censored observations
        target_times = target_y_train["time"]

        aux_times = [
            site["y"]["time"]
            for site in aux_sites.values()
            if len(site["y"]) > 0
        ]

    if target_times.size == 0:
        raise ValueError("The target training data must contain observed times.")

    aux_times = [
        site["y"]["time"] for site in aux_sites.values() if len(site["y"]) > 0
    ]
    if not aux_times:
        raise ValueError("At least one auxiliary site must contain observed times.")

    time_arrays = [target_times, *aux_times]
    min_time = max(times.min() for times in time_arrays)
    max_time = min(times.max() for times in time_arrays)

    unique_times = np.unique(np.concatenate(time_arrays))
    common_times = unique_times[
        (unique_times >= min_time) & (unique_times <= max_time)
    ]
    if common_times.size == 0:
        raise ValueError("The sites have no observed times in a common interval.")

    if type == "train" and common_times.size < num_time_points:
        print(
            f"Warning: Number of unique train times {common_times.size} is less "
            f"than num_time_points {num_time_points}. "
            f"Reducing num_time_points to {common_times.size}."
        )
        num_time_points = common_times.size

    time_horizon = np.linspace(
        np.percentile(common_times, q=10),
        np.percentile(common_times, q=99),
        num_time_points,
    )
    if type == "train":
        
        return time_horizon

    target_y_test = target_site["y_test"]
    tau = float(time_horizon[-1])
    train_max = float(target_y_train["time"].max())
    if not np.isfinite(tau) or tau >= train_max:
        raise ValueError(
            f"Administrative cutoff tau={tau} must be finite "
            f"and below the training maximum {train_max}."
        )

    # Use the same censoring reference sample as the evaluation metrics.
    censoring = CensoringDistributionEstimator().fit(target_y_train)
    g_tau = float(censoring.predict_proba(np.array([tau]))[0])
    if not np.isfinite(g_tau) or g_tau <= 0:
        raise ValueError(
            f"Censoring survival probability is invalid at tau={tau}: "
            f"G(tau)={g_tau}. Choose an earlier cutoff."
        )

    y_test_eval = target_y_test.copy()
    beyond_tau = target_y_test["time"] > tau
    y_test_eval["time"][beyond_tau] = tau
    y_test_eval["event"][beyond_tau] = False

    test_event_times = y_test_eval["time"][y_test_eval["event"]]
    if test_event_times.size == 0:
        raise ValueError(
            "No observed test events remain at or before tau. "
            "AUC cannot be evaluated over this interval."
        )

    lower = max(float(time_horizon[0]), float(test_event_times.min()))
    upper = min(tau, float(y_test_eval["time"].max()))
    if lower >= upper:
        raise ValueError(
            f"No usable evaluation interval: lower={lower}, upper={upper}."
        )

    # Exclude both the cutoff and maximum test follow-up from the grid.
    times = np.linspace(lower, upper, num_time_points, endpoint=False)
    if np.any(np.diff(times) <= 0):
        raise ValueError(
            "The evaluation interval is too narrow to create distinct time points."
        )

    return times, y_test_eval


def predict_survival_outputs(
    X,
    model,
    times,
    *,
    risk_method: Literal["last", "sum", "native"] = "native",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict survival probabilities, cumulative hazards, and scalar risks.

    Parameters
    ----------
    X : array-like or DataFrame, shape (n_samples, n_features)
        Already-preprocessed features, ordered as expected by every tree.
    model : object with estimators_
        Contains fitted sksurv SurvivalTree instances.
        The enclosing model does not need to have been fitted.
    times : array-like, shape (n_times,)
        Finite, nonnegative, strictly increasing evaluation times,
        within the intersection of the trees' stored time ranges.
    risk_method : {"last", "sum", "native"}
        "last": averaged cumulative hazard at times[-1].
        "sum": sum of averaged cumulative hazards over supplied times.
        "native": average of tree.predict(X), using each tree's own grid.

    Returns
    -------
    survival : ndarray, shape (n_samples, n_times)
    cumulative_hazard : ndarray, shape (n_samples, n_times)
    risk : ndarray, shape (n_samples,)
    """
    if risk_method not in {"last", "sum", "native"}:
        raise ValueError("risk_method must be 'last', 'sum', or 'native'.")

    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size == 0:
        raise ValueError("times must be a nonempty 1-D array.")
    if not np.all(np.isfinite(times)) or np.any(times < 0):
        raise ValueError("times must contain finite, nonnegative values.")
    if np.any(np.diff(times) <= 0):
        raise ValueError("times must be strictly increasing.")

    if not hasattr(X, "shape"):
        X = np.asarray(X)
    if len(X.shape) != 2 or X.shape[0] == 0:
        raise ValueError("X must be a nonempty 2-D feature matrix.")

    trees = getattr(model, "estimators_", None)
    if trees is None or len(trees) == 0:
        raise ValueError("model.estimators_ must contain fitted survival trees.")

    # Validate component trees, allowing a manually assembled forest container.
    for tree in trees:
        check_is_fitted(tree, attributes=["tree_", "unique_times_"])
        if getattr(tree, "low_memory", False):
            raise ValueError(
                "Curve prediction requires low_memory=False during fitting."
            )

    lower = max(tree.unique_times_[0] for tree in trees)
    upper = min(tree.unique_times_[-1] for tree in trees)
    if lower > upper:
        raise ValueError("The trees have no overlapping stored time range.")
    if times[0] < lower or times[-1] > upper:
        raise ValueError(
            f"times must lie in the common stored time range [{lower:g}, {upper:g}]."
        )

    shape = (X.shape[0], times.size)
    survival = np.zeros(shape, dtype=float)
    cumulative_hazard = np.zeros(shape, dtype=float)
    risk = np.zeros(X.shape[0], dtype=float)
    X_array = X.to_numpy() if isinstance(X, pd.DataFrame) else X

    for tree in trees:
        X_tree = X if hasattr(tree, "feature_names_in_") else X_array
        indices = np.searchsorted(tree.unique_times_, times, side="right") - 1
        survival += tree.predict_survival_function(X_tree, return_array=True)[
            :, indices
        ]
        cumulative_hazard += tree.predict_cumulative_hazard_function(
            X_tree, return_array=True
        )[:, indices]
        if risk_method == "native":
            risk += tree.predict(X_tree)

    survival /= len(trees)
    cumulative_hazard /= len(trees)
    if risk_method == "last":
        risk = cumulative_hazard[:, -1].copy()
    elif risk_method == "sum":
        risk = cumulative_hazard.sum(axis=1)
    else:
        risk /= len(trees)

    if not all(
        np.all(np.isfinite(array))
        for array in (survival, cumulative_hazard, risk)
    ):
        raise ValueError(
            "Predictions contain NaN or infinity; inspect the fitted trees."
        )

    return survival, cumulative_hazard, risk


def _metric_values(results) -> list:
    """Extract the first value for each metric in the existing CSV order."""
    return [results[name][0] for name in _METRIC_NAMES]


def _append_csv_row(row, columns, experiment_name: str, save_path: str) -> None:
    """Append a result row, writing a header only when creating the file."""
    df = pd.DataFrame([row], columns=columns)
    results_path = Path(save_path)
    results_path.mkdir(parents=True, exist_ok=True)
    file_path = results_path / f"{experiment_name}.csv"
    df.to_csv(file_path, mode="a", header=not file_path.exists(), index=False)


def add_line_to_csv_synth(
    run_number: int,
    sample_size: int,
    censoring_rates: float,
    sigma_square: float,
    elapsed: float,
    model: str,
    ph_type: str,
    results,
    experiment_name: str,
    save_path: str = "./results",
) -> None:
    """Append synthetic results, retaining the original schema and metric values."""
    columns = [
        "run_number", "sample_size", "censoring_rate", "sigma_square", "ph_type",
        "time spent", "model", *_METRIC_NAMES,
    ]
    row = [
        run_number, sample_size, censoring_rates, sigma_square, ph_type,
        elapsed, model, *_metric_values(results),
    ]
    _append_csv_row(row, columns, experiment_name, save_path)

def add_line_to_csv_pseudo(
    run_number: int,
    sample_size: list[int],
    censoring_rates: list[float],
    sigma_square: float,
    elapsed: float,
    model: str,
    ph_type: str,
    sensitivity_analysis: str | None,
    results,
    experiment_name: str,
    save_path: str = "./results",
) -> None:

    horizon_label = (
        "default" if sensitivity_analysis is None
        else sensitivity_analysis
    )

    model_label = (
        model if sensitivity_analysis is None
        else f"{model}_{sensitivity_analysis}"
    )

    columns = [
        "run_number", "sample_size", "censoring_rate",
        "sigma_square", "ph_type", "sensitivity_analysis",
        "time spent", "model", *_METRIC_NAMES,
    ]

    row = [
        run_number, sample_size, censoring_rates,
        sigma_square, ph_type, horizon_label,
        elapsed, model_label, *_metric_values(results),
    ]

    _append_csv_row(row, columns, experiment_name, save_path)


def add_line_to_csv_transfer_risk(
    run_number: int,
    sample_size: list[int],
    censoring_rates: list[float],
    sigma_square: float,
    elapsed: float,
    model: str,
    ph_type: str,
    transfer_risk_scenario: str | None,
    results,
    experiment_name: str,
    save_path: str = "./results",
) -> None:

    transfer_risk_label = (
        "default" if transfer_risk_scenario is None
        else transfer_risk_scenario
    )

    model_label = (
        model if transfer_risk_scenario is None
        else f"{model}_{transfer_risk_scenario}"
    )

    columns = [
        "run_number", "sample_size", "censoring_rate",
        "sigma_square", "transfer_risk_scenario", "ph_type",
        "time spent", "model", *_METRIC_NAMES,
    ]

    row = [
        run_number, sample_size, censoring_rates,
        sigma_square, transfer_risk_label, ph_type,
        elapsed, model_label, *_metric_values(results),
    ]

    _append_csv_row(row, columns, experiment_name, save_path)
    
def add_line_to_csv_real(
    run_number: int,
    time_spent: float,
    dataset: str,
    num_sites: int,
    partition: int,
    model: str,
    results,
    experiment_name: str,
    save_path: str = "./results",
) -> None:
    """Append real-data results, retaining the original schema and timestamp."""
    columns = [
        "run_number", "datetime", "time_spent", "dataset", "partition",
        "num_sites", "model", "c_index", "c_index_ipcw", "ibs", "auc",
    ]
    row = [
        run_number, pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"), time_spent,
        dataset, partition, num_sites, model, *_metric_values(results),
    ]
    _append_csv_row(row, columns, experiment_name, save_path)


def read_experiment_results(path: str) -> pd.DataFrame:
    """Read an experiment CSV file."""
    return pd.read_csv(path)


def aggregate_data(path: str) -> pd.DataFrame:
    """Compute synthetic-result means and standard deviations by configuration.

    The existing grouping excludes ``ph_type``. Use this on a CSV containing
    one PH scenario, or explicitly extend the grouping before mixing scenarios.
    """
    df = read_experiment_results(path)
    group_columns = ["model", "sample_size", "censoring_rate", "sigma_square"]
    return (
        df.groupby(group_columns)
        .aggregate({name: ["mean", "std"] for name in _METRIC_NAMES})
        .reset_index()
    )

def read_experiment_results(path: str | Path) -> pd.DataFrame:
    """Read the raw results CSV."""
    return pd.read_csv(path)

