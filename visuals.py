from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import ast
import re
import warnings

import matplotlib.pyplot as plt
from scipy.stats import t

from utils import *
"""Standalone runtime visualization for survival experiment CSV files.

Uses only pandas, numpy and matplotlib, with no model-training dependencies.
"""

def plot_runtime_results(
    path: str | Path,
    *,
    models: list[str] | tuple[str, ...] | str | None = None,
    group_by: list[str] | tuple[str, ...] | str | None = None,
    filters: dict | None = None,
    time_unit: Literal["seconds", "minutes", "hours"] = "seconds",
    label_formatter=None,
    expected_runs: int | None = None,
    save_dir: str | Path | None = None,
    file_format: Literal["png", "pdf", "svg"] = "png",
    show: bool = True,
) -> tuple["matplotlib.figure.Figure", pd.DataFrame]:
    """Compare per-setting total and mean elapsed time for all selected models.

    Each experiment setting has one row in TWO horizontally aligned panels:
    - Cumulative runtime: the SUM of observed run times for each model.
    - Mean runtime: the average time per observed run for each model.

    Data must be raw, run-level experiment CSVs. Both synthetic ``time spent``
    and real-data ``time_spent`` columns are recognized. Totals are not
    normalized for unequal run counts; compare means if runs are incomplete.

    Parameters
    ----------
    path : str or Path
        One experiment CSV or a directory of raw CSVs. Files ending with
        ``_summary.csv`` are ignored when reading a directory.
    models : sequence of str, str, or None
        Models to include, in plotting/legend order. None selects all models.
    group_by : sequence of str, str, or None
        Setting columns. Defaults to synthetic ``ph_type, sample_size,
        censoring_rate, sigma_square`` or real ``dataset, num_sites,
        partition``. An empty list summarizes all selected settings together.
    filters : dict or None
        Column filters; list-like values select any of the given values.
    time_unit : {"seconds", "minutes", "hours"}
        Plot axis units. Returned summary values are always in seconds.
    label_formatter : callable or None
        Optional function mapping a dict of setting values to its row label.
    expected_runs : int or None
        If supplied, warns about model/setting combinations with a different
        number of valid runs. Does not invent missing observations.
    save_dir : str, Path, or None
        If supplied, writes one two-panel figure and its summary CSV.
    file_format : {"png", "pdf", "svg"}
        Figure file format; defaults to PNG.
    show : bool
        Display the figure with matplotlib when True.

    Returns
    -------
    fig : matplotlib.figure.Figure
    summary : pandas.DataFrame
        One row per setting/model, including ``n_runs``, ``total_seconds``,
        ``mean_seconds``, and ``std_seconds``. Missing combinations remain NaN.

    Examples
    --------
    >>> fig, times = plot_runtime_results(
    ...     "results/synthetic.csv", models=["RSF-Tar", "RSF-Agg", "FedSurF", "FTRSF"],
    ...     expected_runs=100, save_dir="figures", file_format="pdf", show=False,
    ... )
    """
    import ast
    import re
    import warnings

    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    if time_unit not in {"seconds", "minutes", "hours"}:
        raise ValueError("time_unit must be 'seconds', 'minutes', or 'hours'.")
    if file_format not in {"png", "pdf", "svg"}:
        raise ValueError("file_format must be 'png', 'pdf', or 'svg'.")
    if expected_runs is not None and (
        not isinstance(expected_runs, int) or isinstance(expected_runs, bool) or expected_runs < 1
    ):
        raise ValueError("expected_runs must be a positive integer or None.")
    if label_formatter is not None and not callable(label_formatter):
        raise ValueError("label_formatter must be callable or None.")

    source = Path(path)
    if source.is_dir():
        paths = [p for p in sorted(source.glob("*.csv")) if not p.stem.endswith("_summary")]
        frames = []
        for csv_path in paths:
            frame = read_experiment_results(csv_path)
            if "model" not in frame or not {"time_spent", "time spent"}.intersection(frame.columns):
                warnings.warn(f"Skipping CSV without model and runtime columns: {csv_path.name}",
                              UserWarning, stacklevel=2)
                continue
            frames.append(frame)
        if not frames:
            raise ValueError(f"No raw experiment CSVs with model/runtime columns in {source}.")
        df = pd.concat(frames, ignore_index=True)
    else:
        df = read_experiment_results(source)

    if "model" not in df:
        raise ValueError("Results must contain a 'model' column.")
    if not {"time spent", "time_spent"}.intersection(df.columns):
        raise ValueError("Results must contain 'time spent' (synthetic) or 'time_spent' (real).")

    for column, wanted in (filters or {}).items():
        if column not in df.columns:
            raise ValueError(f"Unknown filter column '{column}'.")
        if wanted is None:
            mask = df[column].isna()
        elif isinstance(wanted, (list, tuple, set, frozenset, np.ndarray)):
            mask = df[column].isin(wanted)
        else:
            mask = df[column].eq(wanted)
        df = df.loc[mask]
    if df.empty:
        raise ValueError("No rows remain after filtering.")
    df = df.copy()
    df["_runtime_model"] = df["model"].astype("string").str.strip().str.casefold()
    if df["_runtime_model"].isna().any() or (df["_runtime_model"] == "").any():
        raise ValueError("The 'model' column cannot contain missing or empty names.")

    observed_names = (
        df.drop_duplicates("_runtime_model").set_index("_runtime_model")["model"].astype(str).str.strip()
    )
    if models is None:
        model_keys = observed_names.index.tolist()
    else:
        chosen = [models] if isinstance(models, str) else list(models)
        if not chosen or any(not isinstance(m, str) or not m.strip() for m in chosen):
            raise ValueError("models must contain nonempty names.")
        model_keys = [m.strip().casefold() for m in chosen]
        if len(set(model_keys)) != len(model_keys):
            raise ValueError("models contains repeated names.")
        missing_models = [m for m in chosen if m.strip().casefold() not in observed_names.index]
        if missing_models:
            raise ValueError(f"Unknown models: {missing_models}. Available: {observed_names.tolist()}")
        df = df.loc[df["_runtime_model"].isin(model_keys)].copy()

    if group_by is None:
        has_real = "dataset" in df and df["dataset"].notna().any()
        has_synth = "ph_type" in df and df["ph_type"].notna().any()
        if has_real and has_synth:
            raise ValueError("Mixed synthetic/real CSVs: select a subset with filters or set group_by.")
        defaults = (["dataset", "num_sites", "partition"] if has_real else
                    ["ph_type", "sample_size", "censoring_rate", "sigma_square"])
    
        
        group_columns = [column for column in defaults if column in df.columns]
        if not group_columns:
            raise ValueError("Cannot infer experiment settings; supply group_by.")
    elif isinstance(group_by, str):
        group_columns = [group_by]
    else:
        group_columns = list(group_by)
    group_columns = list(dict.fromkeys(group_columns))
    if any(c not in df.columns for c in group_columns):
        raise ValueError(f"Unknown group_by columns: {[c for c in group_columns if c not in df.columns]}")
    if any(c in {"model", "run_number", "time spent", "time_spent", "_runtime_model"}
           for c in group_columns):
        raise ValueError("group_by must consist of setting columns only.")

    # Reconcile the two established CSV runtime column names when files are combined.
    seconds = pd.Series(np.nan, index=df.index, dtype=float)
    for column in ("time_spent", "time spent"):
        if column in df:
            values = pd.to_numeric(df[column], errors="coerce")
            conflicting = seconds.notna() & values.notna() & ~np.isclose(
                seconds.fillna(0), values.fillna(0), rtol=1e-9, atol=1e-12
            )
            if conflicting.any():
                raise ValueError("Conflicting 'time_spent' and 'time spent' values in the same row.")
            seconds = seconds.combine_first(values)
    if ((seconds < 0) & seconds.notna()).any():
        raise ValueError("Elapsed time must be nonnegative.")
    valid = np.isfinite(seconds.to_numpy(dtype=float))
    if not valid.all():
        warnings.warn(f"Excluding {int((~valid).sum())} rows with missing/nonfinite runtimes.",
                      UserWarning, stacklevel=2)
    df = df.loc[valid].copy()
    df["_runtime_seconds"] = seconds.loc[valid]
    if df.empty:
        raise ValueError("No valid elapsed times remain.")

    # Check duplicates at the *original* configuration granularity, not just
    # group_by: users may intentionally pool several configurations together.
    if "run_number" in df:
        if df["run_number"].isna().any():
            raise ValueError("run_number cannot be missing when checking repeated runs.")
        natural_columns = (
            ["dataset", "num_sites", "partition"]
            if "dataset" in df and df["dataset"].notna().any()
            else ["ph_type", "sample_size", "censoring_rate", "sigma_square"]
        )
        duplicate_keys = list(dict.fromkeys(
            [*group_columns, *(c for c in natural_columns if c in df)]
        ))
        if duplicate_keys:
            duplicate_cols = ["_runtime_model", *duplicate_keys, "run_number"]
            duplicates = df.duplicated(duplicate_cols, keep=False)
            if duplicates.any():
                sample = df.loc[duplicates, ["model", *duplicate_keys, "run_number"]].head(3)
                raise ValueError(
                    "Repeated model + setting + run_number; cannot sum runtimes without "
                    f"double counting. Examples: {sample.to_dict('records')}"
                )

    # A synthetic configuration may contain list-valued values serialized as CSV strings.
    def numeric_vector(value):
        if isinstance(value, str):
            try:
                value = ast.literal_eval(value)
            except (SyntaxError, ValueError):
                return None
        if not isinstance(value, (tuple, list, np.ndarray)) or len(value) < 2:
            return None
        try:
            array = np.asarray(value, dtype=float)
        except (TypeError, ValueError):
            return None
        return array if array.ndim == 1 and np.isfinite(array).all() else None

    def ph_rank(value):
        text = re.sub(r"[^a-z0-9]", "", str(value).casefold())
        return {"linear": 0, "linearph": 0, "nonlinear": 1,
                "nonlinearph": 1, "nonph": 2, "nonproportional": 2}.get(text, 3)

    internal_group = "_runtime_all"
    if not group_columns:
        df[internal_group] = "All selected settings"
    keys = group_columns or [internal_group]
    scenario_table = df[keys].drop_duplicates().copy()
    descriptive_synth = (
        set(group_columns) == {"ph_type", "sample_size", "censoring_rate", "sigma_square"}
        and scenario_table["sample_size"].map(lambda v: numeric_vector(v) is not None).all()
        and scenario_table["censoring_rate"].map(lambda v: numeric_vector(v) is not None).all()
    )
    if "ph_type" in group_columns:
        scenario_table["_ph_order"] = scenario_table["ph_type"].map(ph_rank)
    if descriptive_synth:
        sigma_values = pd.to_numeric(scenario_table["sigma_square"], errors="coerce")
        unique_sigma = sorted(sigma_values.dropna().unique())
        scenario_table["_variance_order"] = sigma_values
        scenario_table["_size_order"] = scenario_table["sample_size"].map(
            lambda v: int(not np.allclose(numeric_vector(v), numeric_vector(v)[0]))
        )
        scenario_table["_censor_order"] = scenario_table["censoring_rate"].map(
            lambda v: int(not np.allclose(numeric_vector(v), numeric_vector(v)[0]))
        )
        scenario_table = scenario_table.sort_values(
            ["_ph_order", "_variance_order", "_size_order", "_censor_order"], kind="stable"
        )
    elif "ph_type" in group_columns:
        scenario_table = scenario_table.sort_values(["_ph_order", *keys], kind="stable")
    else:
        scenario_table = scenario_table.sort_values(keys, kind="stable")
    scenario_table = scenario_table.drop(
        columns=["_ph_order", "_variance_order", "_size_order", "_censor_order"],
        errors="ignore",
    ).reset_index(drop=True)
    scenario_table["setting_index"] = np.arange(len(scenario_table))

    def value_label(value):
        if not isinstance(value, (tuple, list, np.ndarray)) and pd.isna(value):
            return "NA"
        if isinstance(value, (int, float, np.integer, np.floating)):
            return f"{value:g}"
        return str(value)

    friendly = {"num_sites": "sites", "sample_size": "n", "censoring_rate": "censor",
                "sigma_square": "sigma²", "ph_type": "PH"}
    labels = []
    for setting in scenario_table[keys].to_dict("records"):
        if label_formatter is not None:
            label = str(label_formatter({k: setting[k] for k in group_columns}))
        elif descriptive_synth:
            rank = ph_rank(setting["ph_type"])
            ph_name = {0: "Linear PH", 1: "Nonlinear PH", 2: "Non-PH"}.get(
                rank, str(setting["ph_type"])
            )
            sigma = float(setting["sigma_square"])
            variance = ("Low" if sigma == unique_sigma[0] else "High") if len(unique_sigma) == 2 else f"σ²={sigma:g}"
            sizes = numeric_vector(setting["sample_size"])
            censoring = numeric_vector(setting["censoring_rate"])
            size_label = "Balanced" if np.allclose(sizes, sizes[0]) else "Unbalanced"
            censor_label = "Homogeneous" if np.allclose(censoring, censoring[0]) else "Heterogeneous"
            label = " | ".join((ph_name, variance, size_label, censor_label))
        elif group_columns:
            label = " | ".join(
                f"{friendly.get(k, k)}={value_label(setting[k])}" for k in group_columns
            )
        else:
            label = "All selected settings"
        labels.append(label)
    if len(set(labels)) != len(labels):
        # Avoid misleading duplicate abbreviated labels when two settings share
        # the same balance/homogeneity but differ in actual parameters.
        labels = [
            " | ".join(f"{friendly.get(k, k)}={value_label(row[k])}" for k in keys)
            for row in scenario_table[keys].to_dict("records")
        ]
    scenario_table["setting_label"] = labels

    runtime = (
        df.groupby(["_runtime_model", *keys], dropna=False, sort=False)["_runtime_seconds"]
        .agg(n_runs="count", total_seconds="sum", mean_seconds="mean", std_seconds="std")
        .reset_index()
    )
    model_table = pd.DataFrame({"_runtime_model": model_keys})
    summary = scenario_table.merge(model_table, how="cross").merge(
        runtime, on=["_runtime_model", *keys], how="left", validate="one_to_one"
    )
    summary["model"] = summary["_runtime_model"].map(observed_names)
    summary["n_runs"] = summary["n_runs"].fillna(0).astype(int)
    summary = summary.drop(columns=["_runtime_model", internal_group], errors="ignore")
    summary = summary[["setting_index", "setting_label", *group_columns,
                       "model", "n_runs", "total_seconds", "mean_seconds", "std_seconds"]]

    if expected_runs is not None:
        incomplete = (summary["n_runs"] != expected_runs).sum()
        if incomplete:
            warnings.warn(
                f"{incomplete}/{len(summary)} setting/model combinations do not contain "
                f"exactly {expected_runs} valid runs; totals use observed runs only.",
                UserWarning, stacklevel=2,
            )

    divisors = {"seconds": 1.0, "minutes": 60.0, "hours": 3600.0}
    unit = time_unit
    divisor = divisors[unit]
    n_models, n_settings = len(model_keys), len(scenario_table)
    bar_height = 0.78 / n_models
    offsets = (np.arange(n_models) - (n_models - 1) / 2) * bar_height
    # Layout automatically accounts for long setting labels and legend height.
    fig, axes = plt.subplots(
        1, 2, figsize=(max(13, 11 + 0.65 * n_models),
                       max(5, 2.8 + n_settings * max(0.42, n_models * 0.13))),
        sharey=True, layout="constrained",
    )
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = {key: palette[i % len(palette)] for i, key in enumerate(model_keys)}

    separators = []
    if "ph_type" in group_columns:
        ph_values = scenario_table["ph_type"].astype(str).to_numpy()
        separators = [i - 0.5 for i in range(1, n_settings)
                      if ph_values[i] != ph_values[i - 1]]
    for ax, measure, title in zip(
        axes,
        ("total_seconds", "mean_seconds"),
        ("Cumulative runtime (sum over runs)", "Mean runtime per run"),
    ):
        for i, key in enumerate(model_keys):
            values = summary.loc[summary["model"] == observed_names[key]]
            values = values.sort_values("setting_index")
            durations = values[measure].to_numpy(dtype=float) / divisor
            valid_durations = np.isfinite(durations)
            centers = values["setting_index"].to_numpy(dtype=float) + offsets[i]
            ax.barh(
                centers[valid_durations], durations[valid_durations],
                height=bar_height * 0.92, color=colors[key], zorder=3,
            )
        for y in separators:
            ax.axhline(y, linewidth=1, color="0.72", zorder=2)
        ax.set_title(title)
        ax.set_title(title.replace(" ", "\n", 1), fontsize=11, fontweight="bold")
        ax.set_xlabel(f"Elapsed time ({unit})")
        ax.grid(axis="x", alpha=0.25, zorder=0)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(left=0)
    axes[0].set_yticks(np.arange(n_settings), labels=labels, fontsize=8)
    axes[0].set_ylim(n_settings - 0.5, -0.5)
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)

    fig.legend(
        handles=[Patch(facecolor=colors[k], label=observed_names[k]) for k in model_keys],
        loc="outside lower center", ncol=min(n_models, 5),
        frameon=False, title="Model",
    )

    if save_dir is not None:
        output_dir = Path(save_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        suffix = "_".join(f"{column}_{value}" for column, value in (filters or {}).items())
        suffix = re.sub(r"[^a-zA-Z0-9._-]+", "_", suffix).strip("_")[:70]
        stem = "runtime_by_setting" + (f"_{suffix}" if suffix else "")
        fig.savefig(output_dir / f"{stem}.{file_format}", dpi=250, bbox_inches="tight")
        summary.to_csv(output_dir / f"{stem}_summary.csv", index=False)

    if show:
        plt.show()
    return fig, summary

def plot_forest_results_by_input(
    path,
    data_type,
    group_by,
    *,
    model="FTRSF",
    comparators=None,
    metrics=None,
    scenario_cols=None,
    filters=None,
    confidence_level=0.95,
    expected_runs=None,
    as_percent=False,
    value_formatters=None,
    column_labels=None,
    save_dir="figures",
    file_format="png",
    show=True,
    dpi=600,
):
    """Draw one paired-difference forest figure per observed input group.

    Parameters
    ----------
    path : DataFrame, CSV path, or directory containing raw result CSVs
        No external CSV-reading or plotting helper functions are required.
    data_type : {'real', 'synth'}
        Select real-data or synthetic scenario columns. 'synthetic' is also
        accepted. Both original reporting headers and lowercase aliases work.
    group_by : str or sequence of str
        FIGURE grouping: 'ph_type' produces one figure per observed PH type;
        'partition' produces one per partition, containing all dataset/site
        scenarios. A list splits by observed combinations; [] makes one figure.
    model : str
        Reference model. Positive differences always favor this model.
    comparators : sequence of str or None
        Comparator order. None discovers models with finite selected metrics.
    metrics : str, sequence of str, or None
        None selects available survival metrics. Panel order is C-Index,
        C-Index IPCW, AUC, IBS, with IBS last.
    scenario_cols : str, sequence of str, or None
        ROW-defining columns, distinct from figure grouping. Defaults use the
        available dataset/num_sites/partition columns for real data, or
        ph_type/sigma_square/sample_size/censoring_rate for synthetic data.
        Figure-group columns always remain in the pairing keys. Known FTRSF
        sensitivity settings that vary within a model/scenario are included
        automatically by default; comparator settings are never broadcast.
    filters : dict or None
        Column -> scalar, allowed-value collection, or None for missing values.
        On a vector-valued column, a flat numeric list selects that exact
        vector; a list of vectors selects any of them.
    confidence_level : float
        Pointwise two-sided Student-t CI for mean paired run differences.
    expected_runs : positive int or None
        Optional check against actual n_pairs; no assumed run count by default.
    as_percent : bool
        False preserves raw metric units, matching plot_forest_results.
        True multiplies differences and intervals by 100. Use only with raw
        scores, not scores already multiplied by 100.
    value_formatters : dict or None
        Optional column -> callable(value) formatting overrides for label cells.
        Formatting never changes the values used for grouping or pairing.
    column_labels : dict or None
        Optional column -> heading overrides for the left label columns.
    save_dir : str, Path, or None
        Save each figure and one combined summary CSV. None disables saving.
        Relative paths resolve from the current working directory.
    file_format : {'png', 'pdf', 'svg'} or sequence of these
        One or more output formats per figure.
    show : bool
        Display figures. False closes them after export; the returned Figure
        objects remain usable for inspecting or saving again.

    Returns
    -------
    figures : dict
        Keys are observed group values, tuples for multiple group columns,
        or 'all' when group_by=[].
    summary : DataFrame
        Includes the exact scenario values, model, comparator, metric,
        scenario_index, n_pairs, mean_diff, sd_diff, ci_lower and ci_upper.
        n_reference_runs/n_comparator_runs count unique run identifiers;
        n_matched_runs counts shared identifiers before finite-metric filtering.

    Notes
    -----
    Matching run identifiers must refer to corresponding data/repetitions.
    Exact repeated survival results are counted once. Conflicting duplicate
    scenario/model/run rows raise an error. n=1 gives an open point without a
    CI; n=0 gives no point. No CI clipping or multiple-testing adjustment is
    performed. With fixed data partitions, these CIs describe stochastic-run
    uncertainty conditional on those partitions.
    """
    import ast
    import hashlib
    import json
    import math
    import re
    import warnings
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.lines import Line2D
    from matplotlib.textpath import TextPath
    from scipy.stats import t

    def token(value):
        return re.sub(r"[^a-z0-9]", "", str(value).casefold())

    def as_list(value):
        return [value] if isinstance(value, str) else list(value)

    data_type = str(data_type).strip().lower()
    data_type = "synth" if data_type == "synthetic" else data_type
    if data_type not in {"real", "synth"}:
        raise ValueError("data_type must be 'real' or 'synth'.")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a nonempty reference model name.")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be strictly between 0 and 1.")
    if expected_runs is not None and (
        not isinstance(expected_runs, (int, np.integer)) or expected_runs < 1
    ):
        raise ValueError("expected_runs must be a positive integer or None.")
    formats = list(dict.fromkeys(str(x).lower().lstrip(".") for x in as_list(file_format)))
    if not formats or not set(formats) <= {"png", "pdf", "svg"}:
        raise ValueError("file_format must contain 'png', 'pdf', or 'svg'.")

    aliases = {
        "dataset": ("Dataset",),
        "partition": ("Partition", "partition_type", "partitioning_strategy"),
        "num_sites": ("Number of Sites", "n_sites"),
        "model": ("Survival Model",),
        "run_number": ("Run Number",),
        "ph_type": ("PH Type",),
        "sample_size": ("Sample Size",),
        "censoring_rate": ("Censoring Rate",),
        "sigma_square": ("Sigma Square", "sigma_squared"),
        "pseudo_feature_sensitivity_analysis": (),
        "transfer_risk_scenario": (),
        "C-Index": ("Survival C-Index", "c_index"),
        "C-Index IPCW": ("Survival C-Index IPCW", "c_index_ipcw", "IPCW C-Index"),
        "AUC": ("Survival AUC",),
        "IBS": ("Survival IBS",),
    }
    alias_lookup = {token(x): name for name, names in aliases.items() for x in (name, *names)}

    def canonical_column(name):
        return alias_lookup.get(token(name), str(name).strip())

    def normalize_headers(frame):
        frame = frame.copy()
        names = [canonical_column(c) for c in frame.columns]
        if len(set(names)) != len(names):
            raise ValueError("A source has multiple columns for the same canonical name; remove ambiguous aliases.")
        frame.columns = names
        return frame

    # Normalize each CSV before concatenating different naming conventions.
    if isinstance(path, pd.DataFrame):
        df = normalize_headers(path)
    else:
        source = Path(path).expanduser()
        files = (
            [p for p in sorted(source.glob("*.csv")) if not p.stem.endswith("_summary")]
            if source.is_dir() else [source]
        )
        if not files:
            raise ValueError(f"No raw CSV files found in {source}.")
        df = pd.concat([normalize_headers(pd.read_csv(p)) for p in files], ignore_index=True)
    if df.empty:
        raise ValueError("The input contains no result rows.")
    missing = {"model", "run_number"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing raw-results columns: {sorted(missing)}")

    metric_order = ["C-Index", "C-Index IPCW", "AUC", "IBS"]
    requested = (
        [m for m in metric_order if m in df]
        if metrics is None else [canonical_column(m) for m in as_list(metrics)]
    )
    if not requested or any(m not in metric_order or m not in df for m in requested):
        raise ValueError(f"Select available survival metrics from {metric_order}; requested {requested}.")
    metric_names = [m for m in metric_order if m in requested]
    present_metrics = [m for m in metric_order if m in df]

    defaults = (
        [
            #"dataset", 
            "num_sites", 
            "partition"] if data_type == "real"
        else ["ph_type", "sigma_square", "sample_size", "censoring_rate"]
        )
    
    if data_type == "real":
        df["partition"] = df["partition"].replace({
            "label_skewed_split": "Label Skewed",
            "uniform_split": "Uniform",
        })
    
    split_cols = list(dict.fromkeys(canonical_column(c) for c in as_list(group_by)))
    row_candidates = (
        [c for c in defaults if c in df] if scenario_cols is None
        else list(dict.fromkeys(canonical_column(c) for c in as_list(scenario_cols)))
    )
    for col in [*split_cols, *row_candidates]:
        if col not in df:
            raise ValueError(f"Unknown grouping/scenario column {col!r}.")
        if col in {"model", "run_number", *metric_order}:
            raise ValueError("Group on experiment settings, not model, run_number, or metric values.")

    def normalize_value(value):
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, str):
            value = value.strip()
            if value.startswith(("[", "(")):
                try:
                    value = ast.literal_eval(value)
                except (ValueError, SyntaxError) as exc:
                    raise ValueError(f"Invalid serialized scenario vector: {value!r}") from exc
            elif re.fullmatch(r"[+-]?\d+", value):
                value = int(value)
            elif re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", value):
                value = float(value)
        if isinstance(value, (list, tuple, np.ndarray)):
            try:
                array = np.asarray(value, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Scenario vectors must be numeric: {value!r}") from exc
            if array.ndim != 1 or not array.size or not np.isfinite(array).all():
                raise ValueError(f"Scenario vectors must be nonempty, finite and one-dimensional: {value!r}")
            return tuple(float(x) for x in array)
        if value is None or pd.isna(value):
            return None
        if isinstance(value, float):
            if not np.isfinite(value):
                raise ValueError("Scenario values and run identifiers must be finite.")
            return int(value) if value.is_integer() else value
        return value

    known_models = {"rsftar": "RSF-Tar", "rsftarget": "RSF-Tar", "rsfagg": "RSF-Agg",
                    "rsfaggregated": "RSF-Agg", "fedsurf": "FedSurF", "ftrsf": "FTRSF"}

    def model_label(value):
        if value is None or pd.isna(value):
            return None
        return known_models.get(token(value), str(value).strip())

    df["model"] = df["model"].map(model_label)
    filter_map = {canonical_column(c): v for c, v in (filters or {}).items()}
    variants = [c for c in ("pseudo_feature_sensitivity_analysis", "transfer_risk_scenario") if c in df]
    normalize_cols = set(defaults + split_cols + row_candidates + variants + ["run_number"])
    normalize_cols.update(c for c in filter_map if c != "model" and c not in metric_order)
    for col in normalize_cols.intersection(df.columns):
        df[col] = df[col].map(normalize_value)
    for col in present_metrics:
        df[col] = pd.to_numeric(df[col], errors="raise").replace([np.inf, -np.inf], np.nan)

    for col, wanted in filter_map.items():
        if col not in df:
            raise ValueError(f"Unknown filter column {col!r}.")
        if wanted is None:
            mask = df[col].isna()
        else:
            collection = isinstance(wanted, (list, tuple, set, frozenset, np.ndarray))
            is_vector = df[col].map(lambda v: isinstance(v, tuple)).any()
            flat_vector = (
                is_vector and isinstance(wanted, (list, tuple, np.ndarray))
                and len(wanted) > 0
                and not any(isinstance(v, (list, tuple, np.ndarray)) for v in wanted)
            )
            candidates = [wanted] if flat_vector or not collection else list(wanted)
            transform = model_label if col == "model" else normalize_value
            candidates = [transform(v) for v in candidates]
            mask = df[col].map(lambda v: normalize_value(v) in candidates)
        df = df.loc[mask].copy()
    if df.empty:
        raise ValueError("No rows remain after filtering.")

    value_formatters = {canonical_column(c): f for c, f in (value_formatters or {}).items()}
    if any(not callable(f) for f in value_formatters.values()):
        raise ValueError("Every value_formatter must be callable.")
    column_labels = {canonical_column(c): str(v) for c, v in (column_labels or {}).items()}

    reference = model_label(model)
    df = df.loc[df["model"].notna() & df["model"].ne("")].copy()
    # Case-insensitive matching also works for user-defined model names.
    displayed = {reference.casefold(): reference}
    for name in df["model"]:
        displayed.setdefault(name.casefold(), name)
    df["model"] = df["model"].map(lambda v: displayed[v.casefold()])
    if reference not in df["model"].values:
        raise ValueError(f"Reference model {reference!r} is absent after filtering.")
    if comparators is None:
        eligible = df.loc[df[metric_names].notna().any(axis=1), "model"]
        comparison_names = [name for name in eligible.drop_duplicates() if name != reference]
    else:
        comparison_names = []
        for value in as_list(comparators):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Each comparator must be a nonempty model name.")
            name = model_label(value)
            comparison_names.append(displayed.get(name.casefold(), name))
    if not comparison_names or len(set(comparison_names)) != len(comparison_names) or reference in comparison_names:
        raise ValueError("Provide unique comparators different from the reference model.")
    df = df.loc[df["model"].isin([reference, *comparison_names])].copy()
    if df["run_number"].isna().any() or df["run_number"].map(lambda x: x == "" or isinstance(x, tuple)).any():
        raise ValueError("run_number must contain nonmissing scalar identifiers.")

    if scenario_cols is None:
        basis = list(dict.fromkeys([*split_cols, *row_candidates, "model"]))
        for col in variants:
            counts = df.groupby(basis, dropna=False, observed=True)[col].nunique(dropna=False)
            if counts.gt(1).any() and col not in row_candidates:
                row_candidates.append(col)
    scenario_keys = list(dict.fromkeys([*split_cols, *row_candidates]))
    row_cols = [c for c in scenario_keys if c not in split_cols]

    # Omitting a varying known setting would silently combine distinct scenarios.
    omitted = [c for c in defaults if c in df and c not in scenario_keys]
    for col in omitted:
        counts = df.groupby(split_cols, dropna=False, observed=True)[col].nunique(dropna=False) if split_cols else pd.Series([df[col].nunique(dropna=False)])
        if counts.gt(1).any():
            raise ValueError(f"{col!r} varies within a figure. Include it in scenario_cols or filter it first.")
    for col in variants:
        if col not in scenario_keys:
            counts = df.groupby([*scenario_keys, "model"], dropna=False, observed=True)[col].nunique(dropna=False)
            if counts.gt(1).any():
                raise ValueError(f"{col!r} varies within a model/scenario. Include it in scenario_cols or filter it first.")

    if "num_sites" in scenario_keys:
        sites = pd.to_numeric(df["num_sites"], errors="raise")
        if sites.isna().any() or not (np.isfinite(sites) & (sites > 0) & (sites % 1 == 0)).all():
            raise ValueError("num_sites must contain positive integers.")
        df["num_sites"] = sites.astype(int)
    if as_percent:
        discrimination = [m for m in metric_names if m != "IBS"]
        if ((df[discrimination] < 0) | (df[discrimination] > 1)).any().any():
            raise ValueError("as_percent=True expects unscaled discrimination metrics in [0, 1].")

    duplicate_keys = [*scenario_keys, "model", "run_number"]
    counts = df.groupby(duplicate_keys, dropna=False, observed=True)[present_metrics].nunique(dropna=False)
    conflicting = counts.gt(1).any(axis=1)
    if conflicting.any():
        example = counts.index[conflicting][0]
        raise ValueError(
            f"Conflicting duplicate scenario/model/run results: {example}. "
            "Check duplicate files or add the missing experiment setting to scenario_cols."
        )
    df = df.drop_duplicates(duplicate_keys)

    def sort_value(value, col=None):
        value = normalize_value(value)
        if value is None:
            return (3, "")
        if isinstance(value, (int, float)):
            return (0, value)
        if isinstance(value, tuple):
            balance = int(not np.allclose(value, value[0])) if col in {"sample_size", "censoring_rate"} else 0
            return (1, balance, value)
        return (2, str(value).casefold())

    def split_frames(frame, cols):
        if not cols:
            return [((), frame)]
        grouper = cols[0] if len(cols) == 1 else cols
        parts = []
        for key, part in frame.groupby(grouper, sort=False, dropna=False, observed=True):
            key = (key,) if len(cols) == 1 else key
            parts.append((tuple(normalize_value(v) for v in key), part))
        return sorted(parts, key=lambda p: tuple(sort_value(v, c) for c, v in zip(cols, p[0])))

    groups = split_frames(df, split_cols)
    scale = 100.0 if as_percent else 1.0
    records, group_scenarios = [], {}
    for group_index, (group_values, frame) in enumerate(groups):
        scenarios = frame[scenario_keys].drop_duplicates().to_dict("records") if scenario_keys else [{}]
        scenarios.sort(key=lambda s: tuple(sort_value(s[c], c) for c in row_cols))
        group_scenarios[group_index] = scenarios
        scenario_frames = {key: part for key, part in split_frames(frame, scenario_keys)}
        for scenario_index, info in enumerate(scenarios):
            key = tuple(normalize_value(info[c]) for c in scenario_keys)
            scenario_frame = scenario_frames[key]
            ref = scenario_frame.loc[scenario_frame["model"].eq(reference), ["run_number", *metric_names]]
            for comparator in comparison_names:
                other = scenario_frame.loc[scenario_frame["model"].eq(comparator), ["run_number", *metric_names]]
                pairs = ref.merge(other, on="run_number", suffixes=("_ref", "_other"), validate="one_to_one")
                for metric in metric_names:
                    a = pairs[f"{metric}_ref"].to_numpy(dtype=float, na_value=np.nan)
                    b = pairs[f"{metric}_other"].to_numpy(dtype=float, na_value=np.nan)
                    valid = np.isfinite(a) & np.isfinite(b)
                    sign = -1 if metric == "IBS" else 1
                    differences = sign * (a[valid] - b[valid]) * scale
                    n = len(differences)
                    mean = differences.mean() if n else np.nan
                    sd = differences.std(ddof=1) if n > 1 else np.nan
                    half = t.ppf((1 + confidence_level) / 2, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
                    records.append({
                        **info, "data_type": data_type, "figure_index": group_index,
                        "scenario_index": scenario_index, "model": reference, "comparator": comparator,
                        "metric": metric, "n_reference_runs": len(ref), "n_comparator_runs": len(other),
                        "n_matched_runs": len(pairs), "n_pairs": n, "mean_diff": mean, "sd_diff": sd,
                        "ci_lower": mean - half, "ci_upper": mean + half,
                        "confidence_level": confidence_level,
                        "units": "percentage points" if as_percent else "input score units",
                    })
    summary = pd.DataFrame(records)
    if expected_runs is not None:
        incomplete = int(summary["n_pairs"].ne(expected_runs).sum())
        if incomplete:
            warnings.warn(f"{incomplete}/{len(summary)} comparisons have n_pairs != {expected_runs}; using actual paired counts.", stacklevel=2)
    missing_pairs = int(summary["n_pairs"].eq(0).sum())
    if missing_pairs:
        warnings.warn(f"{missing_pairs}/{len(summary)} comparisons have no finite paired runs; see summary.n_pairs.", stacklevel=2)

    def raw_text(value):
        value = normalize_value(value)
        if value is None:
            return "NA"
        if isinstance(value, tuple):
            return "[" + ", ".join(raw_text(x) for x in value) + "]"
        return str(value)

    def cell_text(col, value):
        if col in value_formatters:
            return str(value_formatters[col](value))
        if isinstance(value, tuple) and len(value) > 1:
            equal = np.allclose(value, value[0])
            if col == "sample_size":
                return "Balanced" if equal else "Unbalanced"
            if col == "censoring_rate":
                return "Homogeneous" if equal else "Heterogeneous"
        return raw_text(value)

    headings = {"dataset": "Dataset", "num_sites": "Sites", "partition": "Partition",
                "ph_type": "PH type", "sigma_square": r"$\sigma^2$",
                "sample_size": "Sample size", "censoring_rate": "Censoring rate"}
    headings.update(column_labels)

    def heading(col):
        return headings.get(col, col.replace("_", " ").capitalize())

    def text_width(text, size):
        widths = []
        for line in str(text).splitlines() or [""]:
            try:
                width = TextPath((0, 0), line or " ", size=size).get_extents().width / 72
                widths.append(width if np.isfinite(width) else 0)
            except (ValueError, RuntimeError):
                widths.append(len(line) * size / 120)
        return max(widths, default=0)

    def safe(value):
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_text(value)).strip("._") or "NA"

    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:8]

    directory = Path(save_dir).expanduser().resolve() if save_dir is not None else None
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
    filter_suffix = "_filter_" + digest(filter_map) if filter_map else ""
    stems = []
    for group_values, _ in groups:
        suffix = "_".join(f"{safe(c)}_{safe(v)}" for c, v in zip(split_cols, group_values)) or "all"
        stem = f"forest_{data_type}_{safe(reference)}_{suffix}{filter_suffix}"
        stems.append(stem if len(stem) <= 180 else stem[:160] + "_" + digest(group_values))
    for i, stem in enumerate(stems.copy()):
        if stems.count(stem) > 1:
            for j, other in enumerate(stems.copy()):
                if other == stem:
                    stems[j] += "_" + digest(groups[j][0])

    n_comparators = len(comparison_names)
    cmap = plt.get_cmap("tab10" if n_comparators <= 10 else "turbo")
    colors = [cmap(i if n_comparators <= 10 else i / max(n_comparators - 1, 1)) for i in range(n_comparators)]
    offsets = np.linspace(-0.3, 0.3, n_comparators) if n_comparators > 1 else [0.0]
    titles = {"C-Index": "C-index difference", "C-Index IPCW": "IPCW C-index difference",
              "AUC": "AUC difference", "IBS": "IBS difference"}
    figures, saved_files = {}, []
    for group_index, ((group_values, _), stem) in enumerate(zip(groups, stems)):
        scenarios = group_scenarios[group_index]
        block = summary.loc[summary["figure_index"].eq(group_index)]
        n_rows = len(scenarios)
        display_cols = row_cols or ["_all"]
        labels = {}
        for col in display_cols:
            if col == "_all":
                labels[col] = ["All selected runs"]
                continue
            # Same descriptive category may hide distinct actual vectors. Keep
            # those scenarios separate and display their exact vectors too.
            base = [cell_text(col, normalize_value(s[col])) for s in scenarios]
            identities = {}
            for s, label in zip(scenarios, base):
                identities.setdefault(label, set()).add(normalize_value(s[col]))
            labels[col] = [
                label + "\n" + raw_text(s[col]) if len(identities[label]) > 1 else label
                for s, label in zip(scenarios, base)
            ]
        for scenario_index, info in enumerate(scenarios):
            label = " | ".join(labels[c][scenario_index].replace("\n", " ") for c in display_cols)
            summary.loc[summary["figure_index"].eq(group_index) & summary["scenario_index"].eq(scenario_index), "scenario_label"] = label

        left_headings = ["Scenario" if c == "_all" else heading(c) for c in display_cols]
        widths = [0.35 if c == "sigma_square" else 0.75 for c in display_cols]
        line_count = max(len(v.splitlines()) for values in labels.values() for v in values)
        row_height = max(0.7, 0.3 * n_comparators + 0.2)
        panel_width = max(3.0, max(text_width(titles[m], 15) for m in metric_names) + 0.6)
        figure_width = 16
        legend_entry_width = max(text_width(name, 13) for name in comparison_names) + 0.6
        legend_columns = max(1, min(n_comparators, int(figure_width / legend_entry_width)))
        legend_rows = math.ceil(n_comparators / legend_columns)
        figure_height = 12.5
        fig = plt.figure(figsize=(figure_width, figure_height), layout="constrained")
        grid = fig.add_gridspec(1, len(display_cols) + len(metric_names), width_ratios=[*widths, *([panel_width] * len(metric_names))])
        all_axes = []
        for i in range(len(display_cols) + len(metric_names)):
            all_axes.append(fig.add_subplot(grid[0, i], sharey=all_axes[0] if all_axes else None))
        left_axes, axes = all_axes[:len(display_cols)], all_axes[len(display_cols):]
        boundaries_by_col = []
        for i, (col, title, ax) in enumerate(zip(display_cols, left_headings, left_axes)):
            prefix = row_cols[:i + 1]
            boundaries = [0]
            for j in range(1, n_rows):
                if any(normalize_value(scenarios[j][c]) != normalize_value(scenarios[j - 1][c]) for c in prefix):
                    boundaries.append(j)
            boundaries.append(n_rows)
            boundaries_by_col.append(boundaries)
            ax.set_xlim(0, 1)
            ax.set_ylim(n_rows - 0.55, -0.55)
            ax.set_title(
                {"sample_size": "Sample\nsize", "censoring_rate": "Censoring\nrate"}.get(col, title),
                fontsize=11,
                fontweight="bold",
            )
            ax.set_xticks([])
            ax.tick_params(axis="y", left=False, labelleft=False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                ax.text(0.5, (start + end - 1) / 2, labels[col][start], ha="center", va="center", fontsize=12, rotation=90)
                if end < n_rows:
                    ax.axhline(end - 0.5, color="0.8", linewidth=0.6)

        for ax, metric in zip(axes, metric_names):
            subset = block.loc[block["metric"].eq(metric)]
            for index, comparator in enumerate(comparison_names):
                values = subset.loc[subset["comparator"].eq(comparator) & subset["n_pairs"].gt(0)]
                y = values["scenario_index"].to_numpy(dtype=float) + offsets[index]
                mean = values["mean_diff"].to_numpy(dtype=float)
                has_ci = values["n_pairs"].to_numpy() > 1
                if has_ci.any():
                    lower = values.loc[has_ci, "ci_lower"].to_numpy(dtype=float)
                    upper = values.loc[has_ci, "ci_upper"].to_numpy(dtype=float)
                    ax.errorbar(mean[has_ci], y[has_ci], xerr=[mean[has_ci] - lower, upper - mean[has_ci]],
                                fmt="o", color=colors[index], markersize=7, elinewidth=2, capsize=4, capthick=1.5, alpha=1.0,zorder=3)
                if (~has_ci).any():
                    ax.plot(mean[~has_ci], y[~has_ci], "o", color=colors[index], markerfacecolor="white", markersize=4, zorder=3)
            for scenario_index, values in subset.groupby("scenario_index", sort=False):
                if not values["n_pairs"].gt(0).any():
                    ax.text(0.5, scenario_index, "No paired runs", transform=ax.get_yaxis_transform(), ha="center", fontsize=13, color="0.5")
            bounds = subset[["mean_diff", "ci_lower", "ci_upper"]].to_numpy(dtype=float)
            finite = np.abs(bounds[np.isfinite(bounds)])
            extent = finite.max() if finite.size else 0
            if extent > 0:
                ax.set_xlim(-1.12 * extent, 1.12 * extent)
            else:
                ax.margins(x=0.12)
            ax.axvline(0, color="#657483", linewidth=1.2, linestyle="--", zorder=2)
            for end in boundaries_by_col[0][1:-1]:
                ax.axhline(end - 0.5, color="#A9B8CD", linewidth=1, zorder=1)
            ax.set_ylim(n_rows - 0.55, -0.55)
            ax.set_yticks(np.arange(n_rows))
            ax.tick_params(axis="y", left=False, labelleft=False)
            ax.set_title(titles[metric], fontsize=12)
            ax.set_xlabel(f"\u2190 Comparator better | {reference} better \u2192", fontsize=10)
            ax.grid(axis="y", color="#E9EDF2", linewidth=0.6)
            ax.grid(axis="x", color="#EEF1F5", linewidth=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(axis="x", labelsize=12)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)

        group_title = " | ".join(f"{heading(c)}: {raw_text(v)}" for c, v in zip(split_cols, group_values)) or "All selected groups"
        units = "percentage points" if as_percent else "input score units"
        handles = [Line2D([0], [0], marker="o", markersize=4, color=color, linewidth=1.2, label=name)
                   for name, color in zip(comparison_names, colors)]
        legend_title = "Comparator" + ("; open markers: one pair, CI unavailable" if block["n_pairs"].eq(1).any() else "")
        fig.legend(handles=handles, loc="outside lower center", ncol=legend_columns,
                   frameon=False, title=legend_title, fontsize=13, title_fontsize=13)
        figure_key = (group_values[0] if len(split_cols) == 1 else group_values) if split_cols else "all"
        figures[figure_key] = fig
        if directory is not None:
            for extension in formats:
                destination = directory / f"{stem}.{extension}"
                fig.savefig(destination, dpi=dpi, bbox_inches="tight", facecolor="white")
                saved_files.append(str(destination))
        if show:
            plt.show()
        else:
            plt.close(fig)
    if directory is not None:
        group_name = "_".join(safe(c) for c in split_cols) or "all"
        destination = directory / f"forest_{data_type}_{safe(reference)}_by_{group_name}{filter_suffix}_summary.csv"
        summary.to_csv(destination, index=False)
        saved_files.append(str(destination))
    summary.attrs["saved_files"] = saved_files
    summary.attrs["figure_group_columns"] = split_cols
    summary.attrs["scenario_columns"] = row_cols
    return figures, summary

"""Unified replacements for the two synthetic-only reporting functions.

Both functions accept real and synthetic results. ``group_by`` splits output
tables, exactly as it splits figures: None/[] produces one table named "all".
Run-level observations are always aggregated within every scenario dimension.

Dependencies: numpy and pandas. LaTeX packages: booktabs, multirow, graphicx;
longtable is also needed for the default synthetic output.
"""



def paper_reporting_tables(
    path: str | Path | pd.DataFrame,
    data_type: str = "synth",
    group_by: str | list[str] | tuple[str, ...] | None = None,
    decimals: int = 2,
    as_percent: bool = True,
    *,
    scenario_cols: list[str] | None = None,
    models: list[str] | None = None,
    reader=None,
) -> dict[str, pd.DataFrame]:
    """Summarize run-level results as mean +/- sample SD.

    Parameters
    ----------
    path:
        A DataFrame or input path. For paths, use ``reader`` if supplied, then
        an existing ``read_experiment_results`` in this module, else read_csv.
        Pass ``reader=read_experiment_results`` when importing this module and
        using your existing reader, including its directory-loading behavior.
    data_type:
        "real", "synth", or "synthetic" (alias of "synth").
    group_by:
        Columns defining separate output tables. None/[] returns {"all": ...}.
        Examples: "ph_type", "dataset", "partition", "num_sites", or
        ["dataset", "partition"]. Raw CSV column aliases are accepted too.
    scenario_cols:
        Optional row-hierarchy order and additional experimental dimensions.
        Standard scenario columns are appended if omitted, never pooled away.
    models:
        Optional model filter; None keeps every observed model. Display order
        remains RSF-Tar, RSF-Agg, FTRSF, FedSurF, FedPRF, then other models.

    The metric names remain C-Index, C-Index IPCW, AUC and IBS, with the existing
    " (%)" suffix when as_percent=True. Scale both the means and SDs by 100.
    A single valid observation gives a mean without an invented zero SD.
    """
    kind = str(data_type).lower().strip()
    kind = "synth" if kind == "synthetic" else kind
    if kind not in {"real", "synth"}:
        raise ValueError("data_type must be 'real' or 'synth'.")
    if not isinstance(decimals, int) or decimals < 0:
        raise ValueError("decimals must be a nonnegative integer.")

    if isinstance(path, pd.DataFrame):
        df = path.copy()
    else:
        load = reader or globals().get("read_experiment_results") or pd.read_csv
        df = load(path).copy()

    aliases = {
        "Dataset": "dataset", "Partition": "partition",
        "Number of Sites": "num_sites", "Survival Model": "model",
        "Run Number": "run_number", "Survival C-Index": "C-Index",
        "Survival C-Index IPCW": "C-Index IPCW",
        "Survival AUC": "AUC", "Survival IBS": "IBS",
        "Sample Size": "sample_size", "Censoring Rate": "censoring_rate",
        "Sigma Square": "sigma_square", "PH Type": "ph_type",
    }

    def column_name(value):
        value = str(value).strip()
        return aliases.get(value, value)

    def columns(value):
        if value is None:
            return []
        return [column_name(c) for c in ([value] if isinstance(value, str) else value)]

    df.columns = [column_name(c) for c in df.columns]
    if df.columns.duplicated().any():
        raise ValueError("Input contains duplicate columns after alias normalization.")

    df = df.rename(columns={
        "c_index": "C-Index",
        "c_index_ipcw": "C-Index IPCW",
        "ibs": "IBS",
        "auc": "AUC",
    })
    metrics = ["C-Index", "C-Index IPCW", "AUC", "IBS"]
    standard = (
        ["ph_type", "sigma_square", "sample_size", "censoring_rate"]
        if kind == "synth" else ["dataset", "partition", "num_sites"]
    )
    split_cols = list(dict.fromkeys(columns(group_by)))
    requested = columns(scenario_cols)
    if set(split_cols + requested) & set(metrics + ["model", "run_number"]):
        raise ValueError("Use scenario columns for group_by/scenario_cols, not models, metrics or run IDs.")
    scenario_order = list(dict.fromkeys(requested + standard))
    aggregate_cols = list(dict.fromkeys(split_cols + scenario_order + ["model"]))
    missing = [c for c in aggregate_cols + metrics if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    def token(value):
        return re.sub(r"[^a-z0-9]", "", str(value).lower())

    def normalize_vector(value):
        if isinstance(value, str):
            try:
                value = ast.literal_eval(value)
            except (SyntaxError, ValueError):
                return value.strip()
        if isinstance(value, (list, tuple, np.ndarray)):
            numbers = np.asarray(value, dtype=float)
            if numbers.ndim != 1:
                raise ValueError("Scenario vectors must be one-dimensional.")
            # Round-trip numeric formatting: do not merge distinct float values.
            return "[" + ", ".join(
                str(int(x)) if np.isfinite(x) and x.is_integer() else repr(float(x))
                for x in numbers
            ) + "]"
        return value if pd.isna(value) else str(value).strip()

    def variation_rank(value):
        if str(value) in {"Balanced", "Homogeneous"}:
            return 0
        if str(value) in {"Unbalanced", "Heterogeneous"}:
            return 1
        try:
            values = np.asarray(ast.literal_eval(str(value)), dtype=float)
            return int(values.size > 1 and not np.allclose(values, values.flat[0]))
        except (ValueError, SyntaxError, TypeError):
            return 99

    ph_names = {
        "linear": "Linear PH", "linearph": "Linear PH",
        "nonlinear": "Nonlinear PH", "nonlinearph": "Nonlinear PH",
        "nonph": "Non-PH",
    }
    partition_names = {
        "labelskew": "Label Skewed", "labelskewed": "Label Skewed",
        "uniform": "Uniform",
        "labelskewedsplit": "Label Skewed",
        "uniformsplit": "Uniform",
    }
    model_names = {"RSF-Target": "RSF-Tar", "FedSurf": "FedSurF"}
    df["model"] = df["model"].astype("string").str.strip().replace(model_names)
    if df["model"].isna().any():
        raise ValueError("Every result row must identify its model.")

    if kind == "synth":
        df["ph_type"] = df["ph_type"].map(
            lambda v: ph_names.get(token(v), v if pd.isna(v) else str(v).strip())
        )
        for c in ["sample_size", "censoring_rate"]:
            df[c] = df[c].map(normalize_vector)
        df["sigma_square"] = pd.to_numeric(df["sigma_square"], errors="raise")
    else:
        df["dataset"] = df["dataset"].map(
            lambda v: {"support": "SUPPORT", "flchain": "FLCHAIN"}.get(
                str(v).strip().lower(), v if pd.isna(v) else str(v).strip()
            )
        )
        df["partition"] = df["partition"].map(
            lambda v: partition_names.get(token(v), v if pd.isna(v) else str(v).strip())
        )
        sites = pd.to_numeric(df["num_sites"], errors="raise")
        if sites.isna().any() or (sites <= 0).any() or (sites % 1 != 0).any():
            raise ValueError("num_sites must contain positive integers.")
        df["num_sites"] = sites.astype(int)

    # Build mappings before splitting, so Low/High stays consistent across tables.
    display_maps = {}
    if kind == "synth":
        levels = sorted(df["sigma_square"].dropna().unique())
        if len(levels) == 2:
            display_maps["sigma_square"] = dict(zip(levels, ["Low", "High"]))
        for c, names in [("sample_size", ("Balanced", "Unbalanced")),
                         ("censoring_rate", ("Homogeneous", "Heterogeneous"))]:
            mapping = {
                v: names[variation_rank(v)] if variation_rank(v) < 2 else str(v)
                for v in df[c].dropna().unique()
            }
            counts = pd.Series(list(mapping.values()), dtype="object").value_counts()
            # Retain the original short labels unless distinct raw scenarios share one.
            display_maps[c] = {
                raw: f"{label} ({raw})" if counts[label] > 1 else label
                for raw, label in mapping.items()
            }

    def display(column, value):
        if pd.isna(value):
            return "--"
        return display_maps.get(column, {}).get(value, value)

    if models is not None:
        selected = [model_names.get(str(m).strip(), str(m).strip()) for m in models]
        df = df.loc[df["model"].isin(selected)].copy()
    for c in metrics:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=metrics, how="all")
    if df.empty:
        raise ValueError("No valid survival performance results found.")

    # Always aggregate on all scenario dimensions, even those not used to split outputs.
    grouped = df.groupby(
        aggregate_cols, dropna=False, observed=True, sort=False, as_index=False
    ).agg(**{
        f"{metric}_{stat}": (metric, stat)
        for metric in metrics for stat in ["mean", "std"]
    })

    ranks = {
        "model": {v: i for i, v in enumerate(["RSF-Tar", "RSF-Agg", "FTRSF", "FedSurF", "FedPRF"])},
        "ph_type": {"Linear PH": 0, "Nonlinear PH": 1, "Non-PH": 2},
        "partition": {"Label Skewed": 0, "Uniform": 1},
    }

    def sort_value(c, value):
        if pd.isna(value):
            return (2, 0, "")
        if c in ranks:
            return (0, ranks[c].get(value, 99), str(value))
        if c in {"sigma_square", "num_sites"}:
            return (0, float(value), "")
        if c in {"sample_size", "censoring_rate"}:
            return (0, variation_rank(value), str(value))
        return (0, 0, str(value))

    row_cols = [c for c in scenario_order if c not in split_cols] + ["model"]
    sort_cols = split_cols + row_cols
    grouped = grouped.iloc[sorted(
        range(len(grouped)),
        key=lambda i: tuple(sort_value(c, grouped.iloc[i][c]) for c in sort_cols),
    )].reset_index(drop=True)

    parts = (
        grouped.groupby(split_cols[0] if len(split_cols) == 1 else split_cols,
                        sort=False, dropna=False, observed=True)
        if split_cols else [(None, grouped)]
    )
    scale = 100.0 if as_percent else 1.0
    suffix = " (%)" if as_percent else ""
    prefix = "synthetic" if kind == "synth" else "real"
    used_stems = set()
    tables = {}

    for raw_key, part in parts:
        values = () if not split_cols else ((raw_key,) if len(split_cols) == 1 else raw_key)
        group_values = dict(zip(split_cols, values))
        shown = {c: display(c, v) for c, v in group_values.items()}
        key = (
            "all" if not shown else str(next(iter(shown.values()))) if len(shown) == 1
            else " | ".join(f"{c}={v}" for c, v in shown.items())
        )
        if key in tables:
            raise ValueError(f"Ambiguous output table key: {key!r}.")

        table = part[row_cols].copy()
        for c in row_cols:
            table[c] = table[c].map(lambda v, c=c: display(c, v))
        for metric in metrics:
            means = part[f"{metric}_mean"].to_numpy(dtype=float) * scale
            stds = part[f"{metric}_std"].to_numpy(dtype=float) * scale
            table[f"{metric}{suffix}"] = [
                "--" if not np.isfinite(mean) else
                f"{mean:.{decimals}f} ± {sd:.{decimals}f}" if np.isfinite(sd)
                else f"{mean:.{decimals}f}"
                for mean, sd in zip(means, stds)
            ]

        # Preserve previous synthetic_<ph_type>.tex names; encode other split fields.
        if split_cols in (["ph_type"], ["dataset"]):
            name = str(next(iter(shown.values())))
        else:
            name = "_".join(f"{c}_{v}" for c, v in shown.items()) or "all"
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "group"
        base = f"{prefix}_{slug}"
        stem, counter = base, 1
        while stem in used_stems:
            counter += 1
            stem = f"{base}_{counter}"
        used_stems.add(stem)

        table = table.set_index(row_cols)
        table.attrs.update({
            "data_type": kind, "group_by": split_cols, "group_values": shown,
            "hierarchy": row_cols, "stem": stem,
            "scenario_values": {
                c: [display(c, v) for v in part[c].drop_duplicates()]
                for c in scenario_order + ["model"]
            },
        })
        tables[key] = table

    return tables


def paper_reporting_tables_to_tex(
    tables: dict[str, pd.DataFrame],
    output_dir: str | Path | None = None,
    n_runs: int | None = None,
    placement: str = "ht!",
    arraystretch: float = 1.1,
    tabcolsep: int | None = None,
    longtable: bool | None = None,
    *,
    data_type: str | None = None,
    captions: dict[str, str] | None = None,
    labels: dict[str, str] | None = None,
    longtable_block_rows: int = 24,
) -> dict[str, str]:
    """Export the summarized tables, preserving separate real/synthetic styles.

    By default, infer data_type from the returned DataFrame metadata. Synthetic
    tables retain longtable, 3pt padding and C-Index/IPCW/AUC/IBS metric order.
    Real tables use table/tabular, 4pt padding, rotated bold partition labels,
    and C-Index/IPCW/IBS/AUC order. Short partition blocks shrink their label
    only when necessary. All entries use mean (SD).

    group_by belongs to paper_reporting_tables; the exporter uses those tables
    directly. Optional captions/labels are keyed like tables and are trusted
    LaTeX, allowing an exact custom caption or label such as 'tab:support'.
    n_runs changes caption text only; it does not infer or validate run counts.

    Longtables repeat outer labels in bounded blocks and prevent breaks inside
    each block, so a multirow cannot straddle pages. Decrease block_rows when
    the document has unusually little vertical space or large fonts. For wide
    combined tables, use a landscape page in the enclosing LaTeX document.
    """
    if n_runs is not None and (not isinstance(n_runs, int) or n_runs < 1):
        raise ValueError("n_runs must be a positive integer or None.")
    if not isinstance(longtable_block_rows, int) or longtable_block_rows < 1:
        raise ValueError("longtable_block_rows must be a positive integer.")

    escape_chars = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }

    def escape(value):
        return "".join(escape_chars.get(ch, ch) for ch in str(value))

    def metric_cell(value):
        if pd.isna(value) or str(value).strip().lower() in {"", "--", "—", "nan"}:
            return "--"
        value = str(value).strip()
        if "±" in value:
            mean, sd = value.split("±", 1)
            return f"{escape(mean.strip())} ({escape(sd.strip())})"
        return escape(value)

    def words(items):
        items = list(items)
        if len(items) < 2:
            return "".join(items)
        return " and ".join(items) if len(items) == 2 else ", ".join(items[:-1]) + ", and " + items[-1]

    headings = {
        "dataset": "Dataset", "partition": "Partition", "num_sites": "Sites",
        "ph_type": "PH Type", "sigma_square": r"$\sigma^2$",
        "sample_size": "Sample Size", "censoring_rate": "Censoring Rate",
    }
    dest = Path(output_dir) if output_dir is not None else None
    outputs, pending = {}, []
    used_stems, used_labels = set(), set()

    for key, source in tables.items():
        if source is None or source.empty:
            continue
        meta = source.attrs
        kind = str(data_type or meta.get("data_type", "synth")).lower().strip()
        kind = "synth" if kind == "synthetic" else kind
        if kind not in {"real", "synth"}:
            raise ValueError("data_type must be 'real' or 'synth'.")
        if meta.get("data_type", kind) != kind:
            raise ValueError(f"data_type conflicts with the metadata for {key!r}.")
        is_long = (kind == "synth") if longtable is None else longtable
        padding = (3 if kind == "synth" else 4) if tabcolsep is None else tabcolsep
        frame = source.reset_index().copy()
        defaults = (
            ["ph_type", "sigma_square", "sample_size", "censoring_rate", "model"]
            if kind == "synth" else ["dataset", "partition", "num_sites", "model"]
        )
        hierarchy = meta.get("hierarchy", [c for c in defaults if c in frame.columns])
        if "model" not in hierarchy or any(c not in frame.columns for c in hierarchy):
            raise ValueError(f"Missing scenario/model columns for {key!r}.")

        metric_order = ["C-Index", "C-Index IPCW", "AUC", "IBS"]
        metrics = []
        for metric in metric_order:
            column = next((c for c in [f"{metric} (%)", metric] if c in frame.columns), None)
            if column is None:
                raise ValueError(f"Missing {metric} metric for {key!r}.")
            metrics.append((column, "IPCW C-Index" if metric == "C-Index IPCW" else metric))

        def values(column):
            if column in frame.columns:
                return frame[column].drop_duplicates().tolist()
            if column in meta.get("scenario_values", {}):
                return meta["scenario_values"][column]
            return []

        if kind == "real":
            datasets, partitions, sites = values("dataset"), values("partition"), values("num_sites")
            caption = f"Performance of {words(escape(v) for v in values('model'))} on the target-site test "
            caption += "set" if len(datasets) <= 1 else "sets"
            if datasets:
                caption += f" obtained from the {words(escape(v) for v in datasets)} dataset"
                caption += "s" if len(datasets) > 1 else ""
            if partitions:
                names = ["label-skewed" if p == "Label Skewed" else str(p).lower() for p in partitions]
                caption += f" under {words(escape(v) for v in names)} partitioning"
                caption += " schemes" if len(partitions) > 1 else ""
            if sites:
                site_text = ", ".join(escape(v) for v in sorted(sites))
                caption += (
                    rf" with $K \in \{{{site_text}\}}$ sites"
                    if len(sites) > 1 else rf" with $K = {site_text}$ sites"
                )
            extras = {c: v for c, v in meta.get("group_values", {}).items()
                      if c not in {"dataset", "partition", "num_sites"}}
            if extras:
                caption += "; " + ", ".join(f"{escape(c)} = {escape(v)}" for c, v in extras.items())
            caption += ". Entries are mean (SD)"
            caption += f" over ${n_runs}$ independent runs." if n_runs is not None else " across experimental repetitions."
        else:
            split_values = meta.get("group_values", {})
            if list(split_values) == ["ph_type"]:
                context = f"under {escape(split_values['ph_type'])}"
            elif split_values:
                context = "for " + ", ".join(
                    f"{headings.get(c, escape(c))} = {escape(v)}" for c, v in split_values.items()
                )
            elif key != "all" and not meta:
                context = f"under {escape(key)}"
            else:
                context = "across the synthetic scenarios"
            caption = f"Survival prediction performance {context}. Entries are mean (SD)"
            caption += f" over {n_runs} experimental repetitions." if n_runs is not None else " across experimental repetitions."
        if all(c.endswith(" (%)") for c, _ in metrics):
            caption += " Metrics are reported as percentages."
        caption = (captions or {}).get(key, caption)

        fallback = re.sub(r"[^a-z0-9]+", "_", str(key).lower()).strip("_") or "all"
        stem = meta.get("stem", f"{'synthetic' if kind == 'synth' else 'real'}_{fallback}")
        label = (labels or {}).get(key, f"tab:{stem}")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", stem):
            raise ValueError(f"Invalid generated filename: {stem!r}.")
        if not re.fullmatch(r"[A-Za-z0-9_:.-]+", label):
            raise ValueError(f"Invalid LaTeX label: {label!r}.")
        if stem in used_stems or label in used_labels:
            raise ValueError("Duplicate output filename or LaTeX label.")
        used_stems.add(stem)
        used_labels.add(label)

        headers = [
            ("Method" if kind == "real" else "Model") if c == "model"
            else headings.get(c, escape(c.replace("_", " ").title()))
            for c in hierarchy
        ] + [heading for _, heading in metrics]
        header = " & ".join(rf"\textbf{{{h}}}" for h in headers) + r" \\"
        colspec = "l" * len(hierarchy) + "c" * len(metrics)
        lines = [
            r"\begingroup",
            rf"\renewcommand{{\arraystretch}}{{{arraystretch}}}",
            rf"\setlength{{\tabcolsep}}{{{padding}pt}}",
        ]
        if is_long:
            lines += [
                rf"\begin{{longtable}}{{{colspec}}}",
                rf"\caption{{{caption}}}\label{{{label}}}\\",
                r"\toprule", header, r"\midrule", r"\endfirsthead",
                r"\toprule", header, r"\midrule", r"\endhead",
                r"\midrule", r"\endfoot", r"\bottomrule", r"\endlastfoot",
            ]
        else:
            lines += [rf"\begin{{table}}[{placement}]", r"\centering",
                      rf"\caption{{{caption}}}", rf"\label{{{label}}}"]
            if kind == "synth":
                lines.append(r"\resizebox{0.95\textwidth}{!}{%")
            lines += [rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", header, r"\midrule"]

        def same_prefix(i, j, level):
            return all(
                (pd.isna(frame.at[i, c]) and pd.isna(frame.at[j, c]))
                or frame.at[i, c] == frame.at[j, c]
                for c in hierarchy[:level + 1]
            )

        # Bound multirows to page-safe blocks. Small tables retain their full spans.
        starts = [0]
        if is_long:
            for i in range(1, len(frame)):
                if not same_prefix(i, i - 1, 0) or i - starts[-1] >= longtable_block_rows:
                    starts.append(i)
                elif len(hierarchy) > 1 and not same_prefix(i, i - 1, len(hierarchy) - 2):
                    # Keep all models for one scenario together where the cap allows.
                    end = i + 1
                    while end < len(frame) and same_prefix(i, end, len(hierarchy) - 2):
                        end += 1
                    if end - starts[-1] > longtable_block_rows:
                        starts.append(i)
        starts.append(len(frame))

        for block in range(len(starts) - 1):
            start, stop = starts[block:block + 2]
            for i in range(start, stop):
                row, cells = frame.iloc[i], []
                for level, c in enumerate(hierarchy):
                    value = "--" if pd.isna(row[c]) else escape(row[c])
                    if c == "model":
                        cells.append(value)
                    elif i > start and same_prefix(i, i - 1, level):
                        cells.append("")
                    else:
                        span = 1
                        while i + span < stop and same_prefix(i, i + span, level):
                            span += 1
                        if kind == "real" and c == "partition":
                            value = r"\rotatebox{90}{\textbf{" + value + "}}"
                            if span < 6:
                                # Keep the same rotation without overflowing short groups.
                                factor = f"{0.8 * span * arraystretch:g}"
                                limit = (
                                    r"\dimexpr" + factor + r"\ht\strutbox+"
                                    + factor + r"\dp\strutbox\relax"
                                )
                                rotated = value
                                value = (
                                    r"\begingroup\setbox0=\hbox{" + rotated + "}"
                                    + r"\ifdim\ht0>" + limit + r"\relax"
                                    + r"\resizebox{!}{" + limit + "}{" + rotated + "}"
                                    + r"\else" + rotated + r"\fi\endgroup"
                                )
                        cells.append(rf"\multirow{{{span}}}{{*}}{{{value}}}")
                cells += [metric_cell(row[c]) for c, _ in metrics]
                ending = r" \\*" if is_long and i < stop - 1 else r" \\"
                lines.append(" & ".join(cells) + ending)

                if i < len(frame) - 1:
                    changed = next((level for level in range(len(hierarchy) - 1)
                                    if not same_prefix(i, i + 1, level)), None)
                    if changed == 0 or (is_long and i == stop - 1):
                        lines.append(r"\midrule")
                    elif changed is not None:
                        trim = "(lr)" if kind == "synth" else ""
                        lines.append(rf"\cmidrule{trim}{{{changed + 1}-{len(headers)}}}")
                        if is_long:
                            # booktabs inserts breakable glue after its rule row;
                            # protect it as well as the preceding starred data row.
                            lines.append(r"\noalign{\unskip\nobreak\vskip\belowrulesep}")

        if is_long:
            lines.append(r"\end{longtable}")
        else:
            lines += [r"\bottomrule", r"\end{tabular}"]
            if kind == "synth":
                lines.append("}")
            lines.append(r"\end{table}")
        lines.append(r"\endgroup")
        tex = "\n".join(lines) + "\n"
        outputs[key] = tex
        pending.append((stem, tex))

    if dest is not None:
        dest.mkdir(parents=True, exist_ok=True)
        for stem, tex in pending:
            (dest / f"{stem}.tex").write_text(tex, encoding="utf-8")
    return outputs
