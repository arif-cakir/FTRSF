import pandas as pd


def get_problem_runs(file_path):
    df = pd.read_csv(file_path)

    metrics = ["c_index", "ibs", "auc", "c_index_ipcw"]

    # Rows where any listed metric is null OR c_index == 0.5
    mask = df[metrics].isna().any(axis=1) | (df["c_index"] == 0.5)

    result_df = df.loc[mask].copy()
    result_df["target_run_number"] = result_df["run_number"] - 1

    key_cols = [
        "target_run_number",
        "dataset",
        "partition",
        "num_sites",
        "model",
    ]

    # Keep only requested columns and ensure uniqueness
    result_df = result_df[key_cols].drop_duplicates().reset_index(drop=True)

    return result_df