import os
import time
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from main import Config
from data_generation import *
from models import *
from utils import *
from data_splits import *
from evaluation import *


REQUIRED_COLUMNS = [
    "target_run_number",
    "dataset",
    "partition",
    "num_sites",
    "model",
]

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [
        str(col).strip().lower().replace(" ", "_").replace("-", "_")
        for col in df.columns
    ]
    return df


def load_problem_runs(problem_runs_path: str) -> pd.DataFrame:
    problem_df = pd.read_csv(problem_runs_path)

    missing_cols = [
        col for col in REQUIRED_COLUMNS
        if col not in problem_df.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Missing required columns in {problem_runs_path}: {missing_cols}"
        )

    problem_df = (
        problem_df[REQUIRED_COLUMNS]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    problem_df["target_run_number"] = problem_df["target_run_number"].astype(int)
    problem_df["num_sites"] = problem_df["num_sites"].astype(int)

    return problem_df

def remove_runs_already_in_output(
    problem_df: pd.DataFrame,
    output_path: str,
) -> pd.DataFrame:
    if not os.path.exists(output_path):
        print(f"No existing output file found at {output_path}. Nothing to skip.")
        return problem_df

    output_df = pd.read_csv(output_path)
    output_df = normalize_columns(output_df)

    required_output_cols = [
        "run_number",
        "dataset",
        "partition",
        "num_sites",
        "model",
    ]

    missing_cols = [
        col for col in required_output_cols
        if col not in output_df.columns
    ]

    if missing_cols:
        print(
            f"Warning: cannot remove existing rows because {output_path} "
            f"is missing columns: {missing_cols}"
        )
        return problem_df

    output_df = output_df[required_output_cols].drop_duplicates()

    output_df["run_number"] = output_df["run_number"].astype(int)
    output_df["num_sites"] = output_df["num_sites"].astype(int)

    for col in ["dataset", "partition", "model"]:
        output_df[col] = output_df[col].astype(str).str.strip()

    problem_compare = problem_df.copy()


    problem_compare["run_number"] = (
        problem_compare["target_run_number"].astype(int) + 1
    )

    problem_compare["num_sites"] = problem_compare["num_sites"].astype(int)

    for col in ["dataset", "partition", "model"]:
        problem_compare[col] = problem_compare[col].astype(str).str.strip()

    before_count = len(problem_compare)

    merged = problem_compare.merge(
        output_df,
        on=["run_number", "dataset", "partition", "num_sites", "model"],
        how="left",
        indicator=True,
    )

    filtered = merged[merged["_merge"] == "left_only"].copy()

    skipped_count = before_count - len(filtered)

    print(
        f"Removed {skipped_count} problem rows that already exist in {output_path}."
    )

    filtered = filtered[REQUIRED_COLUMNS].reset_index(drop=True)

    return filtered
def retry_problem_runs(
    problem_runs_path: str = "problem_runs.csv",
    output_path: str = "./results/problem_runs_retry_results.csv",
    append: bool = True,
):
    config = Config()

    problem_df = load_problem_runs(problem_runs_path)

    output_dir = os.path.dirname(output_path)
    output_filename = os.path.basename(output_path)
    experiment_name = os.path.splitext(output_filename)[0]

    if output_dir == "":
        output_dir = "."

    os.makedirs(output_dir, exist_ok=True)


    problem_df = remove_runs_already_in_output(problem_df, output_path)

    if problem_df.empty:
        print("No problem runs left after removing rows already in output_path.")
        return


    print(f"Loaded {len(problem_df)} unique problem runs from {problem_runs_path}")
    print(f"Retry results will be saved to: {output_path}")

    grouped = problem_df.groupby(
        ["dataset", "partition", "num_sites"],
        dropna=False,
    )

    for (dataset, partition, num_sites), group_df in grouped:
        print("\n" + "=" * 80)
        print(
            f"Preparing data | "
            f"dataset={dataset} | "
            f"partition={partition} | "
            f"num_sites={num_sites}"
        )
        print("=" * 80)

        sites = get_site_data(
            dataset_name=dataset,
            num_sites=num_sites,
            split_type=partition,
            split_seed=config.random_state,
            min_samples=2,
            alpha=config.alpha,
            num_bins=config.num_bins,
            random_state=config.random_state,
        )

        target_no_split = sites["site_0"]

        aux_sites = {
            site_name: site_data
            for site_name, site_data in sites.items()
            if site_name != "site_0"
        }

        for _, row in group_df.iterrows():
            target_run_number = int(row["target_run_number"])
            model = row["model"]

            retry_random_state = config.random_state + target_run_number * 1000

            print("\n" + "-" * 80)
            print(
                f"Retrying | "
                f"target_run_number={target_run_number} | "
                f"saved_run_number={target_run_number + 1} | "
                f"dataset={dataset} | "
                f"partition={partition} | "
                f"num_sites={num_sites} | "
                f"model={model} | "
                f"random_state={retry_random_state}"
            )
            print("-" * 80)

            np.random.seed(retry_random_state)

            target_site = {
                "X_train": None,
                "X_test": None,
                "y_train": None,
                "y_test": None,
            }

            (
                target_site["X_train"],
                target_site["X_test"],
                target_site["y_train"],
                target_site["y_test"],
            ) = train_test_split(
                target_no_split["X"],
                target_no_split["y"],
                test_size=config.test_size,
                random_state=retry_random_state,
                stratify=target_no_split["y"]["event"],
            )

            print(
                f'target test censoring rate: '
                f'{1 - np.mean(target_site["y_test"]["event"]):.2f}'
            )
            print(
                f'target train censoring rate: '
                f'{1 - np.mean(target_site["y_train"]["event"]):.2f}'
            )
            print(
                f'target test median survival time: '
                f'{np.median(target_site["y_test"]["time"]):.2f}'
            )
            print(
                f'target train median survival time: '
                f'{np.median(target_site["y_train"]["time"]):.2f}'
            )
            print(f'target test number of samples: {len(target_site["y_test"])}')
            print(f'target train number of samples: {len(target_site["y_train"])}')

            for aux_site_name, aux_site_data in aux_sites.items():
                print(
                    f'{aux_site_name} censoring rate: '
                    f'{1 - np.mean(aux_site_data["y"]["event"]):.2f}'
                )
                print(
                    f'{aux_site_name} median survival time: '
                    f'{np.median(aux_site_data["y"]["time"]):.2f}'
                )

            timer_start = time.time()
            try:
                results = experiment_eval(
                    target_site=target_site,
                    aux_sites=aux_sites,
                    model_name=model,
                    param_grid=config.param_grid,
                    cv=config.cv_folds,
                    use_scaler=config.use_scaler,
                    num_time_points_train=config.num_time_points_train,
                    num_time_points_test=config.num_time_points_test,
                    random_state=retry_random_state,
                )
            except Exception as e:
                print(f"Error during experiment_eval for target_run_number={target_run_number}: {e}")
                results = {'C-Index': [np.nan], 'C-Index IPCW': [np.nan], 'IBS': [np.nan], 'AUC': [np.nan]}
                
            time_spent = time.time() - timer_start

            add_line_to_csv_real(
                run_number=target_run_number + 1,
                dataset=dataset,
                time_spent=time_spent,
                partition=partition,
                num_sites=num_sites,
                model=model,
                results=results,
                experiment_name=experiment_name,
                save_path=output_dir,
            )

            print(
                f"{datetime.now():%Y-%m-%d %H:%M:%S} | "
                f"saved_run_number={target_run_number + 1} | "
                f"target_run_number={target_run_number} | "
                f"C-Index={results['C-Index'][0]:.4f} | "
                f"Model={model} | "
                f"Dataset={dataset} | "
                f"Partition={partition} | "
                f"Num sites={num_sites} | "
                f"Time spent={time_spent:.2f}s"
            )

    print("\nRetry completed.")
    print(f"Saved retry results to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Retry only problem runs listed in problem_runs.csv"
    )

    parser.add_argument(
        "--problem-runs-path",
        default="problem_runs.csv",
        help="Input CSV containing target_run_number, dataset, partition, num_sites, model",
    )

    parser.add_argument(
        "--output-path",
        default="./results/problem_runs_retry_results.csv",
        help="Output CSV path for retried experiment results",
    )

    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to the output CSV instead of replacing it",
    )

    args = parser.parse_args()

    retry_problem_runs(
        problem_runs_path=args.problem_runs_path,
        output_path=args.output_path,
        append=args.append,
    )

    # python3 retry_problem_runs.py --problem-runs-path problem_runs.csv --append