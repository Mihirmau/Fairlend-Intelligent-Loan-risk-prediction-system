"""Retrain the Explainable Boosting Machine on the FairLend V2 dataset.

The V2 dataset files are required for real training:
  data/raw/Loan_default.csv
  data/processed/clean.csv
  data/processed/train.csv
  data/processed/test.csv

If train.csv and test.csv are missing, the script writes an honest status
report and exits with code 2. It never falls back to the old FairLend dataset.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd

from ebm_pipeline import (
    ROOT,
    load_policy,
    resolve_path,
    timestamp,
    train_v2_ebm,
    write_json,
)


def missing_dataset_files(policy):
    required = {
        "raw_dataset": ROOT / "data" / "raw" / "Loan_default.csv",
        "processed_clean": ROOT / "data" / "processed" / "clean.csv",
        "processed_train": resolve_path(policy["train_data_path"]),
        "processed_test": resolve_path(policy["test_data_path"]),
    }
    return {name: path.as_posix() for name, path in required.items() if not path.exists()}


def main():
    parser = argparse.ArgumentParser(description="FairLend V2 EBM retraining")
    parser.add_argument("--policy", default=None, help="Path to ebm_policy.json")
    parser.add_argument("--trials", type=int, default=None, help="Override HPO trials per strategy")
    parser.add_argument("--no-xgboost-compare", action="store_true")
    args = parser.parse_args()

    policy = load_policy(args.policy)
    report_dir = ROOT / policy.get("report_dir", "reports/ebm_v2")
    missing = missing_dataset_files(policy)
    if missing:
        payload = {
            "status": "blocked_missing_dataset",
            "created_at": timestamp(),
            "message": (
                "FairLend V2 training data is unavailable. Real EBM retraining "
                "was not run. The old FairLend dataset was not used."
            ),
            "missing_files": missing,
            "required_columns": list(policy["feature_config"]["raw_input_features"])
            + [policy["target"]],
            "expected_schema": "docs/input_schema.json",
            "next_step": (
                "Restore data/processed/train.csv and data/processed/test.csv "
                "(or data/raw/Loan_default.csv and run src/preprocessing.py), "
                "then run: python src/train_ebm.py"
            ),
        }
        write_json(report_dir / "status.json", payload)
        print(json.dumps(payload, indent=2))
        return 2

    train_df = pd.read_csv(resolve_path(policy["train_data_path"]))
    test_df = pd.read_csv(resolve_path(policy["test_data_path"]))
    result = train_v2_ebm(
        train_df,
        test_df,
        policy,
        hpo_trials_override=args.trials,
        compare_xgboost=not args.no_xgboost_compare,
    )
    summary = {
        "status": "trained_and_evaluated",
        "model_name": result["model_name"],
        "selected_strategy": result["selected_strategy"],
        "threshold": result["threshold"],
        "validation_metrics": result["validation_metrics"],
        "test_metrics": result["test_metrics"],
        "model_comparison": result["model_comparison"],
        "artifact": result.get("artifact"),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
