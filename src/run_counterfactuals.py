"""Generate V2 counterfactual JSON for the XGBoost or EBM model.

Examples:
  python src/run_counterfactuals.py --model xgboost --demo --output reports/counterfactual/sample_xgboost_counterfactuals.json
  python src/run_counterfactuals.py --model ebm --input applicant.json --num 3 --output out.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dice_engine import (
    CounterfactualError,
    generate_counterfactuals,
    load_policy,
)

DEMO_HIGH_RISK_APPLICANT = {
    "Age": 35,
    "Income": 15000,
    "LoanAmount": 240000,
    "CreditScore": 320,
    "MonthsEmployed": 0,
    "NumCreditLines": 2,
    "InterestRate": 24.5,
    "LoanTerm": 60,
    "DTIRatio": 0.9,
    "Education": "High School",
    "EmploymentType": "Unemployed",
    "MaritalStatus": "Single",
    "HasMortgage": "No",
    "HasDependents": "No",
    "LoanPurpose": "Home",
    "HasCoSigner": "No",
}


def main():
    parser = argparse.ArgumentParser(description="FairLend V2 DiCE counterfactuals")
    parser.add_argument("--model", choices=["xgboost", "ebm"], default="xgboost")
    parser.add_argument("--input", help="Path to applicant JSON file")
    parser.add_argument("--output", help="Path to output JSON file")
    parser.add_argument("--num", type=int, default=3)
    parser.add_argument("--policy", default=None)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    if args.demo:
        applicant = DEMO_HIGH_RISK_APPLICANT
    elif args.input:
        applicant = json.loads(Path(args.input).read_text(encoding="utf-8"))
    else:
        parser.error("Provide --input applicant.json or --demo")

    policy = load_policy(args.policy) if args.policy else None
    try:
        result = generate_counterfactuals(
            applicant,
            num_counterfactuals=args.num,
            policy=policy,
            model_name=args.model,
        )
    except CounterfactualError as exc:
        result = {
            "status": "error",
            "error_type": type(exc).__name__,
            "status_code": exc.status_code,
            "detail": str(exc),
        }

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Wrote {output_path}")
    else:
        print(json.dumps(result, indent=2))
    return 0 if result.get("status") != "error" else 1


if __name__ == "__main__":
    raise SystemExit(main())
