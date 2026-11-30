"""Run the pipeline built so far on a CSV file.

Usage:
    python run.py data/sample_housing.csv \
        --description "Canberra housing listings" --goal "predict house price"

Add --no-ai to run only the steps that do not call Agentaus.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from wrangle_agent.profiler import profile_dataframe
from wrangle_agent.quality_assessment import assess_quality
from wrangle_agent.rules import check_rules
from wrangle_agent.semantic_review import review_with_agentaus


def main() -> None:
    parser = argparse.ArgumentParser(description="WrangleAgent: profile, assess and review a dataset")
    parser.add_argument("csv", help="path to the CSV file")
    parser.add_argument("--description", default="", help="short description of the data")
    parser.add_argument("--goal", default="general analysis", help="what the data will be used for")
    parser.add_argument("--out", default="outputs/report.json", help="where to save the report")
    parser.add_argument("--no-ai", action="store_true", help="skip the Agentaus review")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    profile = profile_dataframe(df)
    quality = assess_quality(df, profile)
    report = {"profile": profile, "quality": quality}

    print(f"Loaded {profile['n_rows']} rows x {profile['n_cols']} columns")
    print("Quality:", quality["dataset"])

    if not args.no_ai:
        print("Asking Agentaus to review the columns...")
        review = review_with_agentaus(profile, quality, args.description, args.goal)
        rule_results = check_rules(df, review.rules)
        report["review"] = review.model_dump()
        report["rule_validity"] = rule_results

        for d in review.id_columns:
            print(f"  ID? {d.column}: {d.is_id} ({d.reason})")
        for r in rule_results:
            print(f"  Rule {r['column']} {r['rule']}: {r['n_violations']} violation(s), "
                  f"validity {r['validity']}%  e.g. {r['examples']}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"Report saved to {out}")


if __name__ == "__main__":
    main()