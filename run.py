"""Run the pipeline built so far on a CSV file.

Usage:
    python run.py data/sample_housing.csv \
        --description "Canberra housing listings" --goal "predict house price"

Saves outputs/report.json and outputs/standardised.csv.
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
from wrangle_agent.agentaus_client import ask_agentaus
from wrangle_agent.semantic_review import review_with_agentaus
from wrangle_agent.standardise import standardise_dataframe


def main() -> None:
    parser = argparse.ArgumentParser(description="WrangleAgent: profile, assess and review a dataset")
    parser.add_argument("csv", help="path to the CSV file")
    parser.add_argument("--description", default="", help="short description of the data")
    parser.add_argument("--goal", default="general analysis", help="what the data will be used for")
    parser.add_argument("--out", default="outputs", help="folder for the report and cleaned data")
    parser.add_argument("--no-ai", action="store_true", help="skip the Agentaus review")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    profile = profile_dataframe(df)
    quality = assess_quality(df, profile)
    report = {"profile": profile, "quality": quality}

    print(f"Loaded {profile['n_rows']} rows x {profile['n_cols']} columns")
    print("Quality:", quality["dataset"])

    rules = []
    if not args.no_ai:
        print("Asking Agentaus to review the columns...")
        review = review_with_agentaus(profile, quality, args.description, args.goal)
        rules = review.rules
        rule_results = check_rules(df, rules)
        report["review"] = review.model_dump()
        report["rule_validity"] = rule_results

        for d in review.id_columns:
            print(f"  ID? {d.column}: {d.is_id} ({d.reason})")
        for r in rule_results:
            print(f"  Rule {r['column']} {r['rule']}: {r['n_violations']} violation(s), "
                  f"validity {r['validity']}%  e.g. {r['examples']}")
            if "warning" in r:
                print(f"    WARNING: {r['warning']}")

    # standardise: the first step that changes the data
    print("Standardising formats and labels...")
    clean, log = standardise_dataframe(
        df, profile, rules, args.description, ask=None if args.no_ai else ask_agentaus
    )
    quality_after = assess_quality(clean, profile_dataframe(clean))
    report["standardise_log"] = log
    report["quality_after"] = quality_after

    for entry in log:
        if entry["action"] == "merge_label":
            print(f"  {entry['column']}: '{entry['from']}' -> '{entry['to']}' ({entry['method']})")
        elif entry["action"] == "needs_review":
            print(f"  REVIEW {entry['column']}: '{entry['value']}' looks like '{entry['closest']}' "
                  f"(similarity {entry['similarity']}), left unchanged")
        else:
            print(f"  {entry['column']}: {entry['action']}, {entry['n_unparsed']} value(s) could not be parsed")

    print("Quality before:", quality["dataset"])
    print("Quality after: ", quality_after["dataset"])

    # re-check the same rules on the standardised data, to show what changed
    if rules:
        rule_results_after = check_rules(clean, rules)
        report["rule_validity_after"] = rule_results_after
        print("Rule violations before -> after:")
        for before, after in zip(report["rule_validity"], rule_results_after):
            print(f"  {before['column']} {before['rule']}: "
                  f"{before['n_violations']} -> {after['n_violations']}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    clean.to_csv(out / "standardised.csv", index=False)
    print(f"Saved {out / 'report.json'} and {out / 'standardised.csv'}")

if __name__ == "__main__":
    main()