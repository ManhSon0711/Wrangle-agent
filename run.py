"""Run the WrangleAgent pipeline on a CSV file.

Usage:
    python run.py data/sample_housing.csv \
        --description "Canberra housing listings" --goal "predict house price"

    python run.py data/sample_housing.csv \
        --context-file data/sample_context.txt --goal-file data/sample_goal.txt

Saves outputs/report.json, outputs/standardised.csv and outputs/cleaned.csv.
Add --no-ai to run only the steps that do not call Agentaus.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from wrangle_agent.agentaus_client import ask_agentaus
from wrangle_agent.cleaning import apply_steps
from wrangle_agent.context import load_text
from wrangle_agent.planner import default_plan, make_plan
from wrangle_agent.profiler import profile_dataframe
from wrangle_agent.quality_assessment import assess_quality, update_with_review
from wrangle_agent.rules import check_rules
from wrangle_agent.semantic_review import review_with_agentaus
from wrangle_agent.standardise import label_columns, standardise_dataframe
from wrangle_agent.typos import fix_typos


def score(data: pd.DataFrame, id_columns: list[str], rules: list) -> tuple[dict, list[dict]]:
    """
    - Input: a dataset, the identifier columns confirmed by Agentaus, and its rules
    - Output: (quality report, rule-check results)
    - Goal: score any version of the data (raw, standardised, cleaned) the same way,
      so before / after comparisons are fair
    - Example: score(cleaned, ["listing_id"], rules) -> ({"dataset": {...}, ...}, [...])
    """
    quality = assess_quality(data, profile_dataframe(data))
    rule_results = check_rules(data, rules)
    if rules or id_columns:
        quality = update_with_review(data, quality, id_columns, rule_results)
    return quality, rule_results


def main() -> None:
    parser = argparse.ArgumentParser(description="WrangleAgent: automated data cleaning with Agentaus")
    parser.add_argument("csv", help="path to the CSV file")
    parser.add_argument("--description", default="", help="short description of the data")
    parser.add_argument("--goal", default="general analysis", help="what the data will be used for")
    parser.add_argument("--context-file", help="text file describing the data (overrides --description)")
    parser.add_argument("--goal-file", help="text file describing the goal (overrides --goal)")
    parser.add_argument("--out", default="outputs", help="folder for the report and cleaned data")
    parser.add_argument("--no-ai", action="store_true", help="skip the Agentaus review")
    args = parser.parse_args()
    args.description = load_text(args.context_file, fallback=args.description)
    args.goal = load_text(args.goal_file, fallback=args.goal)

    df = pd.read_csv(args.csv)
    profile = profile_dataframe(df)
    quality = assess_quality(df, profile)
    report = {"profile": profile, "quality": quality}

    print(f"Loaded {profile['n_rows']} rows x {profile['n_cols']} columns")
    print("Quality (before AI review):", quality["dataset"])

    review, rules, id_columns = None, [], []
    if not args.no_ai:
        print("Asking Agentaus to review the columns...")
        review = review_with_agentaus(profile, quality, args.description, args.goal)
        rules = review.rules
        id_columns = [d.column for d in review.id_columns if d.is_id]
        quality, rule_results = score(df, id_columns, rules)   # second pass: rules + IDs
        report["review"] = review.model_dump()
        report["rule_validity"] = rule_results
        report["quality"] = quality

        for d in review.id_columns:
            print(f"  ID? {d.column}: {d.is_id} ({d.reason})")
        for d in review.categorical_columns:
            print(f"  Category? {d.column}: {d.is_categorical} ({d.reason})")
        for m in review.matching:
            print(f"  Typo matching {m.column}: {m.comparison}, blocking {m.blocking} ({m.reason})")
        for item in review.skipped:
            print(f"  Ignored invalid reply item: {item}")
        for r in rule_results:
            print(f"  Rule {r['column']} {r['rule']}: {r['n_violations']} violation(s), "
                  f"validity {r['validity']}%  e.g. {r['examples']}")
            if "warning" in r:
                print(f"    WARNING: {r['warning']}")

    # standardise: certain, goal-independent fixes (the first step that changes the data)
    print("Standardising formats and labels...")
    clean, log = standardise_dataframe(df, profile, review)
    for entry in log:
        if entry["action"] == "unify_spelling":
            print(f"  {entry['column']}: '{entry['from']}' -> '{entry['to']}' ({entry['method']})")
        elif entry["action"] == "needs_review":
            print(f"  REVIEW {entry['column']}: {entry['problem']}")
        elif entry["action"] == "parse_datetime":
            print(f"  {entry['column']}: parse_datetime, dayfirst={entry['dayfirst']} ({entry['basis']}), "
                  f"{entry['n_unparsed']} value(s) could not be parsed")
        else:
            print(f"  {entry['column']}: {entry['action']}, {entry['n_unparsed']} value(s) could not be parsed")

    # typos: Python proposes similar pairs, Agentaus decides which are real typos
    categories = label_columns(profile, review)
    print(f"Looking for typos in: {', '.join(categories) or 'no category columns'}")
    clean, typo_log = fix_typos(clean, categories, review, args.description,
                                ask=None if args.no_ai else ask_agentaus)
    for entry in typo_log:
        if entry["action"] == "merge_typo":
            print(f"  {entry['column']}: '{entry['from']}' -> '{entry['to']}' (typo: {entry['reason']})")
        elif entry["action"] == "kept":
            print(f"  {entry['column']}: '{entry['value']}' kept, not '{entry['closest']}' ({entry['reason']})")
        else:
            print(f"  REVIEW {entry['column']}: '{entry.get('value')}' may be a typo of "
                  f"'{entry.get('closest', '?')}' (similarity {entry.get('similarity', '?')}), left unchanged")

    quality_after, rule_results_after = score(clean, id_columns, rules)
    report["standardise_log"] = log
    report["typo_log"] = typo_log
    report["quality_after"] = quality_after

    print("Quality before:", quality["dataset"])
    print("Quality after: ", quality_after["dataset"])

    # the same rules on the standardised data, to show what changed
    if rules:
        report["rule_validity_after"] = rule_results_after
        print("Rule violations before -> after standardising and typo fixes:")
        for before, after in zip(report["rule_validity"], rule_results_after):
            print(f"  {before['column']} {before['rule']}: "
                  f"{before['n_violations']} -> {after['n_violations']}")

    # plan and apply the goal-dependent cleaning steps
    profile_std = profile_dataframe(clean)
    if args.no_ai:
        print("Building a default cleaning plan (no AI)...")
        plan = default_plan(profile_std, rule_results_after)
    else:
        print(f"Asking Agentaus to plan the cleaning for: {args.goal.splitlines()[0][:80]}")
        plan = make_plan(profile_std, rule_results_after, args.description, args.goal)
    cleaned, cleaning_log = apply_steps(clean, plan.steps)
    quality_final, final_rules = score(cleaned, id_columns, rules)
    report["plan"] = plan.model_dump()
    report["cleaning_log"] = cleaning_log
    report["quality_final"] = quality_final

    for entry in cleaning_log:
        target = f" {entry['column']}" if "column" in entry else ""
        status = "" if entry["status"] == "done" else f" [SKIPPED: {entry['problem']}]"
        print(f"  {entry['tool']}{target}: {entry.get('reason', '')}{status}")

    print(f"Rows: {len(df)} -> {len(cleaned)}")
    print("Quality final: ", quality_final["dataset"])
    if rules:
        report["rule_validity_final"] = final_rules
        remaining = sum(r["n_violations"] for r in final_rules)
        print(f"Rule violations remaining: {remaining}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    clean.to_csv(out / "standardised.csv", index=False)
    cleaned.to_csv(out / "cleaned.csv", index=False)
    print(f"Saved {out / 'report.json'}, {out / 'standardised.csv'} and {out / 'cleaned.csv'}")


if __name__ == "__main__":
    main()