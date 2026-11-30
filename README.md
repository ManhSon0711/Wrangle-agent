# WrangleAgent

An automated data-cleaning pipeline that uses the Agentaus API for the decisions that need context.

Give it a messy CSV, a short description of the data, and a goal (e.g. *"predict house price"*, *"detect fraudulent listings"*). WrangleAgent profiles the data, scores its quality, asks Agentaus what the columns mean and how to clean them for that goal, applies the plan with Python, and reports exactly what changed.

## Background

Cleaning data is most of the work in any data project, and much of it is mechanical: counting missing values, removing duplicates, parsing numbers stored as text. These steps can be automated with plain code.

Some decisions, however, cannot be made from the numbers alone. They depend on what the data *means* and what it will be used for:

- Is a column of unique values an identifier (`email`, `uniid`) or just a highly varied measurement (`salary`)?
- Is `Bradon` a typo of `Braddon`, or is `Kingstown` a different place from `Kingston`?
- Is `99999` in a land-size column a real value, or a placeholder?
- Should duplicate listings be removed (they bias a price model) or kept (they may be the fraud you are looking for)?

WrangleAgent automates everything that can be measured, and sends only these context-dependent questions to Agentaus.

## Design principles

- **Python measures, AI interprets.** Python computes objective evidence: types, missing rates, duplicates, distributions, outliers, string similarity. Agentaus makes the judgements that need context.
- **The model never sees raw rows**, only a compact JSON profile. Data stays private and prompts stay small regardless of dataset size.
- **The model chooses, Python executes.** Agentaus can only pick from a predefined toolbox. Every number in the report is computed by code.
- **Never trust the model blindly.** Every reply is validated with pydantic; unknown columns, unknown tools and steps that cannot run are rejected or skipped, and identifier columns are never modified.
- **Everything is logged.** Each change records what was done, to how many values, and why.

## Pipeline

```mermaid
flowchart TD
    A[/"CSV + description + goal"/] --> B["Profiling<br/>profiler.py"]
    B --> C["Quality assessment<br/>quality_assessment.py"]
    C --> D{{"Semantic review<br/>semantic_review.py<br/>(Agentaus)"}}
    D -->|"ID decisions +<br/>validation rules"| E["Rule checking<br/>rules.py"]
    E --> F["Standardisation<br/>standardise.py"]
    F -.->|"grey-zone label matches"| G{{"Agentaus"}}
    G -.-> F
    F --> H{{"Planner<br/>planner.py<br/>(Agentaus)"}}
    H -->|"cleaning steps + reasons"| I["Cleaning toolbox<br/>cleaning.py"]
    I --> J[/"Cleaned CSV + report.json<br/>quality and rule checks before / after"/]

    classDef ai fill:#fde7c8,stroke:#d08a2c,color:#000
    class D,G,H ai
```

Orange boxes call Agentaus; every other step is plain Python.

| Stage | What it does |
|---|---|
| **Profiling** | Detects each column's real type (including numbers and dates stored as text), missing values, five-number summary, skew, IQR outliers and identifier evidence |
| **Quality assessment** | Scores completeness, uniqueness, type validity and consistency, per column and for the whole dataset |
| **Semantic review** | Agentaus confirms which columns are identifiers and proposes validation rules from what each column means |
| **Rule checking** | Applies the rules to the real data, counts violations, and warns when a rule is broken by so much of the data that the rule itself may be wrong |
| **Standardisation** | Fixes that are right for any goal: parses numbers and dates stored as text, and merges spelling variants and typos into one canonical label |
| **Planner** | Agentaus chooses goal-dependent fixes (duplicates, outliers, missing values) from the toolbox, with a reason for each |
| **Cleaning** | Runs the plan in a safe order (duplicates → outliers → missing values), skipping any step that cannot run |

## Code structure

Each box is a module; `+` marks the public functions, `-` the internal helpers.

```mermaid
classDiagram
    direction LR

    class run {
        +main()
    }
    class profiler {
        +profile_dataframe(df) dict
        -_infer_kind(s) str
        -_id_evidence(s) dict
        -_numeric_parse_rate(s) float
        -_datetime_parse_rate(s) float
        -_numeric_stats(s) dict
    }
    class quality_assessment {
        +assess_quality(df, profile) dict
        -_normalise_label(value) str
        -_label_consistency(s) tuple
        -_value_pattern(value) str
        -_format_consistency(s) tuple
        -_validity(s, kind) float
    }
    class agentaus_client {
        +ask_agentaus(system, user) str
        AgentausError
    }
    class semantic_review {
        +review_with_agentaus(profile, quality, description, goal) Review
        +parse_review(text, columns) Review
        +build_prompt(...) str
        -_extract_json(text) dict
        IdDecision, Rule, Review
    }
    class rules {
        +check_rules(df, rules) list
        +check_rule(df, rule) dict
        -_as_numbers(s) Series
    }
    class standardise {
        +standardise_dataframe(df, profile, rules, description, ask) tuple
        +standardise_labels(s, allowed) tuple
        +parse_numeric_text(s) tuple
        +parse_datetime_text(s) tuple
        +resolve_grey_zone(cases, description, ask) dict
        -_canonical_map(s, allowed) dict
        -_display_form(value) str
    }
    class planner {
        +make_plan(profile, rule_results, description, goal) Plan
        +default_plan(profile, rule_results) Plan
        +build_plan_prompt(...) str
        Plan
    }
    class cleaning {
        +apply_steps(df, steps) tuple
        +drop_duplicates / keep_latest
        +outliers_to_missing / drop_outlier_rows / cap_outliers
        +drop_missing_rows / fill_median / fill_mean
        +fill_mode / fill_group_median
        -_problem(df, step) str
        -_bounds(s, step) tuple
        Step, TOOLBOX
    }

    run --> profiler
    run --> quality_assessment
    run --> semantic_review
    run --> rules
    run --> standardise
    run --> planner
    run --> cleaning
    quality_assessment --> profiler : reuses parse rates
    semantic_review --> agentaus_client
    planner --> agentaus_client
    standardise --> agentaus_client : grey zone
    standardise --> quality_assessment : reuses _normalise_label
    rules --> semantic_review : Rule
    planner --> cleaning : Step
```

## How the AI-dependent decisions work

### Identifier columns

A column with almost all distinct values could be an identifier or simply a highly varied measurement. The profiler only flags a `potential_id` and records the evidence:

```json
"id_evidence": {"unique_ratio": 0.968, "id_like_type": true, "is_sequential": true, "strength": "weak"}
```

Agentaus then decides using the column name, sample values and the dataset description.

### Typos and spelling variants

Labels are matched to a canonical list (from the `allowed_values` rule proposed by Agentaus, or else the most common spellings) in three stages:

| Case | Example | Action |
|---|---|---|
| Same after lower-casing and removing punctuation | `BRADDON`, `Kingston.` | merged |
| Jaro-Winkler similarity ≥ 0.95 **and** the variant is rare | `Bradon` (0.971, 2 rows) | merged as a typo |
| Similar but common, or similarity 0.85–0.95 | `Kingstown` (0.978, 30 rows) | sent to Agentaus, left unchanged if it says "different" |
| Similarity below 0.85 | `Ashton` vs `Acton` (0.84) | kept as a different value |

The rarity check matters: Jaro-Winkler rewards a shared prefix, so `Kingstown` scores as high as a typo even though it may be a real, different place.

### Same data, different goal, different plan

On the sample dataset, the planner produced different plans for different goals:

| | Goal: *predict house price* | Goal: *detect fraudulent listings* |
|---|---|---|
| Duplicate listings | removed (310 → 300 rows), since they would be over-weighted in training | **kept**, since repeated listings may be what needs investigating |
| `land_size_m2 = 99999` | set to missing, then filled with the median (skew 7.5) | set to missing, then filled with the median per property type |
| Missing `bedrooms` | filled with the median | filled with the median |

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file from the template and add your Agentaus API key:

```bash
cp .env.example .env        # macOS / Linux
copy .env.example .env      # Windows
```

Check the key works:

```bash
python check_api.py
```

## Usage

```bash
python run.py data/sample_housing.csv \
    --description "Canberra housing listings" \
    --goal "predict house price"
```

Outputs, saved in `outputs/`:

- `report.json`: profile, quality scores, ID decisions, rules, every change made, and quality and rule checks before and after
- `standardised.csv`: the data after the goal-independent fixes
- `cleaned.csv`: the final data after the planner's steps

Add `--no-ai` to run without calling the API (a default, goal-agnostic plan is used instead).

`data/sample_housing.csv` is a deliberately messy Canberra housing dataset (generated by `data/make_sample.py`) with duplicates, missing values, placeholder outliers, inconsistent suburb names, and prices and dates stored as text.

## Tests

```bash
python -m pytest -v
```

Every AI-dependent step is tested with fake model replies, so the tests need no API key. They cover malformed replies, made-up columns and tools, a model trying to merge into a value it was not offered, and steps that cannot run.

## Limitations

- **Accuracy and timeliness are not scored**, as they need reference data or knowledge of when values were last updated.
- **Model replies vary between runs**, so rules and plans can differ slightly each time.
- **Filling values can hide signals.** For goals such as fraud detection, a missing value or an impossible value can itself be informative.
- **Duplicates are exact matches only.** Near-duplicate records (e.g. "Tim Smith" vs "Timothy Smith") need record linkage, which is not implemented yet.

## Project structure

```
wrangle-agent/
├── wrangle_agent/
│   ├── profiler.py            # column types, statistics, ID evidence
│   ├── quality_assessment.py  # quality scores
│   ├── agentaus_client.py     # single place for Agentaus API calls
│   ├── semantic_review.py     # Agentaus: ID decisions + validation rules
│   ├── rules.py               # rule checking
│   ├── standardise.py         # parsing + label standardisation
│   ├── planner.py             # Agentaus: cleaning plan for the goal
│   └── cleaning.py            # cleaning toolbox
├── tests/                     # pytest unit tests (no API key needed)
├── data/
│   ├── make_sample.py         # generates the messy sample dataset
│   └── sample_housing.csv
├── run.py                     # command-line entry point
├── check_api.py               # checks the Agentaus API key
├── requirements.txt
├── pytest.ini
├── .env.example               # template for the API key (.env is git-ignored)
└── README.md
```