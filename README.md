# WrangleAgent

An automated data-cleaning pipeline for simple tabular data, using the Agentaus API for the decisions that need context.

You give it a messy CSV file, a plain-text description of the data, and a plain-text description of what you want to use the data for. It cleans the data and tells you exactly what it changed and why.

## What kind of data it works with

WrangleAgent is built for **basic, single-table data**:

- ✅ One CSV file, one row per record (e.g. one listing, one customer, one transaction)
- ✅ Numbers, dates, categories and short text, including messy versions of these
  (`"$797,089"`, `"01/02/2025"`, `"BRADDON"`, `"Bradon"`)
- ✅ Small to medium size (thousands of rows)

It is **not** designed for:

- ❌ Several related tables that need joining
- ❌ Long free text, images or nested data (JSON, XML)
- ❌ Near-duplicate records that need record linkage (e.g. "Tim Smith" vs "Timothy Smith")

## Input and output at a glance

```
        INPUT                                          OUTPUT
┌──────────────────────┐                     ┌──────────────────────────────┐
│ data.csv             │                     │ outputs/cleaned.csv          │
│   the messy data     │                     │   the cleaned data           │
├──────────────────────┤                     ├──────────────────────────────┤
│ context.txt          │ ──► WrangleAgent ──►│ outputs/standardised.csv     │
│   what the data is   │                     │   data after format fixes    │
├──────────────────────┤                     ├──────────────────────────────┤
│ goal.txt             │                     │ outputs/report.json          │
│   what it is for     │                     │   every check, decision and  │
└──────────────────────┘                     │   change, with reasons       │
                                             └──────────────────────────────┘
```

### Input 1: the data (`.csv`)

Any CSV with a header row. Example from `data/sample_housing.csv`:

```
listing_id,suburb,bedrooms,land_size_m2,price,listed_date,property_type
1000,Belconnen,2.0,338.6,"$797,089",01/01/2025,Unit
1001,BRADDON,5.0,379.1,"$1,072,223",02/01/2025,House
1002,belconnen ,1.0,,"$505,525",03/01/2025,Townhouse
```

### Input 2: what the data is (`context.txt`)

Plain English, written as you would explain the data to a colleague. No special format.
The more facts you give (units, codes for missing values, what a row represents), the fewer guesses the model has to make.
Example from `data/sample_context.txt`:

```
Residential property listings for Canberra, collected from a real-estate website
between January and October 2025. Each row is one advertised listing.

Columns:
- listing_id: the website's ID for the listing. The same listing can appear twice
  when the scraper picked it up on two days.
- land_size_m2: land area in square metres. Some agents type 99999 when they do not
  know the land size, so 99999 means "unknown", not a real value.
...
```

### Input 3: what the data is for (`goal.txt`)

Plain English. Say what you will do with the data and any constraints.
If you will predict a column, name it: the target column is never filled in.
Example from `data/sample_goal.txt`:

```
I want to train a regression model that predicts the advertised price of a property
from its suburb, number of bedrooms, land size and property type.

The target column is price. Listings should not be counted twice, because duplicates
would give them extra weight in training. I would rather keep as many listings as
possible, so please fill missing feature values instead of dropping rows.
```

### Output

| File | Contents |
|---|---|
| `outputs/cleaned.csv` | The final cleaned data |
| `outputs/standardised.csv` | The data after format fixes only (numbers, dates, spellings) |
| `outputs/report.json` | Quality scores before and after, ID decisions, validation rules, every change made and the reason for it |

The run also prints a readable summary. An excerpt from a real run with the goal *"predict house price"*:

```
Rule violations before -> after standardising:
  suburb allowed_values: 117 -> 0
  land_size_m2 between: 5 -> 5
Asking Agentaus to plan the cleaning for: predict house price
  drop_duplicates: Duplicate listings would be over-weighted during training and skew the price model.
  outliers_to_missing land_size_m2: Values like 99999 m2 are impossible placeholders for land size
    and would distort price predictions.
  fill_median land_size_m2: Land size is heavily right-skewed (skew 7.5), so the median robustly
    fills missing values without biasing the price model.
Rows: 310 -> 300
Quality final:  {'completeness': 100.0, 'uniqueness': 100.0, 'validity': 100.0, 'consistency': 100.0}
```

## Quick start

```bash
pip install -r requirements.txt
copy .env.example .env          # Windows  (macOS / Linux: cp .env.example .env)
# open .env and paste your Agentaus API key

python check_api.py             # check the key works

python run.py data/sample_housing.csv \
    --context-file data/sample_context.txt \
    --goal-file data/sample_goal.txt
```

For a quick try without writing files, use one-line descriptions instead:

```bash
python run.py data/sample_housing.csv --description "Canberra housing listings" --goal "predict house price"
```

Add `--no-ai` to run without calling the API (a simple default plan is used instead).

## Why use AI at all?

Much of data cleaning is mechanical and plain code does it well. But some decisions depend on what the data *means* and what it is *for*:

- Is a column of unique values an ID (`email`) or just a varied measurement (`salary`)?
- Is `Bradon` a typo of `Braddon`, or is `Kingstown` a different place from `Kingston`?
- Is `99999` a real land size, or a placeholder?
- Should duplicate listings be removed (they bias a price model) or kept (they may be the fraud you are looking for)?

WrangleAgent lets Python do everything that can be measured, and asks Agentaus only these questions.

## Design principles

- **Python measures, AI interprets.** Python computes types, missing rates, duplicates, outliers and string similarity. Agentaus makes the judgements that need context.
- **The model never sees raw rows.** It only receives a short summary of each column, so data stays private and prompts stay small.
- **The model chooses, Python executes.** Agentaus can only pick from a fixed set of cleaning tools. Every number in the report is computed by code.
- **Never trust the model blindly.** Every reply is checked: unknown columns or tools are rejected, steps that cannot run are skipped, and ID columns are never modified.
- **Everything is logged**, so you can see what changed, how much, and why.

## How it works

```mermaid
flowchart TD
    A[/"data.csv + context.txt + goal.txt"/] --> B["1. Profiling<br/>profiler.py"]
    B --> C["2. Quality assessment<br/>quality_assessment.py"]
    C --> D{{"3. Semantic review<br/>semantic_review.py<br/>(Agentaus)"}}
    D -->|"ID decisions +<br/>validation rules"| E["4. Rule checking<br/>rules.py"]
    E --> F["5. Standardisation<br/>standardise.py"]
    F -.->|"unclear spellings"| G{{"Agentaus"}}
    G -.-> F
    F --> H{{"6. Planner<br/>planner.py<br/>(Agentaus)"}}
    H -->|"cleaning steps + reasons"| I["7. Cleaning<br/>cleaning.py"]
    I --> J[/"cleaned.csv + report.json"/]

    classDef ai fill:#fde7c8,stroke:#d08a2c,color:#000
    class D,G,H ai
```

Orange steps call Agentaus; all other steps are plain Python.

| Step | In one sentence |
|---|---|
| 1. Profiling | Works out what each column really contains (e.g. numbers stored as text) and summarises it |
| 2. Quality assessment | Scores completeness, uniqueness, validity and consistency |
| 3. Semantic review | Agentaus decides which columns are IDs and what counts as a valid value |
| 4. Rule checking | Counts how many values break those rules, and warns if a rule looks too strict |
| 5. Standardisation | Fixes that are right for any goal: text to numbers and dates, one spelling per category |
| 6. Planner | Agentaus chooses how to handle duplicates, outliers and missing values for *your* goal |
| 7. Cleaning | Applies the plan in a safe order: duplicates → outliers → missing values |

## Examples of the AI-dependent decisions

### Same data, different goal, different plan

| | Goal: *predict house price* | Goal: *detect fraudulent listings* |
|---|---|---|
| Duplicate listings | removed (310 → 300 rows): they would be over-weighted in training | **kept**: repeated listings may be what needs investigating |
| `land_size_m2 = 99999` | set to missing, then filled with the median | set to missing, then filled with the median per property type |
| Missing `bedrooms` | filled with the median | filled with the median |

### Typos and spelling variants

| Case | Example | What happens |
|---|---|---|
| Same after ignoring case and punctuation | `BRADDON`, `Kingston.` | merged |
| Very similar (Jaro-Winkler ≥ 0.95) **and** rare | `Bradon`, 2 rows | merged as a typo |
| Very similar but common, or fairly similar (0.85–0.95) | `Kingstown`, 30 rows | Agentaus decides; left unchanged if it is a different value |
| Not similar enough (< 0.85) | `Ashton` vs `Acton` | kept as different values |

### ID columns

A column where almost every value is different could be an ID or just a varied measurement. Python only flags it as a possible ID with the evidence, and Agentaus decides using the column name and the description:

```json
"id_evidence": {"unique_ratio": 0.968, "id_like_type": true, "is_sequential": true, "strength": "weak"}
```

## Code structure

Each box is a file; `+` marks the main functions, `-` the helpers.

```mermaid
classDiagram
    direction LR

    class run {
        +main()
    }
    class context {
        +load_text(path, fallback) str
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
        -_extract_json(text) dict
        IdDecision, Rule, Review
    }
    class rules {
        +check_rules(df, rules) list
        +check_rule(df, rule) dict
    }
    class standardise {
        +standardise_dataframe(df, profile, rules, description, ask) tuple
        +standardise_labels(s, allowed) tuple
        +parse_numeric_text(s) tuple
        +parse_datetime_text(s) tuple
        +resolve_grey_zone(cases, description, ask) dict
    }
    class planner {
        +make_plan(profile, rule_results, description, goal) Plan
        +default_plan(profile, rule_results) Plan
        Plan
    }
    class cleaning {
        +apply_steps(df, steps) tuple
        +drop_duplicates / keep_latest
        +outliers_to_missing / drop_outlier_rows / cap_outliers
        +drop_missing_rows / fill_median / fill_mean
        +fill_mode / fill_group_median
        Step, TOOLBOX
    }

    run --> context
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
    standardise --> agentaus_client : unclear spellings
    standardise --> quality_assessment : reuses _normalise_label
    rules --> semantic_review : Rule
    planner --> cleaning : Step
```

## Tests

```bash
python -m pytest -v
```

All tests run without an API key: the AI steps are tested with fake model replies, including broken replies, made-up columns and tools, and steps that cannot run.

## Limitations

- **Basic data only:** one table, no joins, no long free text (see above).
- **Exact duplicates only:** near-duplicates such as "Tim Smith" vs "Timothy Smith" are not detected.
- **Accuracy and timeliness are not scored:** they need reference data or knowledge of when values were last updated.
- **Model replies vary between runs**, so rules and plans can differ slightly each time.
- **Filling values can hide signals:** for goals such as fraud detection, a missing or impossible value can itself be informative.
- **Tested mainly on the sample dataset**, which was generated with known problems.

## Project structure

```
wrangle-agent/
├── wrangle_agent/
│   ├── context.py             # reads context.txt and goal.txt
│   ├── profiler.py            # what each column contains
│   ├── quality_assessment.py  # quality scores
│   ├── agentaus_client.py     # the one place that calls the Agentaus API
│   ├── semantic_review.py     # Agentaus: ID decisions + validation rules
│   ├── rules.py               # rule checking
│   ├── standardise.py         # format and spelling fixes
│   ├── planner.py             # Agentaus: cleaning plan for the goal
│   └── cleaning.py            # cleaning tools
├── data/
│   ├── sample_housing.csv     # messy sample data
│   ├── sample_context.txt     # example description of the data
│   ├── sample_goal.txt        # example goal
│   └── make_sample.py         # generates the sample data
├── tests/                     # unit tests (no API key needed)
├── run.py                     # run the whole pipeline
├── check_api.py               # check the API key works
├── requirements.txt
├── pytest.ini
├── .env.example               # template for the API key (.env is never committed)
└── README.md
```