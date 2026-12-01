# WrangleAgent

An automated data-cleaning pipeline for simple tabular data, using the Agentaus API for the decisions that need context.

You give it a messy CSV file, a plain-text description of the data, and a plain-text description of what you want to use the data for. It cleans the data and tells you exactly what it changed and why.

For how each step works in detail (statistics, string similarity, thresholds), see [docs/METHODS.md](docs/METHODS.md).

## What kind of data it works with

WrangleAgent is built for **basic, single-table data**:

- ✅ One CSV file, one row per record (e.g. one listing, one customer, one transaction)
- ✅ Numbers, dates, categories and short text, including messy versions of these
  (`"$797,089"`, `"13/02/2025"`, `"BRADDON"`, `"Bradon"`)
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
│   what the data is   │                     │   data after certain fixes   │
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
| `outputs/standardised.csv` | The data after the certain, goal-independent fixes only (numbers, dates, spellings, typos), before any filling or dropping |
| `outputs/report.json` | The profile, quality scores at every stage, the model's decisions, every change made and the reason for it |

The run also prints a readable summary. An excerpt from a real run:

```
  ID? listing_id: True (repeated values mark the same listing scraped on two days)
  Category? suburb: True (short suburb names that repeat heavily)
  Typo matching suburb: jaro_winkler, blocking first_letter (short Canberra place names)
  Typo matching property_type: exact_only, blocking none (a closed set of three labels)
Standardising formats and labels...
  listed_date: parse_datetime, dayfirst=True (data: 184 date(s) can only be day-first)
  suburb: 'BRADDON' -> 'Braddon' (official spelling)
  suburb: 'Kingston.' -> 'Kingston' (official spelling)
Rule violations before -> after standardising and typo fixes:
  suburb allowed_values: 117 -> 0
Asking Agentaus to plan the cleaning for: I want to train a regression model that predicts ...
  drop_duplicates: Remove scraper re-captures so duplicates do not get extra weight in training.
  outliers_to_missing land_size_m2: Treat the 99999 placeholder as an unknown land size.
  fill_median bedrooms: No significant dependence on suburb or property_type (p > 0.65).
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

Add `--no-ai` to run without calling the API: possible typos are only reported, and a simple default plan is used.

## Why use AI at all?

Much of data cleaning is mechanical and plain code does it well. But some decisions depend on what the data *means* and what it is *for*:

- Is a column of unique values an ID (`email`) or just a varied measurement (`salary`)?
- Is a column of repeated names a category (`suburb`) or free text?
- Is `Bradon` a typo of `Braddon`, or is `Kingstown` a different place from `Kingston`?
- Is `99999` a real land size, or a placeholder?
- Should duplicate listings be removed (they bias a price model) or kept (they may be the fraud you are looking for)?

WrangleAgent lets Python do everything that can be measured, and asks Agentaus only these questions.

## Design principles

- **Python measures, AI interprets.** Python computes types, missing rates, duplicates, outliers, correlations and string similarity. Agentaus makes the judgements that need context.
- **The model never sees raw rows.** It only receives a summary of each column, so data stays private and prompts stay small.
- **The model chooses, Python executes.** Agentaus picks from fixed options (cleaning tools, similarity methods, values it was offered). Every change to the data is made by code.
- **Certain fixes first, judgement later.** Python only changes data on its own when the fix is certain. Anything that could go either way is decided by the model, or left for the user to review.
- **Never trust the model blindly.** Every reply is validated item by item: unknown columns, tools and values are rejected and listed, and ID columns are never modified.
- **Everything is logged**, so you can see what changed, how much, and why.

## How it works

```mermaid
flowchart TD
    A[/"data.csv + context.txt + goal.txt"/] --> B["1. Profiling<br/>profiler.py"]
    B --> C["2. Quality assessment, pass 1<br/>quality_assessment.py"]
    C --> D{{"3. Semantic review<br/>semantic_review.py<br/>(Agentaus)"}}
    D -->|"IDs, categories, rules,<br/>formats, matching methods"| E["4. Rule checking + quality pass 2<br/>rules.py"]
    E --> F["5. Standardisation<br/>standardise.py"]
    F --> G["6. Typo detection<br/>typos.py"]
    G <-.->|"candidate pairs:<br/>merge or keep?"| G2{{"Agentaus"}}
    G --> H{{"7. Planner<br/>planner.py<br/>(Agentaus)"}}
    H -->|"cleaning steps + reasons"| I["8. Cleaning<br/>cleaning.py"]
    I --> J[/"cleaned.csv + report.json"/]

    classDef ai fill:#fde7c8,stroke:#d08a2c,color:#000
    class D,G2,H ai
```

Orange steps call Agentaus; all other steps are plain Python. The data is scored again after steps 6 and 8, so every change can be compared before and after.

| Step | In one sentence |
|---|---|
| 1. Profiling | Works out what each column really contains (numbers or dates stored as text, possible IDs, possible categories) and measures missing patterns and correlations |
| 2. Quality, pass 1 | Scores completeness, uniqueness, validity (type) and consistency, per column and for the dataset |
| 3. Semantic review | Agentaus confirms IDs and categories, proposes validation rules, settles ambiguous formats and chooses how to look for typos in each category column |
| 4. Rules + quality, pass 2 | Counts the values that break each rule, warns if a rule looks too strict, and rescores validity and ID uniqueness |
| 5. Standardisation | Certain fixes only: text to numbers and dates, one spelling per category, never an invented spelling |
| 6. Typo detection | Python finds similar values with the chosen similarity method; Agentaus decides which pairs are typos |
| 7. Planner | Agentaus chooses how to handle duplicates, outliers and missing values for *your* goal, citing the profile's evidence |
| 8. Cleaning | Applies the plan in a safe order: duplicates → outliers → missing values |

## Examples of the AI-dependent decisions

### Same data, different goal, different plan

| | Goal: *predict house price* | Goal: *detect fraudulent listings* |
|---|---|---|
| Duplicate listings | removed (310 → 300 rows): they would be over-weighted in training | **kept**: repeated listings may be what needs investigating |
| `land_size_m2 = 99999` | set to missing, then filled with the median | set to missing, then filled with the median per property type |
| Missing `bedrooms` | filled with the median | filled with the median |

### Spelling variants and typos

| Case | Example | Handled by | What happens |
|---|---|---|---|
| Same letters, different case, spaces or punctuation | `BRADDON`, `belconnen `, `Kingston.` | standardise (Python) | unified to the official spelling, or the most common existing one |
| Different letters, very similar, rare | `Bradon` (2 rows) vs `Braddon` (86) | typos (Python finds, Agentaus decides) | merged as a typo |
| Different letters, very similar, but a real value | `Kingstown` vs `Kingston` | typos (Python finds, Agentaus decides) | kept |
| Codes, where one character matters | `AB123` vs `AB124` | Agentaus chooses `exact_only` | never compared, never merged |

### ID and category columns

Python only flags columns as *possible* IDs or categories with the evidence; Agentaus decides using the column name, the values and the description:

```json
"id_evidence": {"unique_ratio": 0.968, "id_like_type": true, "is_sequential": true, "strength": "weak"}
"categorical_evidence": {"n_unique_normalised": 120, "avg_repeats": 2.5, "avg_length": 8.1, "avg_words": 2.0}
```

## Code structure

Each box is a file; `+` marks the main functions, `-` the helpers.

```mermaid
classDiagram
    direction LR

    class run {
        +main()
        +score(data, id_columns, rules)
    }
    class context {
        +load_text(path, fallback) str
    }
    class profiler {
        +profile_dataframe(df) dict
        -_infer_kind(s) str
        -_id_evidence(s) dict
        -_categorical_evidence(s) dict
        -_date_order_evidence(s) dict
        -_missing_patterns(df, columns) dict
        -_correlations(df, columns) list
        -_normalise_label(value) str
    }
    class quality_assessment {
        +assess_quality(df, profile) dict
        +update_with_review(df, quality, id_columns, rule_results) dict
        -_label_consistency(s) tuple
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
        IdDecision, CategoricalDecision, Rule
        ColumnFormat, Matching, Review
    }
    class rules {
        +check_rules(df, rules) list
    }
    class standardise {
        +standardise_dataframe(df, profile, review) tuple
        +standardise_labels(s, allowed) tuple
        +choose_dayfirst(evidence, model_choice) tuple
        +label_columns(profile, review) list
    }
    class typos {
        +fix_typos(df, columns, review, description, ask) tuple
        +find_candidates(s, matching, allowed) list
        +decide_merges(candidates, description, ask) tuple
        +resolve_chains(merges) tuple
    }
    class planner {
        +make_plan(profile, rule_results, description, goal) Plan
        +default_plan(profile, rule_results) Plan
    }
    class cleaning {
        +apply_steps(df, steps) tuple
        Step, TOOLBOX
    }

    run --> context
    run --> profiler
    run --> quality_assessment
    run --> semantic_review
    run --> rules
    run --> standardise
    run --> typos
    run --> planner
    run --> cleaning
    quality_assessment --> profiler : reuses parse rates, labels
    standardise --> profiler : date order, labels
    typos --> profiler : labels
    semantic_review --> agentaus_client
    typos --> agentaus_client : merge decisions
    planner --> agentaus_client
    rules --> semantic_review : Rule
    planner --> cleaning : Step
```

## Tests

```bash
python -m pytest -v
```

All tests run without an API key: the AI steps are tested with fake model replies, including broken replies, made-up columns, tools and merge targets, and steps that cannot run.

## Limitations and next steps

- **Basic data only:** one table, no joins, no long free text (see above).
- **Exact duplicates only:** near-duplicate records are not yet detected (planned: record linkage on whole rows).
- **Disguised missing values** such as `"-"`, `"?"` or `"unknown"` are treated as real values unless the description mentions them (planned: Python proposes candidates, Agentaus confirms).
- **Leading zeros** in codes such as postcode `0200` are lost when the CSV is read.
- **Integer columns** can be filled with non-integer values (e.g. 2.5 bedrooms) by mean or group-median filling.
- **Rules check one column at a time:** cross-column rules (e.g. a sale date before the listing date) are not yet supported.
- **Accuracy and timeliness are not scored:** they need reference data or knowledge of when values were last updated.
- **Model replies vary between runs**, so rules and plans can differ slightly each time.
- **Similarity thresholds are fixed defaults**, not yet tuned on labelled examples.
- **Tested mainly on the sample dataset**, which was generated with known problems.

## Project structure

```
wrangle-agent/
├── wrangle_agent/
│   ├── context.py             # reads context.txt and goal.txt
│   ├── profiler.py            # what each column contains, missing patterns, correlations
│   ├── quality_assessment.py  # quality scores (two passes)
│   ├── agentaus_client.py     # the one place that calls the Agentaus API
│   ├── semantic_review.py     # Agentaus: IDs, categories, rules, formats, matching methods
│   ├── rules.py               # rule checking
│   ├── standardise.py         # certain format and spelling fixes
│   ├── typos.py               # typo detection (similarity + Agentaus decisions)
│   ├── planner.py             # Agentaus: cleaning plan for the goal
│   └── cleaning.py            # cleaning tools
├── data/
│   ├── sample_housing.csv     # messy sample data
│   ├── sample_context.txt     # example description of the data
│   ├── sample_goal.txt        # example goal
│   └── make_sample.py         # generates the sample data
├── docs/
│   └── METHODS.md             # how each step works in detail
├── tests/                     # unit tests (no API key needed)
├── run.py                     # run the whole pipeline
├── check_api.py               # check the API key works
├── requirements.txt
├── pytest.ini
├── .env.example               # template for the API key (.env is never committed)
└── README.md
```