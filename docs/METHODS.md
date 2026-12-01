# Methods and design choices

This document explains how each step of WrangleAgent works, which methods it uses, and why those methods were chosen over the alternatives. The [README](../README.md) gives the overview; this is the detail behind it.

Every threshold mentioned here is a named constant at the top of its module, so it can be changed in one place.

## Contents

1. [Profiling](#1-profiling)
2. [Quality assessment](#2-quality-assessment)
3. [Semantic review](#3-semantic-review)
4. [Rule checking](#4-rule-checking)
5. [Standardisation](#5-standardisation)
6. [Typo detection](#6-typo-detection)
7. [Planner](#7-planner)
8. [Cleaning](#8-cleaning)
9. [Cross-cutting choices](#9-cross-cutting-choices)

---

## 1. Profiling

`profiler.py` describes the data without changing it. The output is a JSON summary, which is the only thing the model ever sees.

### 1.1 Column kinds

pandas only knows how a value is *stored*, not what it *is*: `"$797,089"` is stored as text but is a number. Each column is therefore given a **kind**, decided in this order:

| Order | Check | Kind |
|---|---|---|
| 1 | pandas stores numbers, and the ID evidence is strong or sequential | `potential_id` |
| 1 | pandas stores numbers | `numeric` |
| 2 | pandas stores dates | `datetime` |
| 3 | ≥ 90% of text values parse as numbers after removing `$ , %` and spaces | `numeric_as_text` |
| 3 | ≥ 90% of text values parse as dates | `datetime_as_text` |
| 4 | the unique ratio is high (see 1.2) | `potential_id` |
| 4 | ≤ 20 distinct normalised values, or each value repeats ≥ 5 times on average | `categorical` |
| 4 | each value repeats ≥ 2 times on average | `potential_categorical` |
| 4 | otherwise | `text` |

**Why this order.** Numbers and dates stored as text are checked before identifiers, because unique prices or unique dates would otherwise look like IDs.

**Why `potential_` kinds.** Some columns cannot be classified from statistics alone: a column of 300 agent names with 2.5 repeats each could be a category or free text. Python only flags these, with the evidence, and the model decides in step 3. Clear cases (`categorical`, `numeric`) are decided by Python alone, so the model is only asked about the uncertain ones.

**Why a 90% parse threshold.** A column of prices with a few `"call agent"` entries is still a price column; the unparseable values are counted later as validity problems instead of changing the kind of the whole column.

### 1.2 Identifier evidence

```json
"id_evidence": {"unique_ratio": 0.968, "id_like_type": true, "is_sequential": true, "strength": "weak"}
```

- **unique_ratio** = distinct values / non-missing values. `strong` at ≥ 0.98, `weak` at ≥ 0.60. The weak level exists because real ID columns often contain duplicates: duplicated records are exactly what an ID helps to find.
- **id_like_type**: integers or text. Continuous numbers such as price or weight are rarely IDs, even when every value is unique.
- **is_sequential**: integers that step by exactly 1 (1000, 1001, ...) are typical database keys.
- **Small columns** (≤ 20 values) never count as IDs on the unique ratio alone, since almost any small column is unique.

### 1.3 Categorical evidence

```json
"categorical_evidence": {"n_unique_raw": 412, "n_unique_normalised": 300, "avg_repeats": 33.3, "avg_length": 9.4, "avg_words": 1.1}
```

Values are counted after **normalisation** (lower case, punctuation removed, whitespace collapsed), so `"BRADDON"`, `"Braddon "` and `"braddon"` count as one category, not three. Without this, a messy category column would look like free text precisely because it is messy. Average length and word count help the model tell short labels from sentences.

### 1.4 Date order evidence

For dates stored as text, each value is classified by its first two parts:

| Value | Classification | Why |
|---|---|---|
| `13/02/2025` | day-first only | 13 cannot be a month |
| `02/13/2025` | month-first only | 13 cannot be a month |
| `03/04/2025` | ambiguous | both parts ≤ 12 |
| `2025-02-01` | year-first | a standard, unambiguous order |

This lets Python settle the order from the data whenever a single unambiguous date exists (see 5.2).

### 1.5 Single-column statistics

For numeric columns: mean, standard deviation, the five-number summary, skewness, and the number of **IQR outliers** (values outside Q1 − 1.5·IQR or Q3 + 1.5·IQR). The IQR rule is used instead of z-scores because it does not assume a normal distribution and is not distorted by the outliers it is trying to find. Skewness tells the planner whether a median or a mean is the better fill value.

### 1.6 Missing-value patterns

Inspired by the missing-data pattern table of `mice::md.pattern` in R, three summaries are produced:

1. **Patterns**: each combination of columns that are missing together, with its row count. Patterns covering less than 1% of rows are left out to keep the summary short.
2. **Co-missingness**: the correlation between the "is missing" indicators of two columns. A correlation ≥ 0.5 means the columns tend to be missing in the same rows, which suggests dropping those rows rather than filling each column separately.
3. **Missing by group**: for each column with missing values and each categorical column, the missing rate within each category, plus a **chi-square test of independence** between "is missing" and the category.

**Why a chi-square test.** A raw gap between missing rates is misleading for small groups: 1 missing value out of 3 rows is 33%. The test accounts for group sizes.

**Why a Bonferroni correction.** With several columns and several categories, many tests are run, and some small p-values will appear by chance. A result is reported as significant only if p < 0.05 / (number of tests).

**Why it matters.** The pattern decides how to fill (see 7). Values missing completely at random (MCAR) can be filled with an overall median; values missing more often in one category (consistent with MAR) should be filled within groups. Whether values are missing *because of their own value* (MNAR) cannot be tested from the data alone, which is one reason the description from the user matters.

### 1.7 Correlations

The measure depends on the column types:

| Pair | Measure | Range |
|---|---|---|
| numeric – numeric | **Spearman** (rank-based), with Pearson alongside | −1 to 1 |
| categorical – numeric | **correlation ratio η** (share of variance explained by the groups) | 0 to 1 |
| categorical – categorical | **Cramér's V** (based on chi-square) | 0 to 1 |

**Why Spearman first.** It is robust to outliers such as a land size of 99999. Pearson is reported alongside it, because a large gap between the two is itself a sign that outliers are distorting the linear relationship.

Numbers stored as text are parsed before correlating, so important columns such as price are not skipped. Identifiers are left out. Only pairs with a strength ≥ 0.5 are reported, at most 20, strongest first.

---

## 2. Quality assessment

`quality_assessment.py` scores the data on the standard data quality dimensions, per column and for the whole dataset. All scores are percentages.

### 2.1 Dimensions

| Dimension | Measured as | Measured? |
|---|---|---|
| Completeness | share of values that are not missing | ✅ |
| Uniqueness | dataset: share of rows that are not exact duplicates; ID columns: share of distinct values | ✅ |
| Validity | share of values that fit the column's type (pass 1), and its rules (pass 2) | ✅ |
| Consistency | share of values written in the dominant spelling or format | ✅ |
| Accuracy | whether values match the real world | ❌ needs reference data |
| Timeliness | whether values are up to date | ❌ needs to know when values were updated and what counts as current |

Accuracy and timeliness are listed in the report as *not measured* with the reason, rather than silently left out.

### 2.2 Consistency

- **Labels**: values are grouped by their normalised key. Within each group, the most common spelling counts as consistent and the others do not. Example: `"BRADDON"` × 47 and `"Braddon"` × 36 → 36 inconsistent values.
- **Formats** (numbers and dates stored as text): each value is reduced to its **shape**: every number becomes `9` and every run of letters becomes `A`. `"01/02/2025"` → `9/9/9`, `"2025-02-01"` → `9-9-9`. The share of the most common shape is the score. Numbers with separators (`$1,072,223`) are reduced to a single `9`, so values of different sizes have the same shape.

### 2.3 Two passes

Some quality checks need the model's judgement first, so scoring happens twice:

1. **Pass 1** (`assess_quality`): what Python can measure alone. Validity checks the type only.
2. **Pass 2** (`update_with_review`), after the semantic review:
   - validity becomes the **lower** of type validity and rule validity, so a land size of 99999 now counts as invalid;
   - `not_null` rules are left out of validity, because missing values are already counted by completeness and would otherwise be counted twice;
   - each confirmed ID column gets a uniqueness score.

### 2.4 Weighted dataset scores

Dataset-level validity and consistency are averages of the column scores **weighted by the number of non-missing values**, so a column with 10,000 values counts more than a column with 10. Example: validity 100 on 300 values and 50 on 100 values → 87.5, not 75.

---

## 3. Semantic review

`semantic_review.py` makes **one** Agentaus call that asks for every judgement that needs context:

| Section | Question |
|---|---|
| `id_columns` | Which `potential_id` columns really are identifiers? |
| `categorical_columns` | Which `potential_categorical` columns really are categories? |
| `rules` | What is a valid value in each column? (`between`, `allowed_values`, `not_null`) |
| `formats` | Day-first or month-first, when every date is ambiguous? `.` or `,` as the decimal separator? |
| `matching` | For each category column, which blocking and comparison method should be used to look for typos? |

**What the model receives.** The profile, the quality report, the user's description and goal. Never the raw rows.

**Official spellings.** The model is asked to write `allowed_values` in their official spelling (`"NSW"`, `"Braddon"`), because standardisation uses them as the target spelling (see 5.3).

**Validation, item by item.** The reply is parsed with pydantic. Each item of each section is validated on its own: an invalid item, or an item about a column that does not exist, is dropped and listed in `skipped`, while the valid items are kept. One malformed rule therefore does not discard the whole review. Only a reply with no JSON at all is treated as an error.

**Why one call, not five.** Fewer calls are faster and cheaper, and the model sees all columns together, which helps it reason about the dataset as a whole (e.g. which column is the target).

---

## 4. Rule checking

`rules.py` applies the model's rules to the real data. The model proposes; Python counts.

- `between` rules work on numbers stored as text too, by parsing them first.
- Each result has the number of values checked, the number of violations, a validity score and a few examples.
- **Too-strict rules.** If more than 20% of values break a rule, a warning is added: either the data is widely wrong, or the rule is. This catches a model that proposes an unrealistic range. In the sample data, `suburb allowed_values` gets this warning *before* standardisation, because 38% of values are spelling variants; after standardisation the violations drop to 0.

---

## 5. Standardisation

`standardise.py` is the first step that changes the data. It only makes fixes that are **certain** and right **whatever the goal**. Anything that requires a judgement is left to the typo step or the planner.

### 5.1 Numbers stored as text

Currency symbols, `%` and spaces are removed, then the thousands separator. The decimal separator comes from the semantic review: `.` by default, `,` for European-style numbers (`"1.234,56"` → 1234.56). Values that still cannot be parsed become missing, and are **counted** in the log, so the loss is visible.

### 5.2 Dates stored as text

The date order is chosen by `choose_dayfirst`, in this order of priority:

1. **The data**, when it can decide: any day-first-only date (e.g. `13/02/2025`) means the column is day-first.
2. If the column contains **both** day-first-only and month-first-only dates, it mixes formats and no single order is correct. The column is **left as text** and flagged `needs_review`, rather than parsed wrongly.
3. If every date is ambiguous: the model's choice from the review (based on the description or the context, e.g. Australian data).
4. Otherwise: day-first, recorded in the log as an assumption.

The basis of the decision is logged, e.g. `dayfirst=True (data: 184 date(s) can only be day-first)`.

### 5.3 Labels

Values are grouped by their normalised key, and every spelling in a group is replaced by **one** spelling:

1. the official spelling from the model's `allowed_values` rule, if there is one;
2. otherwise the **most common existing spelling** (trimmed of spaces), ties broken alphabetically so the result is the same on every run.

**Why never title-case.** A rule such as "use Title Case" invents spellings that never appeared in the data and are often wrong: `"NSW"` would become `"Nsw"`. Choosing an existing or official spelling avoids this.

**What is not changed here.** Values whose letters differ (`"Bradon"` vs `"Braddon"`) are in different groups and left alone. Whether they are typos is a judgement, made in step 6.

`potential_categorical` columns are only standardised once the model has confirmed them as categories.

---

## 6. Typo detection

`typos.py` runs a small **record-linkage pipeline on the distinct values of each category column**: blocking, comparison, classification, merging.

### 6.1 Blocking

Comparing every pair of distinct values costs n(n−1)/2 comparisons. Blocking groups values by a key and only compares values within the same group:

| Method | Key for `"braddon"` | Good for |
|---|---|---|
| `first_letter` | `b` | a simple default |
| `soundex` | `B635` | English names that sound alike |
| `metaphone` | `BRTN` | English names, more precise than Soundex |
| `none` | – | compare every pair |

The model chooses the method per column, but blocking is **only applied to columns with more than 2,000 distinct values**. Below that, every pair is compared, because the cost is small and blocking has a price: a typo in the first letter (`"Kraddon"`) falls into a different block and is missed.

### 6.2 Comparison

The model chooses the comparison method per column, because no single method suits every kind of value:

| Method | Similarity | Suited to |
|---|---|---|
| `jaro_winkler` | Jaro, with a bonus for a shared prefix | short names (people, places) |
| `jaro` | matching characters and transpositions | short names |
| `edit_distance` | 1 − Levenshtein distance / longer length | longer strings with occasional typos |
| `bag_distance` | 1 − difference of character multisets / longer length | a fast approximation of edit distance |
| `dice` | 2·\|shared bigrams\| / (\|A\| + \|B\|) | multi-word values where word order may vary |
| `jaccard` | \|shared bigrams\| / \|all bigrams\| | multi-word values where word order may vary |
| `exact_only` | – | codes, where one character means a different value (`AB123` vs `AB124`) |

Worked example (bigrams): `"peter"` → {pe, et, te, er}, `"pete"` → {pe, et, te}. Jaccard = 3/4 = 0.75, Dice = 6/7 = 0.857.

Each method has its own scale, so each has its own threshold for a pair to become a candidate:

| jaro_winkler | jaro | edit_distance | bag_distance | dice | jaccard |
|---|---|---|---|---|---|
| 0.90 | 0.85 | 0.80 | 0.80 | 0.75 | 0.60 |

These are starting values, not yet tuned on labelled data (see Limitations in the README).

### 6.3 Candidates

- **Direction**: a candidate always points from the value *less likely to be correct* to the one *more likely to be correct*: from a value outside the allowed list to one inside it, or otherwise from a rarer value to a more common one. Typos are usually rare.
- **One candidate per value**: each value points to its single most similar target above the threshold. This prevents conflicting merges.
- **Short prompts**: at most 30 candidates per column, most similar first.

### 6.4 Classification by the model

Similarity alone cannot tell a typo from a different real value: `"Kingstown"` and `"Kingston"` are very similar, but both can be real places. The candidates (with their counts and similarity) are sent to Agentaus in one call, and the model decides for each pair: merge or keep, with a reason.

**Safety**: a merge is accepted only if it goes into **exactly the value that was offered**. The model cannot invent a new spelling or redirect a value elsewhere.

### 6.5 Merging

Accepted merges are applied by Python. **Chains** are followed (`A → B` and `B → C` becomes `A → C`), and **cycles** (`A → B`, `B → A`), which can only come from contradictory decisions, are refused and flagged `needs_review`.

Without AI (`--no-ai`), candidates are only reported and nothing is merged.

---

## 7. Planner

`planner.py` asks Agentaus to choose the goal-dependent cleaning steps: how to handle duplicates, outliers and missing values.

**What the model receives**: the profile of the *standardised* data, the rules still broken, the description and the goal.

**What it can choose**: only tools from a fixed toolbox, each with a reason:

| Problem | Tools |
|---|---|
| Duplicates | `drop_duplicates` (optionally by ID), `keep_latest` (newest record per ID) |
| Outliers / rule violations | `outliers_to_missing`, `drop_outlier_rows`, `cap_outliers`, or no step |
| Missing values | `drop_missing_rows`, `fill_median`, `fill_mean`, `fill_mode`, `fill_group_median` |

**Guidelines given to the model**, and why:

- **Use the evidence.** If missingness depends significantly on a category, or a category strongly explains the column (η), fill within that group; if columns are missing together, consider dropping those rows. The model must cite the evidence in its reason, e.g. *"no significant dependence on suburb or property_type (p > 0.65)"*.
- **Never fill the target.** If the goal names a column to predict, missing values in it are dropped, not filled: a filled target would teach the model values that were invented.
- **Outliers before filling**, so that a placeholder such as 99999 does not distort the median used to fill.
- **Follow the description and goal**: e.g. keep duplicates when the goal is fraud detection.

**Why the model does not write code.** A plan of named tools can be validated, logged and reproduced; arbitrary code generated by the model could not be checked safely.

Without AI, `default_plan` builds a simple goal-agnostic plan: drop exact duplicates, turn range-rule violations into missing values, fill numbers with the median and categories with the mode.

---

## 8. Cleaning

`cleaning.py` executes the plan.

- **Safe order**: steps are sorted by stage (duplicates → outliers → missing values), whatever order the model wrote them in. The sort is stable, so the model's order is kept within a stage.
- **Checks before running**: a step is skipped, with the reason logged, if its column does not exist, if a numeric tool is applied to a non-numeric column, or if required arguments are missing. A bad step never stops the pipeline.
- **IDs are never modified**: steps on identifier columns are removed from the plan.
- **Outlier ranges**: the planner's range (usually from a validation rule) is used; any side not given falls back to the IQR fence.
- **Group filling**: groups with no known values fall back to the overall median.

The data is scored again after cleaning (`quality_final`), with the same rules and IDs as before, so the before / after comparison is fair.

---

## 9. Cross-cutting choices

| Choice | Reason |
|---|---|
| The model never sees raw rows | Privacy, and short prompts that do not grow with the data |
| Python measures, the model interprets | Numbers in the report are reproducible; the model is only used where context is needed |
| The model picks from fixed options | Its choices can be validated; it cannot invent columns, tools, methods or merge targets |
| Certain fixes before judgement calls | Standardisation is safe to apply for any goal; goal-dependent steps come later, on cleaner data |
| Replies are validated item by item | One bad item does not discard a useful reply |
| Every change is logged | The user can check, and disagree with, every decision |
| `standardised.csv` is saved separately | The user can re-clean for a different goal without redoing the certain fixes |
| AI calls are passed in as a function (`ask`) | Tests use fake replies, so they run without an API key and test broken replies too |