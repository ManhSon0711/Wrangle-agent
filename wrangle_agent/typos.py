"""Step 6 — Typo detection, a small record-linkage pipeline on the values of a column.

1. Blocking:       group similar-looking values so that not every pair is compared
                   (only for columns with very many distinct values)
2. Comparison:     score each pair with the string similarity chosen by the model
                   for that column (Jaro-Winkler for short names, edit distance,
                   q-gram Jaccard / Dice, bag distance, or exact only for codes)
3. Classification: the model decides, for every candidate pair, whether it is a
                   typo or a genuinely different value. Many close variants are
                   valid (two real suburbs can be spelled almost the same), so this
                   is a judgement, not a threshold
4. Merging:        Python applies the accepted merges, following chains
                   (A -> B -> C becomes A -> C) and refusing cycles

Python measures, AI interprets: Python only proposes candidates and never
merges on its own. Without AI, candidates are reported for review, unchanged.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Callable

import jellyfish
import pandas as pd
from pydantic import BaseModel, ValidationError
from rapidfuzz.distance import Jaro, JaroWinkler, Levenshtein

from wrangle_agent.profiler import _normalise_label
from wrangle_agent.semantic_review import Matching, _extract_json

BLOCKING_MIN_UNIQUE = 2000        # below this many distinct values, compare every pair
MAX_CANDIDATES_PER_COLUMN = 30    # keep the prompt short: the most similar pairs first

# minimum similarity for a pair to become a candidate, per comparison method;
# each method has its own scale, so one threshold for all would not mean the same
THRESHOLDS = {
    "jaro_winkler": 0.90,
    "jaro": 0.85,
    "edit_distance": 0.80,
    "bag_distance": 0.80,
    "dice": 0.75,
    "jaccard": 0.60,
}


def _bigrams(value: str) -> set[str]:
    return {value[i:i + 2] for i in range(len(value) - 1)} or {value}


def _jaccard(a: str, b: str) -> float:
    """Q-gram (bigram) Jaccard: |shared| / |all|. "peter" vs "pete" -> 3/4 = 0.75"""
    qa, qb = _bigrams(a), _bigrams(b)
    return len(qa & qb) / len(qa | qb)


def _dice(a: str, b: str) -> float:
    """Q-gram (bigram) Dice: 2 * |shared| / (|A| + |B|). "peter" vs "pete" -> 6/7 = 0.857"""
    qa, qb = _bigrams(a), _bigrams(b)
    return 2 * len(qa & qb) / (len(qa) + len(qb))


def _bag(a: str, b: str) -> float:
    """Bag distance as a similarity: 1 - max(|x - y|, |y - x|) / max(len), x, y = bags of characters"""
    x, y = Counter(a), Counter(b)
    distance = max(sum((x - y).values()), sum((y - x).values()))
    return 1 - distance / max(len(a), len(b), 1)


SIMILARITY: dict[str, Callable[[str, str], float]] = {
    "jaro_winkler": JaroWinkler.similarity,
    "jaro": Jaro.similarity,
    "edit_distance": Levenshtein.normalized_similarity,   # 1 - edits / max(len)
    "bag_distance": _bag,
    "dice": _dice,
    "jaccard": _jaccard,
}


def _block_key(key: str, blocking: str) -> str:
    """
    - Input: a normalised value and a blocking method
    - Output: its blocking key; only values with the same key are compared
    - Goal: cut the number of pairs for very large columns. The price is that a typo
      in the first letter ("Kraddon" vs "Braddon") can fall into a different block
    - Example: "braddon" -> first_letter "b", soundex "B635", metaphone "BRTN"
    """
    if blocking == "first_letter":
        return key[:1]
    if blocking == "soundex":
        return jellyfish.soundex(key) if key else ""
    if blocking == "metaphone":
        return jellyfish.metaphone(key) if key else ""
    return ""


def find_candidates(s: pd.Series, matching: Matching | None = None,
                    allowed: list[str] | None = None) -> list[dict]:
    """
    - Input: a category column (already standardised), the model's matching choice
      for it (default: no blocking, Jaro-Winkler), and its allowed values if any
    - Output: candidate pairs, each pointing a value towards the single most similar
      value that is more likely correct, with similarity and counts, best first
    - Goal: propose possible typos for the model to judge. Each value gets at most one
      candidate (so no conflicts), and the direction is always from rare to common, or
      from a value outside the allowed list to one inside it
    - Example: Bradon x2, Braddon x86 -> [{"value": "Bradon", "count": 2,
      "closest": "Braddon", "closest_count": 86, "similarity": 0.971, ...}]
    """
    matching = matching or Matching(column=str(s.name))
    if matching.comparison == "exact_only":
        return []
    similarity, threshold = SIMILARITY[matching.comparison], THRESHOLDS[matching.comparison]

    counts = s.dropna().astype(str).value_counts()
    values = {}                                    # normalised key -> (spelling, count)
    for raw, n in counts.items():
        key = _normalise_label(raw)
        spelling, total = values.get(key, (raw, 0))
        values[key] = (spelling, total + int(n))
    allowed_keys = {_normalise_label(v) for v in (allowed or [])}

    blocking = matching.blocking if len(values) > BLOCKING_MIN_UNIQUE else "none"
    blocks: dict[str, list[str]] = {}
    for key in values:
        blocks.setdefault(_block_key(key, blocking), []).append(key)

    def more_likely_correct(target: str, value: str) -> bool:
        if allowed_keys:
            return target in allowed_keys and value not in allowed_keys
        (_, n_target), (_, n_value) = values[target], values[value]
        return n_target > n_value or (n_target == n_value and target < value)

    candidates = []
    for members in blocks.values():
        for value in members:
            best, best_score = None, threshold
            for target in members:
                if target == value or not more_likely_correct(target, value):
                    continue
                score = similarity(value, target)
                if score >= best_score:
                    best, best_score = target, score
            if best is not None:
                candidates.append({
                    "column": str(s.name), "value": values[value][0], "count": values[value][1],
                    "closest": values[best][0], "closest_count": values[best][1],
                    "similarity": round(best_score, 3), "comparison": matching.comparison,
                    "blocking": blocking,
                })
    candidates.sort(key=lambda c: c["similarity"], reverse=True)
    return candidates[:MAX_CANDIDATES_PER_COLUMN]


class MergeDecision(BaseModel):
    column: str
    value: str
    merge_into: str | None    # the offered value, or None to keep the value as it is
    reason: str


MERGE_SYSTEM_PROMPT = """You are a careful data quality expert.
You receive pairs of label values from a dataset: a value and the most similar value
that is more common (or officially allowed), with their counts and similarity.
For each pair, decide whether the value is a typo or variant of the other (merge it)
or a genuinely different value (keep it). Many close spellings are real, different
values: two real places or two real people can have nearly the same name. Use the
counts (typos are usually rare), real-world knowledge, and the dataset description.

Return ONLY a JSON object, no other text:
{"decisions": [{"column": str, "value": str, "merge_into": str or null, "reason": str}]}
"merge_into" must be exactly the "closest" value offered, or null to keep the value.
Keep each reason to one short sentence.
"""


def decide_merges(candidates: list[dict], description: str,
                  ask: Callable[[str, str], str]) -> tuple[dict, list[dict]]:
    """
    - Input: candidate pairs from all columns, the dataset description, and the function
      that calls the model
    - Output: ({(column, value): target} for accepted merges, the model's decisions)
    - Goal: one Agentaus call for every candidate. A decision is accepted only if it
      merges into the value that was offered; anything else keeps the value unchanged
    - Example: [{"column": "suburb", "value": "Kingstown", "closest": "Kingston", ...}]
      -> ({}, [...]) if the model says Kingstown is a different place
    """
    if not candidates:
        return {}, []
    user = f"Dataset description: {description}\n\nPairs:\n{json.dumps(candidates)}"
    try:
        data = _extract_json(ask(MERGE_SYSTEM_PROMPT, user))
    except ValueError:
        return {}, []   # if the reply cannot be used, change nothing
    if not isinstance(data, dict):
        return {}, []

    offered = {(c["column"], c["value"]): c["closest"] for c in candidates}
    accepted, decisions = {}, []
    for item in data.get("decisions") or []:
        try:
            d = MergeDecision.model_validate(item)
        except ValidationError:
            continue
        decisions.append(d.model_dump())
        if d.merge_into is not None and offered.get((d.column, d.value)) == d.merge_into:
            accepted[(d.column, d.value)] = d.merge_into
    return accepted, decisions


def resolve_chains(merges: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """
    - Input: accepted merges for one column, {value: target}
    - Output: ({value: final target}, values skipped because they form a cycle)
    - Goal: follow chains so every value points at its final spelling, and refuse
      cycles, which can only come from contradictory decisions
    - Example: {"Braddonn": "Bradon", "Bradon": "Braddon"}
      -> {"Braddonn": "Braddon", "Bradon": "Braddon"}
    """
    final, cycles = {}, []
    for start in merges:
        seen, current = {start}, merges[start]
        while current in merges:
            if current in seen:
                cycles.append(start)
                break
            seen.add(current)
            current = merges[current]
        else:
            final[start] = current
    return final, cycles


def fix_typos(
    df: pd.DataFrame,
    columns: list[str],
    review=None,
    description: str = "",
    ask: Callable[[str, str], str] | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """
    - Input: the standardised dataset, the category columns, the model's review (for
      matching methods and allowed values), the description, and the function that
      calls the model (None to only report candidates)
    - Output: (the dataset with accepted typos merged, a log)
    - Goal: run the whole typo pipeline over all category columns with one model call
    - Example: fix_typos(clean, ["suburb"], review, "Canberra housing", ask_agentaus)
      -> "Bradon" merged into "Braddon"; "Kingstown" kept if the model says it is real
    """
    candidates = []
    for name in columns:
        matching = review.matching_for(name) if review else None
        allowed = review.allowed_values(name) if review else None
        candidates += find_candidates(df[name], matching, allowed)

    if ask is None:
        return df, [{"action": "needs_review", **c} for c in candidates]

    accepted, decisions = decide_merges(candidates, description, ask)
    out, log = df.copy(), []
    by_reason = {(d["column"], d["value"]): d["reason"] for d in decisions}
    for name in columns:
        merges = {v: t for (c, v), t in accepted.items() if c == name}
        final, cycles = resolve_chains(merges)
        out[name] = out[name].replace(final)
        for value, target in final.items():
            log.append({"column": name, "action": "merge_typo", "from": value, "to": target,
                        "reason": by_reason.get((name, value), "")})
        for value in cycles:
            log.append({"column": name, "action": "needs_review", "value": value,
                        "problem": "contradictory merge decisions (cycle)"})
    for c in candidates:
        if (c["column"], c["value"]) not in accepted:
            log.append({"action": "kept", **c, "reason": by_reason.get((c["column"], c["value"]), "")})
    return out, log