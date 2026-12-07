"""Create weak labels and a table I can review before classification.

The unit of analysis is one occurrence of 'home', not one diary entry.
origin_family: an established household, community, or place of origin.
residence: a dwelling or current accommodation, including someone else's.
exclude: a use outside this two-category task, not a third training category.

These rules propose labels; they do not establish the meaning of a passage.
I can override a suggestion in manual_label with origin_family, residence,
exclude, or unsure. Leaving manual_label blank keeps the weak suggestion.
"""

import csv
import json
import re
from collections import Counter
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
INPUT_PATH = DATA_DIR / "home_occurrences.json"
OUTPUT_PATH = DATA_DIR / "home_classification_labels.csv"
CONTEXT_WORDS = 20
RANDOM_STATE = 42
TEST_SIZE = 0.25

# Each rule is applied to a window around the selected occurrence.
# TARGETHOME marks this occurrence; other instances of 'home' stay unchanged.
ORIGIN_RULES = {
    "back home": r"\bback\s+[\"'‘“]?targethome\b",
    "news or communication from home": (
        r"\b(?:news|letters?|mail|money|packages?|word)\s+(?:from|of)\s+targethome\b"
        r"|\bhearing\s+from\s+targethome\b"
    ),
    "sending or writing home": (
        r"\b(?:mail(?:ed|ing)?|send(?:ing)?|sent|ship(?:ped|ping)?|"
        r"write|writing|wrote|written)\b(?:\W+\w+){0,8}\W+targethome\b"
    ),
    "family or St. Louis nearby": (
        r"\b(?:mom|morton|carolyn|family|folks)\b|\bst\.?\s+(?:louis|louie)\b"
    ),
    "anticipated return home": (
        r"\b(?:when|after|until|once)\s+(?:i|we)\s+"
        r"(?:get|return|come)\s+targethome\b"
    ),
    "trip or passage home": (
        r"\b(?:trip|passage|travel\s+orders)\s+(?:back\s+)?targethome\b"
    ),
    "home of record or home town": r"\btargethome\s+(?:of\s+record|towns?)\b",
}

RESIDENCE_RULES = {
    "home described as a dwelling": (
        r"\b(?:a|an|the|private|summer|new)\s+targethome\b"
    ),
    "possessive home": r"[’']s\s+targethome\b",
    "explicit Pusan reference": r"\btargethome\W+(?:pusan|[–—-]\s*pusan)\b",
    "accommodation nearby": (
        r"\b(?:room|hotel|pension|hostel|quarters|barracks|hut|accommodations?)\b"
    ),
    "staying home": r"\bstay(?:ed|ing)?\s+targethome\b",
    "local return wording": (
        r"\b(?:came|went|headed|coming|started\s+for)\s+targethome\b"
        r"|\bon\s+(?:the|my)\s+way\s+targethome\b"
    ),
    "in or at a residence": r"\b(?:in|at)\s+(?:the\s+)?targethome\b",
    "late-night return": (
        r"\b(?:get|got)\s+targethome\s+(?:until\s+)?"
        r"(?:after|around)\s+(?:\d|midnight)"
    ),
}

# These are narrow, target-specific rules, not a catch-all negative class.
EXCLUDE_RULES = {
    "sports expression": r"\btargethome\s+(?:run|team)\b",
    "company name": r"\btargethome\s+life\s+insurance\b",
    "political or geographic compound": r"\btargethome\s+(?:rule|islands)\b",
    "institutional security metaphor": r"\btargethome\s+and\s+security\b",
}

MANUAL_VALUES = {"", "origin_family", "residence", "exclude", "unsure"}


def make_context(occ):
    text = occ["paragraph"]
    start, end = occ["start_char"], occ["end_char"]
    if text[start:end].lower() != "home":
        raise ValueError(f"Invalid target position for occurrence {occ['occurrence_id']}")
    before = " ".join(text[:start].split()[-CONTEXT_WORDS:])
    after = " ".join(text[end:].split()[:CONTEXT_WORDS])
    model_text = f"{before} TARGETHOME {after}".strip()
    display_text = f"{before} [{text[start:end]}] {after}".strip()
    paragraph = text[:start] + "[" + text[start:end] + "]" + text[end:]
    return model_text, display_text, paragraph


def get_weak_label(model_text):
    excluded = [name for name, pattern in EXCLUDE_RULES.items()
                if re.search(pattern, model_text, re.IGNORECASE)]
    if excluded:
        return "exclude", "; ".join(excluded)

    origin = [name for name, pattern in ORIGIN_RULES.items()
              if re.search(pattern, model_text, re.IGNORECASE)]
    residence = [name for name, pattern in RESIDENCE_RULES.items()
                 if re.search(pattern, model_text, re.IGNORECASE)]
    if origin and residence:
        return "", "CONFLICT: " + "; ".join(origin + residence)
    if origin:
        return "origin_family", "; ".join(origin)
    if residence:
        return "residence", "; ".join(residence)
    return "", "No rule matched; review manually or leave unlabeled."


def main():
    with INPUT_PATH.open(encoding="utf-8") as f:
        occurrences = json.load(f)

    # Keep the test entry IDs fixed even when I add or correct labels later.
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    _, test_indices = next(splitter.split(
        occurrences, groups=[o["text_id"] for o in occurrences]
    ))
    test_indices = set(test_indices)

    # Rerunning this script preserves my manual labels and notes.
    previous = {}
    if OUTPUT_PATH.exists():
        with OUTPUT_PATH.open(encoding="utf-8-sig", newline="") as f:
            previous = {int(r["occurrence_id"]): r for r in csv.DictReader(f)}

    rows = []
    for i, occ in enumerate(occurrences):
        model_text, display_text, paragraph = make_context(occ)
        weak_label, reason = get_weak_label(model_text)
        old = previous.get(occ["occurrence_id"], {})
        manual_label = old.get("manual_label", "").strip().lower()
        if manual_label not in MANUAL_VALUES:
            raise ValueError(f"Unrecognized manual_label for occurrence {occ['occurrence_id']}")
        rows.append({
            "occurrence_id": occ["occurrence_id"],
            "text_id": occ["text_id"],
            "date": occ["date"],
            "paragraph_number": occ["paragraph_number"],
            "split": "test" if i in test_indices else "train",
            "context": display_text,
            "full_paragraph": paragraph,
            "weak_label": weak_label,
            "weak_rule": reason,
            "manual_label": manual_label,
            "notes": old.get("notes", ""),
            "model_text": model_text,
        })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    counts = Counter(r["manual_label"] or r["weak_label"] or "unlabeled" for r in rows)
    print(f"Saved {len(rows)} occurrences to {OUTPUT_PATH}")
    print("Current labels (manual overrides weak):", dict(counts))
    print("The classifier requires at least 25 origin_family and 25 residence labels.")
    print("Weak labels are provisional. Review the highlighted occurrence, not its cluster.")
    print("To manually verify a suggestion, enter its label in manual_label.")
    print("Use unsure to withhold a weak label, or exclude for an out-of-scope use.")
    print("Keep the split column unchanged; review test labels before examining predictions.")


if __name__ == "__main__":
    main()
