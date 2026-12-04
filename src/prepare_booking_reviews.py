"""Prepare an isolated research sample from Booking.com's published val.csv."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import pandas as pd

from src.data import clean_text_minimal, normalized_review_key
from src.partition_audit import PARTITIONS, preassigned_partitions

COUNTRY_HELD_OUT = "United Kingdom"
TARGET_PER_CLASS = {"train": 500, "validation": 120, "test": 160}
SEED = "42"
CONTACT = re.compile(
    r"https?://\S+|\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|\+?\d[\d ()-]{7,}\d",
    re.IGNORECASE,
)


def stable_rank(value):
    return hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest()


def prepare(source):
    columns = [
        "accommodation_type", "accommodation_country", "accommodation_id",
        "review_score", "review_positive", "review_negative",
    ]
    raw = pd.read_csv(source, usecols=columns, dtype={"accommodation_id": str})
    hotels = raw.loc[raw["accommodation_type"].eq("Hotel")].dropna(subset=columns)
    group_country = hotels.groupby("accommodation_id")["accommodation_country"].nunique()
    ambiguous_groups = set(group_country[group_country.gt(1)].index)
    eligible = Counter()
    candidates = []
    for row in hotels.itertuples(index=False):
        if row.accommodation_id in ambiguous_groups or 6 < row.review_score < 9:
            continue
        positive = clean_text_minimal(CONTACT.sub(" [redacted] ", row.review_positive))
        negative = clean_text_minimal(CONTACT.sub(" [redacted] ", row.review_negative))
        if any(len(text) < 12 or text.casefold().strip(".! ") in {
            "no positive", "no negative", "none", "nothing to mention"
        } for text in (positive, negative)):
            continue
        snippet_rank = stable_rank(f"{row.accommodation_id}:{positive}:{negative}")
        text = f"{positive} {negative}" if int(snippet_rank[-1], 16) % 2 else f"{negative} {positive}"
        label = int(row.review_score >= 9)
        if row.accommodation_country == COUNTRY_HELD_OUT:
            partition = "test"
        else:
            group_rank = int(stable_rank(row.accommodation_id)[:8], 16)
            partition = "validation" if group_rank % 5 == 0 else "train"
        eligible[f"{partition}/{label}"] += 1
        candidates.append((snippet_rank, partition, label, row.accommodation_id, text))

    selected = Counter()
    records = []
    seen_groups = set()
    for _, partition, label, group, text in sorted(candidates):
        if group in seen_groups or selected[partition, label] >= TARGET_PER_CLASS[partition]:
            continue
        selected[partition, label] += 1
        seen_groups.add(group)
        records.append({"text": text, "label": label, "split": partition, "group": group})
    result = pd.DataFrame(records)
    preassigned_partitions(result, [0, 1], lambda part: part["text"].map(normalized_review_key))
    receipt = {
        "publisher_rows": len(raw),
        "eligible_before_sampling": dict(eligible),
        "selected": {f"{name}/{label}": selected[name, label]
                     for name in PARTITIONS for label in (0, 1)},
        "test_country": COUNTRY_HELD_OUT,
        "max_reviews_per_accommodation": 1,
        "label_rule": {"negative": "score <= 6", "positive": "score >= 9"},
        "seed": SEED,
    }
    return result, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="Private, untracked output CSV")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output CSV.")
    rows, receipt = prepare(args.source)
    rows.to_csv(args.output, index=False, encoding="utf-8")
    for name,path in (("source_sha256", args.source), ("output_sha256", args.output)):
        with path.open("rb") as handle:
            receipt[name] = hashlib.file_digest(handle, "sha256").hexdigest()
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
