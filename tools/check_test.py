"""Read-only structural checks for the manually labeled Option C test CSV."""
import csv
import hashlib
import re
import sys
import unicodedata
from collections import Counter
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

LABELS = {"wrong_item", "quality_issue", "delivery_service", "product_feedback"}
LANGUAGES = {"kk", "ru", "mixed"}
FIELDS = {"id", "text", "language", "label", "source", "review_date"}


def check(path):
    errors = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or []) != FIELDS or len(reader.fieldnames) != len(FIELDS):
            raise SystemExit("Expected exactly these columns: " + ", ".join(sorted(FIELDS)))
        rows = list(reader)
    if len(rows) < 100:
        errors.append("Need at least 100 reviews.")
    ids, texts = set(), set()
    languages, labels = Counter(), Counter()
    for n, row in enumerate(rows, 2):
        if None in row or any(not (row[k] or "").strip() for k in FIELDS):
            errors.append(f"Row {n}: empty or malformed fields.")
            continue
        key = row["id"].strip()
        text = unicodedata.normalize("NFKC", row["text"]).casefold()
        norm = re.sub(r"[\W_]+", " ", text).strip()
        if key in ids or not norm or norm in texts:
            errors.append(f"Row {n}: duplicate id, duplicate or empty normalized text.")
        ids.add(key)
        texts.add(norm)
        if row["language"] not in LANGUAGES or row["label"] not in LABELS:
            errors.append(f"Row {n}: invalid language or label.")
        languages[row["language"]] += 1
        labels[row["label"]] += 1
        url = urlparse(row["source"])
        if url.scheme not in {"http", "https"} or not url.hostname or url.username:
            errors.append(f"Row {n}: check source URL.")
        try:
            date.fromisoformat(row["review_date"])
        except ValueError:
            errors.append(f"Row {n}: invalid review date.")
        if re.search(r"@|(?:\d[\s()+-]*){7,}", text):
            errors.append(f"Row {n}: check for personal data.")
    if not languages["kk"] or not languages["ru"]:
        errors.append("Both kk and ru are required.")
    if errors:
        raise SystemExit("\n".join(errors[:8]) + f"\nTotal issues: {len(errors)}")
    print(f"{len(rows)} rows. Languages {dict(languages)}. Labels {dict(labels)}.")
    print("SHA-256", hashlib.sha256(path.read_bytes()).hexdigest())
    print("Structural checks passed. Confirm sources, author groups and privacy separately.")


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv) == 2 else Path("data/test.csv"))
