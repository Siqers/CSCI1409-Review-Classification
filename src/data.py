"""Проверка исходника, импорт ручной разметки и сверка с GitHub."""

import argparse
import hashlib
import json
import re
import urllib.request
from collections import Counter
from datetime import date
from pathlib import Path
from .schema import ROOT, RAW, LABELS, FIELDS, check_rows, read_csv, write_csv

DATA = ROOT / "data"
TEST = DATA / "test.csv"
RECEIPT = ROOT / ".local" / "published.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def splits():
    train, val = (read_csv(DATA / f"{x}.csv") for x in ("train", "val"))
    check_rows(train + val, labeled=True)
    for rows in (train, val):
        if {r["label"] for r in rows} != set(LABELS):
            raise ValueError("Отсутствует класс в train или val")
        if any(r["source"] not in {"datascience2201/kaspi_reviews1", "nyuuzyou/wb-feedbacks"} or r["synthetic"] != "0" or not r["group"] for r in rows):
            raise ValueError("Нужен проверенный источник и группа для каждого примера")
    if {r["group"] for r in train} & {r["group"] for r in val}:
        raise ValueError("Одна группа попала в разные части")
    return train, val


def audit(rows, labeled):
    if len(rows) != 100 or any(
        list(r) != FIELDS or any(r[k] is None for k in FIELDS) for r in rows
    ):
        raise ValueError("Ожидаются 100 строк и исходные шесть столбцов")
    check_rows(rows, labeled)
    train, val = splits()
    check_rows(train + val + rows)
    for row in rows:
        try:
            date.fromisoformat(row["review_date"])
        except ValueError as exc:
            raise ValueError("Проверьте дату отзыва " + row["id"]) from exc
        if not re.fullmatch(r"https://www\.technodom\.kz/[\w/-]+/reviews", row["source"]):
            raise ValueError("Неизвестный источник " + row["id"])
        if re.search(r"@|(?:\d[ ()+-]*){9,}|№\s*\d+", row["text"]):
            raise ValueError("Проверьте персональные данные " + row["id"])
    if labeled and not {"ru", "kk"} <= {r["language"] for r in rows}:
        raise ValueError("Нужны и русский, и казахский языки")
    if labeled and {r["label"] for r in rows} != set(LABELS):
        raise ValueError("В тесте нужны все четыре категории")
    print("Строк", len(rows), "страниц", len({r["source"] for r in rows}))
    if labeled:
        for field in ["language", "label"]:
            print(field, dict(Counter(r[field] for r in rows)))


def prepare(path):
    rows = read_csv(path)
    audit(rows, True)
    raw = read_csv(RAW)
    fixed = ["id", "text", "source", "review_date"]
    for left, right in zip(raw, rows, strict=True):
        if any(left[k] != right[k] for k in fixed):
            raise ValueError("Строка отличается от исходника " + left["id"])
    if TEST.exists():
        raise FileExistsError("data/test.csv уже есть. Перезапись отключена.")
    write_csv(TEST, rows)
    print("SHA-256", digest(TEST))


def verify_public(repo, commit):
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Укажите owner/repo и полный SHA коммита")
    audit(read_csv(TEST), True)
    url = f"https://raw.githubusercontent.com/{repo}/{commit}/data/test.csv"
    with urllib.request.urlopen(url, timeout=25) as response:
        if response.read() != TEST.read_bytes():
            raise ValueError("Копия на GitHub отличается от локальной")
    RECEIPT.parent.mkdir(exist_ok=True)
    RECEIPT.write_text(
        json.dumps(
            {
                "url": url,
                "sha256": digest(TEST),
                "splits": {s: digest(DATA / f"{s}.csv") for s in ("train", "val")},
            }
        )
    )
    print("Публичный файл совпадает с локальным", url)


def require_public():
    if not TEST.exists() or not RECEIPT.exists():
        raise SystemExit(
            "Сначала разметьте и опубликуйте data/test.csv, затем выполните python -m src.data verify OWNER/REPO SHA"
        )
    receipt = json.loads(RECEIPT.read_text())
    if digest(TEST) != receipt["sha256"]:
        raise SystemExit("Тест изменился после сверки. Восстановите опубликованную версию.")
    if receipt.get("splits") != {s: digest(DATA / f"{s}.csv") for s in ("train", "val")}:
        raise SystemExit(
            "Учебные данные изменились. Заново проверьте пересечения через src.data verify."
        )
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("audit").add_argument("file", type=Path, nargs="?")
    commands.add_parser("prepare").add_argument(
        "file", type=Path, nargs="?", default=ROOT / "Technodom_100_labeled.csv"
    )
    verify = commands.add_parser("verify")
    verify.add_argument("repo")
    verify.add_argument("commit")
    args = parser.parse_args()
    if args.action == "audit":
        audit(read_csv(args.file or RAW), args.file is not None)
    elif args.action == "prepare":
        prepare(args.file)
    else:
        verify_public(args.repo, args.commit)
