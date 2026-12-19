import csv
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "Technodom_100_unlabeled.csv"
FIELDS = ["id", "text", "language", "label", "source", "review_date"]
LANGUAGES = {"kk": "Казахский", "ru": "Русский", "mixed": "Смешанный"}
LABELS = {
    "wrong_item": ("Не тот товар", "Другая модель, цвет или комплектация."),
    "quality": (
        "Недостаток товара",
        "Поломка, слабая работа, плохой материал или недовольство товаром.",
    ),
    "delivery": (
        "Доставка и сервис",
        "Проблема с доставкой, упаковкой, обслуживанием или возвратом.",
    ),
    "positive": ("Положительный", "Похвала, благодарность или рекомендация без жалобы."),
    "other": ("Другое", "Нет ясной оценки или тема не подходит выше."),
}


def normalize(text):
    return re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_rows(rows, labeled=False):
    ids, texts = set(), set()
    for row in rows:
        key = row["id"]
        text = normalize(row["text"])
        if not key or not text or key in ids or text in texts:
            raise ValueError(f"Пустое поле или повтор у {key}")
        ids.add(key)
        texts.add(text)
        if labeled and (row["language"] not in LANGUAGES or row["label"] not in LABELS):
            raise ValueError(f"Проверьте язык и категорию у {key}")


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
