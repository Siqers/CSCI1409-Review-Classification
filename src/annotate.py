"""Собрать локальную страницу. Нужен только Python 3."""

import json
import hashlib
from .schema import ROOT, RAW, LABELS, LANGUAGES, FIELDS, read_csv, check_rows


def build():
    rows = read_csv(RAW)
    check_rows(rows)
    if len(rows) != 100 or list(rows[0]) != FIELDS:
        raise ValueError("Проверьте заголовок и число строк")
    payload = json.dumps(
        dict(rows=rows, labels=LABELS, languages=LANGUAGES, fields=FIELDS), ensure_ascii=False
    ).replace("<", r"\u003c")
    key = hashlib.sha256(payload.encode()).hexdigest()
    template = (ROOT / "src" / "annotation.html").read_text(encoding="utf8")
    page = template.replace("KEY_HERE", key).replace("DATA_HERE", payload)
    (ROOT / "Разметка.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    build()
