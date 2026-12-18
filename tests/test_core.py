import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src import data
from src.schema import check_rows, read_csv, write_csv, normalize, RAW
from collections import Counter
from src.metrics import scores, by_language, CLASSES, RUNS
from src.evaluate import checked_predictions, aggregate


class Core(unittest.TestCase):
    def test_splits(self):
        train, val = data.splits()
        for rows,n in [(train,32),(val,8)]:
            self.assertEqual(Counter(r["label"] for r in rows), {k:n for k in data.LABELS})
            self.assertTrue(all(r["synthetic"]=="0" for r in rows))
            self.assertEqual({r["language"] for r in rows},{"ru","kk","mixed"})
        if RAW.exists():
            data.audit(read_csv(RAW), False)

    def test_duplicates(self):
        self.assertEqual(normalize(" Сәлем!"), normalize("сәлем."))
        with self.assertRaises(ValueError):
            check_rows([{"id": "1", "text": "а!"}, {"id": "2", "text": "А"}])

    def test_metrics(self):
        a, b, *_ = CLASSES
        result = scores([a, a, b], [a, b, b])
        self.assertAlmostEqual(result["accuracy"], 2 / 3)
        self.assertEqual(result["matrix"][0][1], 1)
        self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 2 / 3) / len(CLASSES))
        self.assertEqual(scores(CLASSES, CLASSES)["macro_f1"], 1)
        with self.assertRaises(ValueError):
            scores([a], [])

    def test_small_groups(self):
        group = by_language(
            [
                dict(language=lang, label="product_feedback", prediction="product_feedback")
                for lang in ["kk"] * 19 + ["ru"] * 20
            ]
        )
        self.assertEqual(group["kk"], {"n": 19})
        self.assertEqual(group["mixed"], {"n": 0})
        self.assertIn("accuracy", group["ru"])
        summary = aggregate({f"{m}_{s}": {"all": group["ru"], **group} for m, s in RUNS})
        self.assertEqual(summary[1]["macro_f1_mean"], "")
        self.assertEqual(summary[0]["macro_f1_sd"], 0)

    def test_ids(self):
        row = dict(id="1", language="ru", label="product_feedback", prediction="product_feedback", confidence=".25")
        with self.assertRaises(ValueError):
            checked_predictions([row], [{**row, "id": "2"}])

    def test_publication(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            with patch.object(data, "TEST", path / "test.csv"), patch.object(
                data, "RECEIPT", path / "proof.json"
            ):
                with self.assertRaises(SystemExit):
                    data.require_public()
                data.TEST.write_text("text")
                data.RECEIPT.write_text('{"sha256":"incorrect"}')
                with self.assertRaises(SystemExit):
                    data.require_public()

    def test_csv_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "file.csv"
            rows = [dict(text='Сөз, "слово"\nекі')]
            write_csv(path, rows)
            self.assertEqual(read_csv(path), rows)

    def test_import_and_verify_on_fixture(self):
        import io
        import contextlib

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            original = base / "raw.csv"
            filled = base / "manual.csv"
            source = "https://www.technodom.kz/p/example/reviews"
            synthetic_rows = [
                dict(
                    id=f"mock{i}",
                    text=f"Учебная строка {i}",
                    language="",
                    label="",
                    source=source,
                    review_date="2025-01-01",
                )
                for i in range(100)
            ]
            write_csv(original, synthetic_rows)
            write_csv(
                filled,
                [
                    dict(r, language="ru" if i % 2 else "kk", label=CLASSES[i % len(CLASSES)])
                    for i, r in enumerate(synthetic_rows)
                ],
            )
            with patch.multiple(
                data, RAW=original, TEST=base / "test.csv", RECEIPT=base / "proof.json"
            ), contextlib.redirect_stdout(io.StringIO()):
                data.prepare(filled)
                with self.assertRaises(FileExistsError):
                    data.prepare(filled)
                with patch(
                    "urllib.request.urlopen", return_value=io.BytesIO(data.TEST.read_bytes())
                ):
                    data.verify_public("example/example", "0" * 40)
                self.assertEqual(data.require_public()["sha256"], data.digest(data.TEST))
                data.TEST.write_text("changed")
                with self.assertRaises(SystemExit):
                    data.require_public()
