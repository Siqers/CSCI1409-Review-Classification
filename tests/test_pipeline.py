"""Проверяем запись и пересчёт на искусственных данных во временной папке."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src import data, evaluate
from src.schema import read_csv, write_csv
from src.metrics import CLASSES, RUNS


class Pipeline(unittest.TestCase):
    def test_recompute(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            final = root / "final"
            test = root / "fixture.csv"
            items = [
                dict(id=f"mock{i}", text=f"sample {i}", language=lang, label=CLASSES[i % len(CLASSES)])
                for i, lang in enumerate(["ru"] * 20 + ["kk"] * 20 + ["mixed"] * 2)
            ]
            write_csv(test, items)
            for model, seed in RUNS:
                name = f"{model}_{seed}"
                info = dict(test={"sha256": data.digest(test)}, classes=CLASSES,
                            best_epoch=1, val_macro_f1=0.5)
                (root / f"{name}.json").write_text(json.dumps(info))
                predictions = [
                    dict(
                        id=r["id"],
                        language=r["language"],
                        label=r["label"],
                        prediction=r["label"] if i else CLASSES[1],
                        confidence=0.8,
                    )
                    for i, r in enumerate(items)
                ]
                write_csv(final / f"{name}.csv", predictions)
            with patch.multiple(
                evaluate, TEST=test, FINAL=final, RESULTS=root
            ), contextlib.redirect_stdout(io.StringIO()):
                scores = evaluate.recompute()
                self.assertEqual(scores["lstm_42"]["mixed"], {"n": 2})
                self.assertAlmostEqual(scores["distilbert_43"]["all"]["accuracy"], 41 / 42)
                self.assertEqual(len(read_csv(final / "small_groups.csv")), 4)
                comparison = read_csv(final / "length_comparison.csv")
                self.assertEqual([int(row["max_length"]) for row in comparison], [128, 64])
                issues = read_csv(final / "errors.csv")
                self.assertEqual(len(issues), 1)
                issues[0]["cause"] = "test"
                write_csv(final / "errors.csv", issues)
                evaluate.recompute()
                self.assertEqual(read_csv(final / "errors.csv")[0]["cause"], "test")

    def test_plots(self):
        from src.plots import plot_loss, plot_matrix

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for model, seed in RUNS:
                write_csv(
                    root / f"{model}_{seed}_loss.csv",
                    [dict(epoch=i, train_loss=1 / i, val_loss=1 / i) for i in [1, 2]],
                )
            plot_loss(root)
            plot_matrix(
                [[int(i == j) for j in range(len(CLASSES))] for i in range(len(CLASSES))], "demo", root / "matrix.png"
            )
            for name in ("matrix", "loss"):
                self.assertGreater((root / f"{name}.png").stat().st_size, 1000)
