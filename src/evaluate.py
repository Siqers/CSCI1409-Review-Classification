"""Единственный итоговый проход, затем пересчёт по сохранённым предсказаниям."""

import argparse
import json
import statistics
from .schema import read_csv, write_csv, LANGUAGES
from .metrics import CLASSES, LENGTH_VARIANT, MAIN, MAX_LENGTHS, SEEDS, RUNS, scores, by_language
from .data import TEST, DATA, digest, require_public
from .train import RESULTS, WEIGHTS, BATCH, PARAMS

FINAL = RESULTS / "final"


def preflight(publication):
    expected = {part: digest(DATA / f"{part}.csv") for part in ("train", "val")}
    for kind, seed in RUNS:
        name = f"{kind}_{seed}"
        path = WEIGHTS / name
        info = json.loads((path / "run.json").read_text(encoding="utf8"))
        if (
            {k: v for k, v in info["test"].items() if k != "verification"} != {k: v for k, v in publication.items() if k != "verification"}
            or info["classes"] != CLASSES
            or info["data"] != expected
            or info["model"] != kind
            or info["seed"] != seed
            or info.get("max_len") != MAX_LENGTHS[kind]
            or info.get("epochs") != PARAMS[kind][0]
        ):
            raise ValueError("Несовместимый запуск " + name)
        files = (
            ("model.pt", "vocab.json")
            if kind == "lstm"
            else ("model.safetensors", "config.json", "tokenizer.json")
        )
        if not all((path / f).is_file() for f in files):
            raise ValueError("Нет весов или токенизатора " + name)


def evaluate():
    publication = require_public()
    preflight(publication)
    import torch
    from .models import build, predict

    device = "cuda" if torch.cuda.is_available() else "cpu"
    FINAL.mkdir(parents=True, exist_ok=True)
    test = read_csv(TEST)
    for kind, seed in RUNS:
        name = f"{kind}_{seed}"
        target = FINAL / f"{name}.csv"
        if target.exists():
            print("Сохранённые ответы уже есть", name)
            continue
        model, encoder = build(kind, directory=WEIGHTS / name)
        model.to(device)
        predictions = []
        for start in range(0, len(test), BATCH):
            part = test[start : start + BATCH]
            output = predict(model, encoder, [r["text"] for r in part], device, MAX_LENGTHS[kind])
            for row, (label, prob) in zip(part, output, strict=True):
                predictions.append(
                    dict(
                        id=row["id"],
                        language=row["language"],
                        label=row["label"],
                        prediction=label,
                        confidence=prob,
                    )
                )
        del model, encoder
        temp = target.with_suffix(".tmp")
        write_csv(temp, predictions)
        temp.replace(target)


def checked_predictions(test, rows):
    for original, saved in zip(test, rows, strict=True):
        if any(original[k] != saved[k] for k in ("id", "label", "language")):
            raise ValueError("Расхождение с тестом у " + original["id"])
        if saved["prediction"] not in CLASSES or not 0 <= float(saved["confidence"]) <= 1:
            raise ValueError("Неверный прогноз")
    return rows


def aggregate(runs):
    result = []
    for model in MAIN:
        for lang in ["all", *LANGUAGES]:
            group = [runs[f"{model}_{s}"][lang] for s in SEEDS]
            row = dict(model=model, language=lang, n=group[0]["n"])
            for metric in ("accuracy", "macro_f1"):
                values = [g[metric] for g in group if metric in g]
                row[metric + "_mean"] = statistics.mean(values) if values else ""
                row[metric + "_sd"] = statistics.stdev(values) if values else ""
            result.append(row)
    return result


def recompute():
    test = read_csv(TEST)
    runs, errors, examples = {}, {}, []
    for kind, seed in RUNS:
        name = f"{kind}_{seed}"
        info = json.loads((RESULTS / f"{name}.json").read_text(encoding="utf8"))
        if info["test"]["sha256"] != digest(TEST) or info["classes"] != CLASSES:
            raise ValueError("Тест или классы изменились")
        rows = checked_predictions(test, read_csv(FINAL / f"{name}.csv"))
        overall = scores([r["label"] for r in rows], [r["prediction"] for r in rows])
        runs[name] = {"all": overall, **by_language(rows)}
        for original, row in zip(test, rows, strict=True):
            if row["label"] != row["prediction"]:
                issue = errors.setdefault(
                    row["id"],
                    dict(
                        id=row["id"],
                        language=row["language"],
                        text=original["text"],
                        label=row["label"],
                        mistakes=[],
                        cause="",
                        explanation="",
                    ),
                )
                issue["mistakes"].append(f"{name}={row['prediction']}")
            if seed == SEEDS[0] and kind in MAIN and runs[name][row["language"]]["n"] < 20:
                examples.append(dict(model=kind, **row, text=original["text"]))
    summary = aggregate(runs)
    write_csv(FINAL / "summary.csv", summary)
    length_comparison = []
    for kind in ("distilbert", LENGTH_VARIANT):
        name = f"{kind}_{SEEDS[0]}"
        info = json.loads((RESULTS / f"{name}.json").read_text(encoding="utf8"))
        result = runs[name]["all"]
        length_comparison.append(dict(
            max_length=MAX_LENGTHS[kind], seed=SEEDS[0], best_epoch=info["best_epoch"],
            val_macro_f1=info["val_macro_f1"], test_macro_f1=result["macro_f1"],
            test_accuracy=result["accuracy"],
        ))
    write_csv(FINAL / "length_comparison.csv", length_comparison)
    (FINAL / "scores.json").write_text(json.dumps(runs, indent=2), encoding="utf8")
    if examples:
        write_csv(FINAL / "small_groups.csv", examples)
    for issue in errors.values():
        issue["mistakes"] = " | ".join(issue["mistakes"])
    path = FINAL / "errors.csv"
    if not path.exists():
        write_csv(
            path,
            sorted(errors.values(), key=lambda x: x["language"]),
            ["id", "language", "text", "label", "mistakes", "cause", "explanation"],
        )
    for row in summary:
        print(
            row["model"],
            row["language"],
            "n =",
            row["n"],
            (
                f"macro-F1 = {row['macro_f1_mean']:.4f} ± {row['macro_f1_sd']:.4f}"
                if row["macro_f1_mean"] != ""
                else "только примеры"
            ),
        )
    print("Разных отзывов с ошибками", len(errors))
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["final", "recompute"])
    if parser.parse_args().mode == "final":
        evaluate()
    recompute()
