"""Метрики по фиксированному набору классов, без зависимостей от ML."""

from .schema import LABELS, LANGUAGES

CLASSES = list(LABELS)
SEEDS = (42, 43, 44)
MAIN = ("lstm", "distilbert")
LENGTH_VARIANT = "distilbert_len64"
MAX_LENGTHS = {"lstm": 128, "distilbert": 128, LENGTH_VARIANT: 64}
RUNS = [(model, seed) for model in MAIN for seed in SEEDS] + [(LENGTH_VARIANT, SEEDS[0])]


def scores(actual, predicted):
    if not actual:
        raise ValueError("Пустая выборка")
    matrix = [[0] * len(CLASSES) for _ in CLASSES]
    for truth, guess in zip(actual, predicted, strict=True):
        matrix[CLASSES.index(truth)][CLASSES.index(guess)] += 1
    f1, correct = {}, 0
    for i, name in enumerate(CLASSES):
        tp = matrix[i][i]
        correct += tp
        denominator = sum(matrix[i]) + sum(row[i] for row in matrix)
        f1[name] = 2 * tp / denominator if denominator else 0.0
    return dict(
        n=len(actual),
        accuracy=correct / len(actual),
        macro_f1=sum(f1.values()) / len(CLASSES),
        f1=f1,
        matrix=matrix,
    )


def by_language(rows):
    result = {}
    for language in LANGUAGES:
        part = [r for r in rows if r["language"] == language]
        result[language] = (
            scores([r["label"] for r in part], [r["prediction"] for r in part])
            if len(part) >= 20
            else {"n": len(part)}
        )
    return result
