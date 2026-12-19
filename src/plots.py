"""Графики по имеющимся логам и сохранённым результатам."""

import json
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from .metrics import CLASSES, LENGTH_VARIANT, MAIN, SEEDS, RUNS
from .schema import read_csv
from .evaluate import RESULTS, FINAL


def plot_loss(folder):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, model in zip(axes, MAIN):
        series = [(f"{model}_{seed}", str(seed)) for seed in SEEDS]
        if model == "distilbert":
            series.append((f"{LENGTH_VARIANT}_{SEEDS[0]}", f"{SEEDS[0]}, 64 токена"))
        for i, (name, label) in enumerate(series):
            history = read_csv(folder / f"{name}_loss.csv")
            for key, style in [("train", "-"), ("val", "--")]:
                ax.plot(
                    [int(r["epoch"]) for r in history],
                    [float(r[key + "_loss"]) for r in history],
                    style,
                    color=["#007870", "#164375", "#c24b22", "#79458a"][i],
                    label=f"{key} {label}",
                )
        ax.set(xlabel="Эпоха", ylabel="Перекрёстная энтропия", title=model.upper())
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, ncol=2)
    fig.savefig(folder / "loss.png", dpi=170)
    plt.close(fig)


def plot_matrix(matrix, name, path):
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    ax.imshow(matrix, cmap="Blues", vmin=0)
    maximum = max(map(max, matrix))
    for i, row in enumerate(matrix):
        for j, val in enumerate(row):
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="white" if val > maximum * 0.58 else "#0c2b44",
            )
    ax.set(
        xticks=range(len(CLASSES)),
        yticks=range(len(CLASSES)),
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        xlabel="Прогноз",
        ylabel="Разметка",
        title=name,
    )
    ax.tick_params(axis="x", rotation=25)
    fig.savefig(path, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot_loss(RESULTS)
    if (FINAL / "scores.json").exists():
        scores = json.loads((FINAL / "scores.json").read_text())
        for model, seed in RUNS:
            name = f"{model}_{seed}"
            plot_matrix(scores[name]["all"]["matrix"], name, FINAL / f"matrix_{name}.png")
