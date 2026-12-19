"""Обучение и выбор эпохи только по validation. Тестовые метки здесь не читаются."""

import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import os
import platform
import random
import sys

from .schema import ROOT, write_csv
from .data import DATA, require_public, splits, digest
from .metrics import CLASSES, LENGTH_VARIANT, MAX_LENGTHS, RUNS, SEEDS, scores

RESULTS = ROOT / "results"
WEIGHTS = ROOT / "weights"
LOG = RESULTS / "experiments.csv"
BATCH = 16
PARAMS = {"lstm": (5, 0.003), "distilbert": (2, 3e-5), LENGTH_VARIANT: (2, 3e-5)}


def log(event, info, detail=""):
    RESULTS.mkdir(exist_ok=True)
    record = dict(
        time_utc=datetime.now(timezone.utc).isoformat(),
        event=event,
        run=info["name"],
        command=info["command"],
        device=info.get("device", ""),
        detail=detail,
    )
    new = not LOG.exists()
    with LOG.open("a", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=record, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow(record)


def epoch(model, encoder, rows, device, max_length, optimizer=None):
    import torch
    from .models import logits

    training = optimizer is not None
    model.train(training)
    order = list(rows)
    if training:
        random.shuffle(order)
    total, actual, predicted = 0.0, [], []
    with torch.set_grad_enabled(training):
        for start in range(0, len(order), BATCH):
            part = order[start : start + BATCH]
            labels = [r["label"] for r in part]
            targets = torch.tensor([CLASSES.index(x) for x in labels], device=device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            output = logits(model, encoder, [r["text"] for r in part], device, max_length)
            loss = torch.nn.functional.cross_entropy(output, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("Нечисловая потеря")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += loss.item() * len(part)
            actual.extend(labels)
            predicted.extend(CLASSES[i] for i in output.detach().argmax(1).tolist())
    return total / len(order), scores(actual, predicted)


def train_one(kind, seed, publication, require_gpu=False):
    name = f"{kind}_{seed}"
    directory = WEIGHTS / name
    if (directory / "run.json").exists():
        raise FileExistsError(f"Уже обучена модель {name}. Сохранённые веса не перезаписываются.")
    epochs, lr = PARAMS[kind]
    max_length = MAX_LENGTHS[kind]
    info = dict(
        name=name,
        model=kind,
        seed=seed,
        classes=CLASSES,
        test=publication,
        epochs=epochs,
        learning_rate=lr,
        batch=BATCH,
        command=f"python -m src.train {kind} --seed {seed}" + (" --require-gpu" if require_gpu else ""),
    )
    log("started", info)
    try:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import numpy as np
        import torch
        from .models import build, save, REVISION

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if require_gpu and device != "cuda":
            raise RuntimeError("PyTorch не видит GPU")
        train, val = splits()
        info.update(
            device=(
                torch.cuda.get_device_name() if device == "cuda" else platform.machine() + " CPU"
            ),
            python=sys.version,
            platform=platform.platform(),
            cuda=torch.version.cuda,
            max_len=max_length,
            revision=None if kind == "lstm" else REVISION,
            versions={
                p: importlib.metadata.version(p)
                for p in (
                    ["numpy", "torch"]
                    if kind == "lstm"
                    else [
                        "numpy",
                        "torch",
                        "transformers",
                        "tokenizers",
                        "safetensors",
                        "huggingface-hub",
                    ]
                )
            },
            data={part: digest(DATA / f"{part}.csv") for part in ("train", "val")},
        )
        model, encoder = build(kind, [r["text"] for r in train])
        model.to(device)
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=0.01
        )
        history = []
        best = -1.0
        for number in range(1, epochs + 1):
            train_loss, _ = epoch(model, encoder, train, device, max_length, optimizer)
            val_loss, metrics = epoch(model, encoder, val, device, max_length)
            score = metrics["macro_f1"]
            history.append(
                dict(
                    epoch=number,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    val_macro_f1=score,
                    val_accuracy=metrics["accuracy"],
                )
            )
            write_csv(RESULTS / f"{name}_loss.csv", history)
            print(name, number, f"val macro-F1 = {score:.4f}", flush=True)
            if score > best:
                save(directory, model, encoder)
                best = score
                info.update(best_epoch=number, val_macro_f1=score)
        metadata = json.dumps(info, indent=2, ensure_ascii=False)
        (RESULTS / f"{name}.json").write_text(metadata, encoding="utf8")
        receipt = directory / "run.json"
        temporary = receipt.with_suffix(".tmp")
        temporary.write_text(metadata, encoding="utf8")
        temporary.replace(receipt)
        log("completed", info, f"validation macro-F1={best:.6f}")
    except BaseException as exc:
        log("failed", info, type(exc).__name__)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["all", *PARAMS])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    if args.model == "all" and args.seed is not None:
        parser.error("Для all уже заданы все seed")
    if (RESULTS / "final").exists():
        raise SystemExit("Итоговая оценка уже начата. Менять модели нельзя.")
    publication = require_public()
    for kind, seed in (
        RUNS if args.model == "all" else [(args.model, args.seed if args.seed is not None else SEEDS[0])]
    ):
        if args.model == "all" and (WEIGHTS / f"{kind}_{seed}" / "run.json").exists():
            print("Уже готово", kind, seed)
            continue
        train_one(kind, seed, publication, args.require_gpu)
