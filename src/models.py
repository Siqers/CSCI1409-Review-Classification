"""Общий вход для трёх режимов. Модель получает только текст."""

from collections import Counter
from pathlib import Path
import json
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from .schema import normalize
from .metrics import CLASSES, MAX_LENGTHS

CHECKPOINT = "distilbert/distilbert-base-multilingual-cased"
REVISION = "45c032ab32cc946ad88a166f7cb282f58c753c2e"


def vocabulary(texts):
    counts = Counter(word for text in texts for word in normalize(text).split())
    return {word: i for i, (word, _) in enumerate(counts.most_common(20000), start=2)}


class LSTM(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embedding = nn.Embedding(size, 96, padding_idx=0)
        self.lstm = nn.LSTM(96, 96, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(96, len(CLASSES)))

    def forward(self, ids, lengths):
        embedded = self.embedding(ids)
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        return self.head(hidden[-1])


def build(kind, texts=None, directory=None):
    if kind == "lstm":
        vocab = (
            json.loads((directory / "vocab.json").read_text(encoding="utf8"))
            if directory
            else vocabulary(texts)
        )
        model = LSTM(len(vocab) + 2)
        if directory:
            model.load_state_dict(
                torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
            )
        return model, vocab
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    source = str(directory) if directory else CHECKPOINT
    options = {"local_files_only": True} if directory else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    model = AutoModelForSequenceClassification.from_pretrained(
        source,
        num_labels=len(CLASSES),
        id2label=dict(enumerate(CLASSES)),
        label2id={label: index for index, label in enumerate(CLASSES)},
        use_safetensors=True,
        **options,
    )
    return model, tokenizer


def logits(model, encoder, texts, device, max_length=MAX_LENGTHS["lstm"]):
    if isinstance(model, LSTM):
        sequences = [
            torch.tensor([encoder.get(t, 1) for t in normalize(text).split()[:max_length]] or [1])
            for text in texts
        ]
        ids = pad_sequence(sequences, batch_first=True).to(device)
        return model(ids, torch.tensor([len(s) for s in sequences]))
    batch = encoder(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    return model(**batch.to(device)).logits


def save(directory, model, encoder):
    directory.mkdir(parents=True, exist_ok=True)
    if isinstance(model, LSTM):
        (directory / "vocab.json").write_text(
            json.dumps(encoder, ensure_ascii=False), encoding="utf8"
        )
        torch.save(model.state_dict(), directory / "model.pt")
    else:
        model.save_pretrained(directory, safe_serialization=True)
        encoder.save_pretrained(directory)


@torch.inference_mode()
def predict(model, encoder, texts, device, max_length=MAX_LENGTHS["distilbert"]):
    model.eval()
    batch = logits(model, encoder, texts, device, max_length)
    confidence, indices = torch.softmax(batch, dim=-1).max(dim=1)
    return [(CLASSES[i], p) for i, p in zip(indices.tolist(), confidence.tolist())]


def demo(text, path="weights/distilbert_42"):
    directory = Path(path)
    info = json.loads((directory / "run.json").read_text())
    if info["classes"] != CLASSES:
        raise ValueError("Порядок классов изменился")
    model, encoder = build(info["model"], directory=directory)
    label, prob = predict(model, encoder, [text], "cpu", info["max_len"])[0]
    return {"category": label, "softmax": round(prob, 4)}
