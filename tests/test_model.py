import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import torch
from src.models import build, logits, predict, save
from src.metrics import CLASSES, LENGTH_VARIANT, MAX_LENGTHS


class Model(unittest.TestCase):
    def test_distilbert_length_reaches_tokenizer(self):
        model = Mock(return_value=SimpleNamespace(logits=torch.ones(1, len(CLASSES))))
        tokenizer = Mock()
        tokenizer.return_value.to.return_value = {"input_ids": torch.ones(1, 2)}
        for kind, limit in [("distilbert", 128), (LENGTH_VARIANT, 64)]:
            self.assertEqual(MAX_LENGTHS[kind], limit)
            predict(model, tokenizer, ["отзыв"], "cpu", MAX_LENGTHS[kind])
            self.assertEqual(tokenizer.call_args.kwargs["max_length"], limit)

    @torch.no_grad()
    def test_padding_and_reload(self):
        texts = ["сынақ", "пример текста", "…"]
        model, vocab = build("lstm", texts[:2])
        model.eval()
        self.assertNotIn("другое", vocab)
        values = logits(model, vocab, texts, "cpu")
        self.assertEqual(values.shape, (3, len(CLASSES)))
        torch.testing.assert_close(values[0], logits(model, vocab, texts[:1], "cpu")[0])
        with tempfile.TemporaryDirectory() as directory:
            save(Path(directory), model, vocab)
            model2, vocab2 = build("lstm", directory=Path(directory))
            model2.eval()
            torch.testing.assert_close(values, logits(model2, vocab2, texts, "cpu"))
