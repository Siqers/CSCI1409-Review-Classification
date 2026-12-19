import tempfile
import unittest
from pathlib import Path
import torch
from src.models import build, logits, save
from src.metrics import CLASSES


class Model(unittest.TestCase):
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
