import json
import tempfile
import unittest
from pathlib import Path

from character import encode, load_data, rank


class ToyTemplate:
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        roles = {"system": 1, "user": 2, "assistant": 3}
        ids = []
        for message in messages:
            ids.extend([roles[message["role"]], len(message["content"]), 0])
        return ids + ([3] if add_generation_prompt else [])


class WorkshopTests(unittest.TestCase):
    def setUp(self):
        self.voice, self.splits = load_data(Path("examples"))

    def test_assistant_mask(self):
        row = self.splits["train"][1]
        ids, labels = encode(ToyTemplate(), row)
        self.assertEqual(len(ids), 15)
        active = [i for i, label in enumerate(labels) if label != -100]
        self.assertEqual(active, [7, 8, 13, 14])
        self.assertTrue(all(labels[i] == ids[i] for i in active))

    def test_duplicate_prompt(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "voice.txt").write_text(self.voice, encoding="utf-8")
            row = self.splits["train"][0][1:]
            for split in ("train", "eval"):
                (folder / f"{split}.jsonl").write_text(json.dumps({"messages": row}))
                row[0]["content"] = "  " + row[0]["content"].upper()
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_data(folder)

    def test_incomplete_pair(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "voice.txt").write_text("Mira")
            (folder / "train.jsonl").write_text('{"messages":[{"role":"user","content":"hi"}]}')
            with self.assertRaisesRegex(ValueError, "complete"):
                load_data(folder)

    def test_repeat_penalty(self):
        recent = ["Another flat tire?"]
        self.assertGreater(rank("That's a huge hill.", recent), rank("Another flat today?", recent))
        self.assertGreater(rank("Another flat today?", recent), rank(recent[0], recent))
        self.assertGreater(rank(recent[0], recent), rank("", recent))


if __name__ == "__main__":
    unittest.main()
