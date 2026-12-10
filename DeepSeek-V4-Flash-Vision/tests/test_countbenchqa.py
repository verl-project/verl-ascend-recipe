"""CPU checks for label recovery and CountBenchQA reward; no model imports."""

import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

DATA = Path(__file__).resolve().parents[1] / "data"
spec = importlib.util.spec_from_file_location("countbenchqa_reward", DATA / "countbenchqa_reward.py")
reward = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reward)


def image_bytes(color, compression=6):
    output = io.BytesIO()
    Image.new("RGB", (3, 3), color).save(output, format="PNG", compress_level=compression)
    return output.getvalue()


class CountBenchQATest(unittest.TestCase):
    def prepare(self, references, ground_truth=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = [
                {
                    "prompt": json.dumps([{"role": "user", "content": "<image>How many?"}]),
                    "extra_info": json.dumps({"raw_question": "How many?"}),
                    "reward_model": json.dumps({"ground_truth": ground_truth}),
                    "images": [{"bytes": image_bytes("red", 0)}],
                }
            ]
            pq.write_table(pa.Table.from_pylist(source), root / "source.parquet")
            pq.write_table(pa.Table.from_pylist(references), root / "reference.parquet")
            before = (root / "source.parquet").read_bytes()
            result = subprocess.run(
                [
                    sys.executable,
                    str(DATA / "prepare_countbenchqa.py"),
                    str(root / "source.parquet"),
                    str(root / "reference.parquet"),
                    str(root / "output.parquet"),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual((root / "source.parquet").read_bytes(), before)
            rows = pq.read_table(root / "output.parquet").to_pylist() if result.returncode == 0 else None
            return result, rows

    def test_exact_pixels_recover_missing_label(self):
        references = [{"question": "How many?", "number": 3, "image": {"bytes": image_bytes("red", 9)}}]
        result, rows = self.prepare(references)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(rows[0]["reward_model"]["ground_truth"], "3")
        self.assertEqual(rows[0]["data_source"], "CountBenchQA")
        self.assertEqual(rows[0]["images"][0]["bytes"], image_bytes("red", 0))
        self.assertIn("<answer>...</answer>", rows[0]["prompt"][-1]["content"])

    def test_different_pixels_cannot_supply_label(self):
        references = [{"question": "How many?", "number": 3, "image": {"bytes": image_bytes("blue")}}]
        result, rows = self.prepare(references)
        self.assertNotEqual(result.returncode, 0)
        self.assertIsNone(rows)
        self.assertIn("No exact question/image match", result.stderr)

    def test_conflicting_reference_labels_are_errors(self):
        references = [{"question": "How many?", "number": n, "image": {"bytes": image_bytes("red")}} for n in (3, 4)]
        result, rows = self.prepare(references)
        self.assertNotEqual(result.returncode, 0)
        self.assertIsNone(rows)
        self.assertIn("Conflicting reference labels", result.stderr)

    def test_existing_ground_truth_is_preserved(self):
        references = [{"question": "Another question", "number": 3, "image": {"bytes": image_bytes("blue")}}]
        result, rows = self.prepare(references, ground_truth="7")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(rows[0]["reward_model"]["ground_truth"], "7")

    def test_reward(self):
        for answer, truth, expected in [
            ("<think>99</think><answer>3</answer>", 3, 1.0),
            (r"\boxed{4}", "4", 1.0),
            ("5!", 5, 1.0),
            ("There are 5", 5, 0.0),
            ("<answer>3</answer><answer>4</answer>", 4, 1.0),
            ("<answer>2</answer>", 3, 0.0),
        ]:
            with self.subTest(answer=answer):
                self.assertEqual(reward.compute_score("CountBenchQA", answer, truth), expected)

    def test_missing_ground_truth_is_error(self):
        for truth in (None, "", " "):
            with self.subTest(truth=truth), self.assertRaises(ValueError):
                reward.compute_score("CountBenchQA", "3", truth)


if __name__ == "__main__":
    unittest.main()
