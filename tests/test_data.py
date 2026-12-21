import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from dragav.data import first_frame, select, tracks


class TestInputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.keys = [f"{i:032x}" for i in range(4)]
        self.rows = [{"clip_id": k, "caption": f"Example {i}"} for i, k in enumerate(self.keys)]
        (self.root / "captions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in self.rows))
        for sub in ["media", "tracks", "drags"]:
            (self.root / sub).mkdir()

    def test_selection(self):
        self.assertEqual([c.index for c in select(self.root)], [0])
        self.assertEqual([c.index for c in select(self.root, start=1, limit=2)], [1, 2])
        self.assertEqual([c.index for c in select(self.root, indices=[3, 0])], [0, 3])
        self.assertEqual([c.index for c in select(self.root, ids=[self.keys[2]])], [2])
        self.assertEqual(len(list(select(self.root, all_cases=True))), 4)
        for kwargs in [
            {"ids": ["missing"]},
            {"indices": [4]},
            {"indices": [-1]},
            {"indices": [1, 1]},
        ]:
            with self.assertRaises(ValueError):
                list(select(self.root, **kwargs))

    def test_training_sample(self):
        case = next(select(self.root))
        xy = np.zeros((124, 32, 2), np.float32)
        xy[:, :, 0] = np.arange(32)
        valid = np.ones((124, 32), bool)
        valid[0, ::2] = False
        np.savez(self.root / "tracks" / f"{case.clip_id}.npz", tracks_xy=xy, valid=valid)
        sample = tracks(case, 42, 10)
        for a, b in zip(sample, tracks(case, 42, 10), strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertTrue(sample[1][0].all())
        self.assertEqual(len(set(sample[2])), 10)
        with self.assertRaises(ValueError):
            tracks(case, 42, 17)

    def test_bench_ignores_evaluation_points(self):
        k = self.keys[1]
        (self.root / "manifest.jsonl").write_text(json.dumps({"id": k, "caption": "A red ball"}))
        Image.new("RGB", (1344, 768), "red").save(self.root / "media" / f"{k}.png")
        valid = np.ones((124, 1), bool)
        xy = np.zeros((124, 1, 2), np.float32)
        np.savez(
            self.root / "drags" / f"{k}.npz",
            object_xy=xy,
            object_ok=valid,
            lattice_xy=xy + 1,
            lattice_ok=valid,
            dense_xy=np.full((124, 1500, 2), np.nan),
        )
        case = next(select(self.root))
        self.assertEqual(first_frame(case).size, (704, 384))
        result, _, ids = tracks(case, 42, None)
        self.assertEqual(result.shape, (124, 2, 2))
        np.testing.assert_array_equal(ids, np.random.default_rng([42, 0]).permutation(16384)[:2])
        scale = np.array([704 / 1344, 384 / 768])
        np.testing.assert_allclose(
            result[0], (np.array([[0, 0], [1343, 767]]) + 0.5) * scale - 0.5, atol=1e-4
        )

    def test_demo_examples(self):
        root = Path(__file__).resolve().parents[1] / "examples" / "demo"
        for line in (root / "cases.jsonl").read_text().splitlines():
            self.assertEqual(set(json.loads(line)), {"id", "caption"})
        cases = list(select(root))
        self.assertEqual(len({case.clip_id for case in cases}), 11)
        self.assertEqual(
            [c.clip_id for c in select(root, ids=["snd_basketball", "golf"])],
            ["snd_basketball", "golf"],
        )
        with self.assertRaises(ValueError):
            list(select(root, indices=[0]))
        case = next(select(root, ids=["golf"]))
        self.assertEqual(case.noise_seed(42), 700043)
        self.assertEqual(case.noise_seed(1), 700002)
        for case in cases:
            self.assertEqual(first_frame(case).size, (704, 384))
            with np.load(root / "tracks" / f"{case.clip_id}.npz") as data:
                values = tracks(case, 42, None)
                for value, key in zip(values, ("tracks_xy", "valid", "color_ids"), strict=True):
                    np.testing.assert_array_equal(value, data[key])
        with self.assertRaises(ValueError):
            tracks(case, 42, 1000)
