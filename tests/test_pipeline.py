import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import torch

from dragav.av_model import build_av_plan, insert_rows
from dragav.media import save_av
from dragav.pipeline import AUDIO_FRAMES, Pipeline


class Schedule:
    def __init__(self, **kwargs):
        pass

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def set_timesteps(self, steps, device):
        self.timesteps = torch.arange(steps - 1, device=device)

    def step(self, velocity, time, sample):
        return SimpleNamespace(prev_sample=sample + velocity)


class TestPipeline(unittest.TestCase):
    def test_motion_rows_preserve_audio_and_video_clocks(self):
        plan = build_av_plan(torch.tensor([1, 0]), 2, 4, 4, 3, torch.tensor(0.4), torch.tensor(0.2))
        self.assertEqual(plan.audio_indices.tolist(), list(range(6, 12)))
        self.assertEqual(plan.video_indices.tolist(), [*range(2, 6), *range(12, 20)])
        packed = insert_rows(plan, 6, torch.zeros(2, 3), 3, 0.999)
        self.assertEqual(packed.target_start, 14)
        self.assertEqual(packed.token_tags[6:14].tolist(), [3, 3, 2, 2, 2, 2, 2, 2])
        times = packed.timesteps[packed.timestep_indices]
        torch.testing.assert_close(times[2:8], torch.full((6,), 0.999))
        torch.testing.assert_close(times[8:14], torch.full((6,), 0.2))
        torch.testing.assert_close(times[14:], torch.full((8,), 0.4))
        for key in ("audio_indices", "video_indices"):
            torch.testing.assert_close(
                packed.position_ids[getattr(packed, key)], plan.position_ids[getattr(plan, key)]
            )

    def test_audio_only_guidance(self):
        pipe = Pipeline.__new__(Pipeline)
        pipe.backend = SimpleNamespace(MiniMaxH3Scheduler=Schedule)
        pipe.device = torch.device("cpu")
        pipe.shape = (24, 2, 4, 4)
        pipe.base = "."
        calls = []

        def predict(**kw):
            present = bool(kw["control_present"][0])
            calls.append(present)
            self.assertEqual(kw["noisy_audio"].shape, (1, 2, 32, 207))
            self.assertEqual(bool(kw["motion_volume"].any()), present)
            self.assertEqual(bool(kw["audio_motion"].any()), present)
            return torch.full_like(kw["noisy_video"], int(present)), torch.full_like(
                kw["noisy_audio"], int(present)
            )

        pipe.model = predict
        inputs = {
            "control_present": torch.tensor([True]),
            "motion_volume": torch.ones(1, *pipe.shape),
            "audio_motion": torch.ones(1, 2, AUDIO_FRAMES, 16),
        }
        video, audio = pipe.sample(inputs, 123, 2, 0.0)
        guided_video, guided_audio = pipe.sample(inputs, 123, 2, 5.0)
        self.assertEqual(calls, [True, True, True, False, True, False])
        torch.testing.assert_close(video, guided_video)
        torch.testing.assert_close(audio + 10, guided_audio)

    def test_stereo_mux(self):
        frames = np.zeros((12, 32, 64, 3), dtype=np.uint8)
        wave = np.zeros((2, 16000), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "output.mp4"
            save_av(frames, wave, dest)
            with av.open(str(dest)) as reader:
                self.assertEqual(reader.streams.video[0].frames, 12)
                self.assertEqual(reader.streams.video[0].average_rate, 24)
                self.assertEqual(reader.streams.audio[0].rate, 32000)
                self.assertEqual(reader.streams.audio[0].channels, 2)
                self.assertGreaterEqual(sum(f.samples for f in reader.decode(audio=0)), 16000)
