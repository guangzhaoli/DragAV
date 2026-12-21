import os
from pathlib import Path

import av
import numpy as np


def save_av(frames, waveform, output, fps=24, sample_rate=32000):
    """Mux independent generated video/audio streams on their shared zero clock."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name("." + output.stem + ".tmp.mp4")
    waveform = np.asarray(waveform, dtype=np.float32)
    samples = round(len(frames) * sample_rate / fps)
    if waveform.shape[0] != 2 or waveform.shape[1] < samples:
        raise ValueError("Stereo audio must cover all generated video frames")
    if not np.isfinite(waveform).all():
        raise ValueError("Nonfinite generated audio")
    from fractions import Fraction

    with av.open(str(temporary), "w") as container:
        video = container.add_stream("libx264", rate=fps)
        video.width, video.height = frames.shape[2], frames.shape[1]
        video.pix_fmt = "yuv420p"
        video.options = {"crf": "18", "preset": "fast"}
        audio = container.add_stream("aac", rate=sample_rate)
        audio.layout = "stereo"
        audio.bit_rate = 192000
        for index, pixels in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, fps)
            for packet in video.encode(frame):
                container.mux(packet)
        for packet in video.encode():
            container.mux(packet)
        for offset in range(0, samples, 1024):
            frame = av.AudioFrame.from_ndarray(
                np.ascontiguousarray(waveform[:, offset : min(offset + 1024, samples)]),
                format="fltp",
                layout="stereo",
            )
            frame.sample_rate = sample_rate
            frame.pts, frame.time_base = offset, Fraction(1, sample_rate)
            for packet in audio.encode(frame):
                container.mux(packet)
        for packet in audio.encode():
            container.mux(packet)
    with av.open(str(temporary)) as check:
        if len(check.streams.video) != 1 or len(check.streams.audio) != 1:
            raise ValueError("AV preview must contain one video and one audio stream")
        if sum(1 for _ in check.decode(video=0)) != len(frames):
            raise ValueError("Published AV preview lost video frames")
    os.replace(temporary, output)
