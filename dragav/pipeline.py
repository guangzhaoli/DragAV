"""First-frame, text and motion conditioning for the DragAV FL2VA adapter."""

import gc
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .audio_motion import audio_motion_features
from .av_model import DragAVModel
from .control import identity_colors, render_rgb_trajectories_batched
from .data import FPS, FRAMES, HEIGHT, WIDTH, first_frame, tracks
from .h3_backend import load_h3_backend
from .media import save_av
from .model import DragModelConfig
from .resmem import memory_inputs

AUDIO_FRAMES = round(FRAMES * 40 / FPS)


def stats(t, config):
    shape = (1, -1) + (1,) * (t.ndim - 2)
    return (
        t.new_tensor(values).view(shape) for values in (config.latents_mean, config.latents_std)
    )


def normalize(t, config):
    mean, std = stats(t, config)
    return (t - mean) / std


@contextmanager
def on_gpu(module, device):
    module.to(device)
    try:
        yield module
    finally:
        module.cpu()
        torch.cuda.empty_cache()


class Conditioner:
    def __init__(self, base, backend):
        from transformers import (
            Qwen2TokenizerFast,
            Qwen3VLForConditionalGeneration,
            Qwen3VLProcessor,
        )

        self.pipeline = backend.MiniMaxH3Pipeline
        self.tokenizer = Qwen2TokenizerFast.from_pretrained(
            base / "tokenizer", local_files_only=True
        )
        self.processor = Qwen3VLProcessor.from_pretrained(base / "processor", local_files_only=True)
        self.text_encoder = (
            Qwen3VLForConditionalGeneration.from_pretrained(
                base / "text_encoder",
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .requires_grad_(False)
            .eval()
        )
        # H3 needs hidden_states[50], before the final normalization.
        language = self.text_encoder.model.language_model
        language.layers = torch.nn.ModuleList(list(language.layers)[:51])

    def _mm_token_type_ids(self, ids):
        return self.pipeline._mm_token_type_ids(self, ids)

    def prompt(self, case, image, device):
        text, tags = self.pipeline.encode_prompt(
            self, case.caption, images=[image], device=device, dtype=torch.bfloat16
        )
        return {"text_embeddings": text.cpu(), "text_token_tags": tags[None].cpu()}


def read_config(adapter):
    spec = json.loads((adapter / "adapter_config.json").read_text())
    if spec["format_version"] != 2 or spec["base_component"] != "FL2VA":
        raise ValueError("Expected the DragAV v2 inference configuration for FL2VA")
    control = spec["control_representation_config"]
    if (control["encoding"], control["posterior"], control["rgb_renderer"]) != (
        "video_vae",
        "mode",
        "random-id-rgb-bijection-weighted-average-v1",
    ):
        raise ValueError("Incompatible control representation")
    return DragModelConfig(**spec["config"]), control["dot_radius"]


def load_model(base, adapter, backend, config):
    backbone = backend.MiniMaxH3Transformer3DModel.from_pretrained_original(
        str(base), torch_dtype=torch.bfloat16, device="cpu"
    )
    model = DragAVModel(backbone, config)
    state = load_file(adapter / "DragAV.safetensors", device="cpu")
    model.load_adapter_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


class Pipeline:
    def __init__(self, base, adapter, videox, device):
        self.base = Path(base).resolve()
        if (self.base / "FL2VA").is_dir():
            self.base = self.base / "FL2VA"
        self.adapter = Path(adapter)
        self.config, self.radius = read_config(self.adapter)
        for name in (
            "text_encoder",
            "transformer",
            "tokenizer",
            "processor",
            "audio_vae",
            "video_vae",
        ):
            if not (self.base / name).is_dir():
                raise FileNotFoundError(self.base / name)
        if not (self.adapter / "DragAV.safetensors").is_file():
            raise FileNotFoundError(self.adapter / "DragAV.safetensors")
        self.device = device
        self.backend = load_h3_backend(videox)
        self.shape = (
            24,
            self.backend.pipeline.video_latent_num_frames(FRAMES),
            HEIGHT // 16,
            WIDTH // 16,
        )
        self.conditioner = self.model = self.vae = self.audio_vae = None

    def encode_controls(self, case, image, seed, points):
        from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

        vae, device = self.vae, self.device
        mean = torch.tensor(self.backend.pipeline.MINIMAX_H3_PIXEL_MEAN, device=device).view(
            1, 3, 1, 1, 1
        )
        std = torch.tensor(self.backend.pipeline.MINIMAX_H3_PIXEL_STD, device=device).view(
            1, 3, 1, 1, 1
        )
        pixels = (
            torch.from_numpy(np.array(image)).to(device).permute(2, 0, 1)[None, :, None].float()
            / 255
        )
        dist = DiagonalGaussianDistribution(vae._encode_clip((pixels - mean) / std))
        first = dist.sample(generator=torch.Generator().manual_seed(42)).half().float()
        xy, valid, ids = tracks(case, seed, points)
        xy, valid = torch.from_numpy(xy), torch.from_numpy(valid)
        audio = audio_motion_features(
            xy, valid, True, width=WIDTH, height=HEIGHT, audio_frames=AUDIO_FRAMES
        )
        memory = memory_inputs(xy, valid, self.shape, self.config.resmem_groups, device)
        colors = identity_colors(ids).to(device)
        length = vae.config.clip_length
        chunks = []
        for start in range(0, FRAMES, length):
            rows = torch.arange(start, start + length).clamp_max(FRAMES - 1)
            rgb = render_rgb_trajectories_batched(
                xy[rows].to(device),
                valid[rows].to(device),
                colors,
                canvas_width=WIDTH,
                canvas_height=HEIGHT,
                radius=self.radius,
            )
            with torch.autocast("cuda", dtype=torch.float16):
                chunks.append(vae._encode_clip((rgb.transpose(0, 1)[None] - mean) / std))
        moments = torch.cat(chunks, dim=2)
        motion = (
            DiagonalGaussianDistribution(moments[:, :, : moments.shape[2] - vae.config.token_drop])
            .mode()
            .float()
        )
        if motion.shape != (1, *self.shape) or not torch.isfinite(motion).all():
            raise ValueError(f"Invalid motion latents: {motion.shape}")
        return dict(
            first_frame_latents=normalize(first, vae.config).cpu(),
            motion_volume=normalize(motion, vae.config).cpu(),
            audio_motion=audio[None],
            control_present=torch.tensor([True]),
            **{k: v.cpu() for k, v in memory.items()},
        )

    def sample(self, inputs, seed, steps, guidance):
        device = self.device
        cond = {k: v.to(device) for k, v in inputs.items()}
        if guidance:
            null = dict(
                cond,
                control_present=torch.tensor([False], device=device),
                motion_volume=torch.zeros_like(cond["motion_volume"]),
                audio_motion=torch.zeros_like(cond["audio_motion"]),
            )
        g = torch.Generator(device=device).manual_seed(seed)
        video = torch.randn((1, *self.shape), device=device, generator=g)
        audio = torch.randn((1, 2, 32, AUDIO_FRAMES), device=device, generator=g)
        first_noise = torch.randn((1, 24, 1, *self.shape[-2:]), device=device, generator=g)
        vs = self.backend.MiniMaxH3Scheduler.from_pretrained(
            str(self.base), subfolder="scheduler", local_files_only=True
        )
        aus = self.backend.MiniMaxH3Scheduler(shift=3.0)
        for schedule in (vs, aus):
            schedule.set_timesteps(steps + 1, device=device)
            if len(schedule.timesteps) != steps:
                raise RuntimeError("Unexpected H3 schedule length")
        for i, (vt, at) in enumerate(zip(vs.timesteps, aus.timesteps, strict=True), 1):
            state = {
                "noisy_video": video,
                "noisy_audio": audio,
                "condition_noise": first_noise,
                "timesteps": vt.reshape(1),
                "audio_timesteps": at.reshape(1),
            }
            vv, av = self.model(**state, **cond)
            if guidance:
                negative = self.model(**state, **null)[1]
                av = av.float() + guidance * (av.float() - negative.float())
            video = vs.step(vv.float(), vt, video).prev_sample
            audio = aus.step(av.float(), at, audio).prev_sample
            if i == 1 or i % 5 == 0 or i == steps:
                print(f"  step {i}/{steps}", flush=True)
        if not torch.isfinite(video).all() or not torch.isfinite(audio).all():
            raise FloatingPointError("Non-finite output latents")
        return video.cpu(), audio.cpu()

    def decode(self, video, audio):
        video = video.to(self.device)
        mean, std = stats(video, self.vae.config)
        with torch.autocast("cuda", dtype=torch.float16):
            x = self.vae.decode(video * std + mean).sample.float()
        if x.shape != (1, 3, FRAMES, HEIGHT, WIDTH) or not torch.isfinite(x).all():
            raise ValueError(f"Bad decoded video: {x.shape}")
        rgb = x[0].permute(1, 2, 3, 0)
        rgb = rgb * rgb.new_tensor(self.backend.pipeline.MINIMAX_H3_PIXEL_STD) + rgb.new_tensor(
            self.backend.pipeline.MINIMAX_H3_PIXEL_MEAN
        )
        frames = (rgb.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
        audio = audio[0].to(self.device)
        mean, std = stats(audio, self.audio_vae.config)
        wave = self.audio_vae.decode(audio * std + mean).sample[:, 0].float().cpu().numpy()
        return frames, wave

    @torch.no_grad()
    def run(self, cases, output, seed, steps, guidance, points, last):
        # Stage one component at a time so the text encoder never competes with the DiT.
        print("Encoding prompts and first frames", flush=True)
        images = [first_frame(c) for c in cases]
        if self.conditioner is None:
            self.conditioner = Conditioner(self.base, self.backend)
        with on_gpu(self.conditioner.text_encoder.model, self.device):
            inputs = [
                self.conditioner.prompt(c, img, self.device)
                for c, img in zip(cases, images, strict=True)
            ]
        if last:
            self.conditioner = None
            gc.collect()
        print("Encoding trajectory controls", flush=True)
        if self.vae is None:
            self.vae = (
                self.backend.AutoencoderKLMiniMaxH3.from_pretrained_original(
                    str(self.base), torch_dtype=torch.float32
                )
                .eval()
                .requires_grad_(False)
            )
        with on_gpu(self.vae, self.device):
            for case, img, cond in zip(cases, images, inputs, strict=True):
                cond.update(self.encode_controls(case, img, seed, points))
        print("Loading FL2VA and DragAV", flush=True)
        if self.model is None:
            self.model = load_model(self.base, self.adapter, self.backend, self.config)
        samples = []
        with on_gpu(self.model, self.device):
            for case, cond in zip(cases, inputs, strict=True):
                noise_seed = case.noise_seed(seed)
                print(f"Sampling {case.index} {case.clip_id} seed={noise_seed}", flush=True)
                samples.append(self.sample(cond, noise_seed, steps, guidance))
        if last:
            self.model = None
            gc.collect()
        if self.audio_vae is None:
            self.audio_vae = (
                self.backend.AutoencoderKLMiniMaxH3Audio.from_pretrained_original(str(self.base))
                .eval()
                .requires_grad_(False)
            )
        print("Decoding video and stereo audio", flush=True)
        with on_gpu(self.vae, self.device), on_gpu(self.audio_vae, self.device):
            for case, pair in zip(cases, samples, strict=True):
                path = output / (case.clip_id + ".mp4")
                save_av(*self.decode(*pair), path)
                print(f"Wrote {path}", flush=True)
