"""Narrow imports from an existing, local VideoX-Fun checkout.

Private namespace packages bypass VideoX-Fun's broad model/pipeline registries.
Only H3 code is imported; no weights or network resources are loaded here.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.machinery
import sys
import types
from functools import lru_cache
from pathlib import Path


def _namespace(name: str, path: Path):
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    module.__package__ = name
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
    sys.modules[name] = module
    return module


def load_h3_backend(videox_source: str | Path):
    source = Path(videox_source).expanduser().resolve()
    if not (source / "videox_fun/models/minimax_h3_transformer3d.py").is_file():
        raise FileNotFoundError(f"Local VideoX-Fun checkout is missing: {source}")
    return _load_backend(str(source))


@lru_cache(maxsize=4)
def _load_backend(source: str):
    root = Path(source) / "videox_fun"
    name = "_motion_h3_" + hashlib.sha256(source.encode()).hexdigest()[:12]
    _namespace(name, root)
    models = _namespace(f"{name}.models", root / "models")
    dist = _namespace(f"{name}.dist", root / "dist")
    utils = _namespace(f"{name}.utils", root / "utils")
    _namespace(f"{name}.pipeline", root / "pipeline")
    fuser = importlib.import_module(f"{name}.dist.fuser")
    for attribute in (
        "get_sequence_parallel_rank",
        "get_sequence_parallel_world_size",
        "get_sp_group",
    ):
        setattr(dist, attribute, getattr(fuser, attribute))
    parallel = importlib.import_module(f"{name}.dist.minimax_h3_xfuser")
    dist.MiniMaxH3MultiGPUsAttnProcessor = parallel.MiniMaxH3MultiGPUsAttnProcessor
    transformer = importlib.import_module(f"{name}.models.minimax_h3_transformer3d")
    vae = importlib.import_module(f"{name}.models.minimax_h3_vae")
    audio = importlib.import_module(f"{name}.models.minimax_h3_vae_audio")
    scheduler = importlib.import_module(f"{name}.utils.fm_solvers_minimax_h3")
    models.MiniMaxH3Transformer3DModel = transformer.MiniMaxH3Transformer3DModel
    models.AutoencoderKLMiniMaxH3 = vae.AutoencoderKLMiniMaxH3
    # The pipeline annotates this class; importing it does not instantiate/load AudioVAE.
    models.AutoencoderKLMiniMaxH3Audio = audio.AutoencoderKLMiniMaxH3Audio
    utils.MiniMaxH3Scheduler = scheduler.MiniMaxH3Scheduler
    pipeline = importlib.import_module(f"{name}.pipeline.pipeline_minimax_h3")
    conversion = importlib.import_module(f"{name}.models.minimax_h3_conversion")
    return types.SimpleNamespace(
        MiniMaxH3Transformer3DModel=transformer.MiniMaxH3Transformer3DModel,
        AutoencoderKLMiniMaxH3=vae.AutoencoderKLMiniMaxH3,
        AutoencoderKLMiniMaxH3Audio=audio.AutoencoderKLMiniMaxH3Audio,
        MiniMaxH3Scheduler=scheduler.MiniMaxH3Scheduler,
        MiniMaxH3Pipeline=pipeline.MiniMaxH3Pipeline,
        transformer=transformer,
        vae=vae,
        pipeline=pipeline,
        conversion=conversion,
    )
