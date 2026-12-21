"""Generate synchronized video and audio from DragAV controls."""

import argparse
import math
import os
from pathlib import Path

from dragav.data import first_frame, select, tracks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="Bench or normalized dataset directory")
    source.add_argument("--demo", action="store_true", help="Run the bundled demo examples")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument(
        "--base",
        type=Path,
        default=Path("weights/MiniMax-H3"),
        help="Original H3 root or FL2VA directory",
    )
    parser.add_argument("--adapter", type=Path, default=Path("weights/DragAV"))
    parser.add_argument("--videox", type=Path, default=Path("VideoX-Fun"))
    pick = parser.add_mutually_exclusive_group()
    pick.add_argument("--index", type=int, nargs="+", help="Zero-based row numbers")
    pick.add_argument("--id", nargs="+", help="Demo case names or normalized clip IDs")
    pick.add_argument("--limit", type=int, help="Number of rows starting at --start (default 1)")
    pick.add_argument("--all", action="store_true", help="All rows from --start")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--points", type=int, help="Training data only, default up to 1500 points")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument(
        "--guidance",
        type=float,
        default=5.0,
        help="Audio guidance scale, 0 disables the second pass",
    )
    parser.add_argument(
        "--chunk-size", type=int, default=16, help="Cases per model staging cycle per GPU"
    )
    parser.add_argument(
        "--check-inputs",
        action="store_true",
        help="Read first frames and controls without CUDA or model weights",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing generated MP4s")
    args = parser.parse_args()
    if args.demo:
        if args.index or args.start or args.limit is not None or args.all:
            parser.error("Select demos with --id or omit it to run all demos")
        args.data = Path(__file__).resolve().parent / "examples" / "demo"
    if (
        args.seed < 0
        or min(args.chunk_size, args.steps) < 1
        or not math.isfinite(args.guidance)
        or args.guidance < 0
    ):
        parser.error("Expected positive steps/chunk size and nonnegative seed/guidance")
    rank = int(os.environ.get("RANK", "0"))
    workers = int(os.environ.get("WORLD_SIZE", "1"))
    if not 0 <= rank < workers:
        parser.error("Invalid RANK or WORLD_SIZE")
    if args.output.resolve() in {(args.data / sub).resolve() for sub in ("media", "videos")}:
        parser.error("Choose a separate output directory")
    cases = list(
        select(
            args.data,
            indices=args.index,
            ids=args.id,
            start=args.start,
            limit=args.limit,
            all_cases=args.all,
        )
    )
    if args.points is not None and (cases[0].bench or cases[0].demo):
        parser.error("Bench and demo inputs use fixed points")
    cases = cases[rank::workers]
    if args.check_inputs:
        for case in cases:
            frame = first_frame(case)
            xy, valid, _ = tracks(case, args.seed, args.points)
            print(
                f"{case.index} {case.clip_id} frame={frame.size} controls={xy.shape} valid={valid.mean():.3f} seed={case.noise_seed(args.seed)}"
            )
        return
    if not args.overwrite:
        cases = [c for c in cases if not (args.output / (c.clip_id + ".mp4")).exists()]
    print(f"Rank {rank}/{workers}: {len(cases)} pending", flush=True)
    if not cases:
        return
    import torch

    from dragav.pipeline import Pipeline

    if not torch.cuda.is_available():
        parser.error("Generation requires CUDA. Use --check-inputs to validate data on CPU.")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    args.output.mkdir(exist_ok=True, parents=True)
    pipe = Pipeline(args.base, args.adapter, args.videox, device)
    for start in range(0, len(cases), args.chunk_size):
        end = start + args.chunk_size
        pipe.run(
            cases[start:end],
            args.output,
            args.seed,
            args.steps,
            args.guidance,
            args.points,
            last=end >= len(cases),
        )


if __name__ == "__main__":
    main()
