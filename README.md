<h1 align="center">DragAV</h1>

<p align="center">
  <strong>Generate video and synchronized stereo audio from an image, a caption, and point trajectories.</strong>
</p>

<p align="center">
  <a href="https://drag-av.github.io/">Project Page</a> ·
  <a href="https://huggingface.co/guangzhaoli/DragAV">DragAV ckpt</a> ·
  <a href="examples/demo/README.md">Demo Gallery</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#checkpoints">Checkpoints</a> ·
  <a href="#inference">Inference</a>
</p>

## 💡 Demo

<p align="center">
  <a href="https://drag-av.github.io/media/snd_basketball.mp4"><img src="examples/demo/frames/snd_basketball.png" width="32%" alt="Basketball bounce"></a>
  <a href="https://drag-av.github.io/media/golf.mp4"><img src="examples/demo/frames/golf.png" width="32%" alt="Golf swing"></a>
  <a href="https://drag-av.github.io/media/ap_heli.mp4"><img src="examples/demo/frames/ap_heli.png" width="32%" alt="Approaching helicopter"></a>
</p>

Click a frame to watch with sound, or [explore all 11 demos](examples/demo/README.md). Listen for the rhythm of the basketball as it bounces and the rising volume of the helicopter as it approaches. DragAV generates both picture and sound without any source audio.

<a id="installation"></a>
## 🛠️ Installation

Use Linux, Python 3.12, and [uv](https://docs.astral.sh/uv/). We recommend a BF16-capable NVIDIA GPU with at least 80 GB of VRAM.

```bash
git clone https://github.com/guangzhaoli/DragAV.git
cd DragAV
git clone https://github.com/aigc-apps/VideoX-Fun.git
git -C VideoX-Fun checkout 968f0e2192ba4c7a12868bf36d73260d135424ca
uv sync
```

<a id="checkpoints"></a>
## ⏬ Checkpoints

- **[MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)** — Place the complete `FL2VA` folder, including `model_index.json`, under `weights/MiniMax-H3/`.
- **[DragAV ckpt](https://huggingface.co/guangzhaoli/DragAV)** — Download the adapter and its configuration from the repository root.

```bash
uv run hf download guangzhaoli/DragAV config.json DragAV.safetensors SHA256SUMS --local-dir weights/DragAV
(cd weights/DragAV && sha256sum -c SHA256SUMS)
```

<a id="inference"></a>
## 🎥 Inference

```bash
# Check the bundled inputs on CPU without weights
uv run python infer.py --demo --check-inputs

# Run one demo on a GPU
bash infer_demo.sh --id snd_basketball

# Run all 11 demos
bash infer_demo.sh
```

Find your videos in `results/demo/`. Each MP4 contains 124 frames at 704 × 384 and 24 fps, with 32 kHz stereo audio. The previews use different sampling seeds and may differ from your results.

## 🤝 Acknowledgements

DragAV builds on [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun), and [Diffusers](https://github.com/huggingface/diffusers). We thank the authors for sharing their work.

## License

The DragAV inference code is released under the [Apache License 2.0](LICENSE). This license covers the code only. Model weights, third-party dependencies and example assets are excluded.
