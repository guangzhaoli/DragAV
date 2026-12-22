<div align="center">

# DragAV

### Motion-Controllable Joint Audio-Video Generation

<p>
Guangzhao&nbsp;Li<sup>1,2</sup>&nbsp;· Jiaming&nbsp;Wang<sup>1,2</sup>&nbsp;· Huayu&nbsp;Zheng<sup>1</sup>&nbsp;· Qingyan&nbsp;Wei<sup>1</sup><br>
Xiufeng&nbsp;Song<sup>1</sup>&nbsp;· Yunan&nbsp;Ding<sup>3</sup>&nbsp;· Chaoyang&nbsp;Zhang<sup>2,4</sup>&nbsp;· Xiaohong&nbsp;Liu<sup>1,2,∗</sup>
</p>

<p>
<sup>1</sup>&nbsp;Shanghai&nbsp;Jiao&nbsp;Tong&nbsp;University &nbsp; <sup>2</sup>&nbsp;Shanghai&nbsp;Innovation&nbsp;Institute<br>
<sup>3</sup>&nbsp;Hong&nbsp;Kong&nbsp;Polytechnic&nbsp;University &nbsp; <sup>4</sup>&nbsp;Xi’an&nbsp;Jiaotong&nbsp;University
</p>

<sup>∗ Corresponding author</sup>

<p>
  <a href="https://arxiv.org/abs/2612.34078"><img src="https://img.shields.io/badge/arXiv-2612.34078-B31B1B.svg" alt="arXiv 2612.34078"></a>
  <a href="https://drag-av.github.io/"><img src="https://img.shields.io/badge/Project-Page-2EA44F.svg" alt="Project Page"></a>
  <a href="https://huggingface.co/guangzhaoli/DragAV"><img src="https://img.shields.io/badge/%F0%9F%A4%97-DragAV_ckpt-F4C430.svg" alt="🤗 DragAV ckpt"></a>
  <a href="https://huggingface.co/datasets/guangzhaoli/DragAV-500K"><img src="https://img.shields.io/badge/%F0%9F%A4%97-DragAV--500K-F98132.svg" alt="🤗 DragAV-500K"></a>
  <a href="https://huggingface.co/datasets/guangzhaoli/DragAV-500K/tree/main/bench"><img src="https://img.shields.io/badge/%F0%9F%A4%97-DragAV--Bench-0969DA.svg" alt="🤗 DragAV-Bench"></a>
  <a href="https://drag-av.github.io/#film"><img src="https://img.shields.io/badge/Method-Video-D94240.svg" alt="Method Video"></a>
  <a href="examples/demo/README.md"><img src="https://img.shields.io/badge/Demos-11-8957E5.svg" alt="11 Demos"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-Apache_2.0-087CC1.svg" alt="Code License"></a>
</p>

</div>

<h3 align="center">Follow the path. Hear the impact.</h3>

<p align="center">
  <a href="https://drag-av.github.io/media/golf.mp4"><img src="assets/golf.webp" width="49%" alt="Golf swing with the input paths of the club and an audio waveform"></a>
  <a href="https://drag-av.github.io/media/multi_balloons_xl.mp4"><img src="assets/multi_balloons_xl.webp" width="49%" alt="Two hot air balloons following crossing paths over a lake with an audio waveform"></a>
</p>

<p align="center">
  🎧 Click a preview to watch with sound · <a href="https://drag-av.github.io/#gallery">Interactive gallery</a>
</p>

## ✨ Highlights

- 🎯 **Control motion.** Start with an image and a caption. Use point trajectories to guide objects or move the camera.
- 🔊 **Generate stereo sound.** The same paths guide when sounds occur. Listen for the club strike in the golf clip. No reference audio is required.
- 🧭 **Transfer motion.** Reuse a path with a new image and prompt. [Compare the dog and fox clips](https://drag-av.github.io/#transfer).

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
## 📦 Checkpoints

- **[MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)** — Place the complete `FL2VA` folder, including `model_index.json`, under `weights/MiniMax-H3/`.
- **[DragAV ckpt](https://huggingface.co/guangzhaoli/DragAV)** — Download the adapter and its configuration from the repository root.

```bash
uv run hf download guangzhaoli/DragAV config.json DragAV.safetensors SHA256SUMS --local-dir weights/DragAV
(cd weights/DragAV && sha256sum -c SHA256SUMS)
```

<a id="inference"></a>
## 🚀 Inference

```bash
# Check the bundled inputs on CPU without weights
uv run python infer.py --demo --check-inputs

# Run one demo on a GPU
bash infer_demo.sh --id snd_basketball

# Run all 11 demos
bash infer_demo.sh
```

Find your videos in `results/demo/`. Each MP4 contains 124 frames at 704 × 384 and 24 fps, with 32 kHz stereo audio. The previews use different sampling seeds and may differ from your results.

## 📖 Citation

```bibtex
@misc{li2026dragav,
  title         = {{DragAV}: Motion-Controllable Joint Audio-Video Generation},
  author        = {Guangzhao Li and Jiaming Wang and Huayu Zheng and Qingyan Wei and
                   Xiufeng Song and Yunan Ding and Chaoyang Zhang and Xiaohong Liu},
  year          = {2026},
  eprint        = {2612.34078},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.34078}
}
```

## 🤝 Acknowledgements

DragAV builds on [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun), and [Diffusers](https://github.com/huggingface/diffusers). We thank the authors for sharing their work.

## 📄 License

The DragAV inference code is released under the [Apache License 2.0](LICENSE). This license covers the code only. Model weights, third-party dependencies and example assets are excluded.
