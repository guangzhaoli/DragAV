# Demo gallery

Run `bash infer_demo.sh --id snd_basketball` from the repository root. Supply multiple IDs after `--id` to select several demos, or omit it to run all 11 with the [DragAV ckpt](https://huggingface.co/guangzhaoli/DragAV).

The [project page](https://drag-av.github.io/#examples) plays the generated videos alongside the input trajectories. Some previews come from earlier checkpoints, so new outputs may differ.

| ID | First frame | Preview | Points |
| --- | --- | --- | ---: |
| `snd_basketball` | [PNG](frames/snd_basketball.png) | [Basketball bounce](https://drag-av.github.io/media/snd_basketball.mp4) | 1655 |
| `golf` | [PNG](frames/golf.png) | [Golf swing](https://drag-av.github.io/media/golf.mp4) | 319 |
| `ap_heli` | [PNG](frames/ap_heli.png) | [Approaching helicopter](https://drag-av.github.io/media/ap_heli.mp4) | 1655 |
| `snd_drum` | [PNG](frames/snd_drum.png) | [Snare drum](https://drag-av.github.io/media/snd_drum.mp4) | 1655 |
| `multi_balloons_xl` | [PNG](frames/multi_balloons_xl.png) | [Two balloons](https://drag-av.github.io/media/multi_balloons_xl.mp4) | 1655 |
| `rl_handstand_monk` | [PNG](frames/rl_handstand_monk.png) | [Handstand transfer](https://drag-av.github.io/media/rl_handstand_monk.mp4) | 1655 |
| `pan_beach_xl` | [PNG](frames/pan_beach_xl.png) | [Beach pan](https://drag-av.github.io/media/pan_beach_xl.mp4) | 1655 |
| `dolly_tulip_l` | [PNG](frames/dolly_tulip_l.png) | [Tulip dolly zoom](https://drag-av.github.io/media/dolly_tulip_l.mp4) | 1655 |
| `roll_ship_l` | [PNG](frames/roll_ship_l.png) | [Ship roll](https://drag-av.github.io/media/roll_ship_l.mp4) | 1655 |
| `zoom_palace_xl` | [PNG](frames/zoom_palace_xl.png) | [Palace zoom](https://drag-av.github.io/media/zoom_palace_xl.mp4) | 1655 |
| `obj_heli_fly` | [PNG](frames/obj_heli_fly.png) | [Helicopter takeoff](https://drag-av.github.io/media/obj_heli_fly.mp4) | 1655 |

Sampling uses the base seed plus 700000 and the zero-based row in `cases.jsonl`. Selecting a subset preserves the seed for each demo.

The files in `tracks/` contain `tracks_xy` in 704 × 384 pixel coordinates, `valid` for each frame and point, and a fixed `color_ids` vector. Input points are fixed independently of the noise seed.
