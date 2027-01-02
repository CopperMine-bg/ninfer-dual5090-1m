# MiniCPM-o 5.5

[MiniCPM-o 5.5](https://huggingface.co/openbmb/MiniCPM-o-5_5) is OpenBMB's omni-modal model
(`MiniCPMO`, released on 2026-12-31 under Apache-2.0). Its text model has the mathematics and shapes of
Qwen3.6-35B-A3B, so NInfer runs it with that family's executor: expert placements, KV formats, CUDA
Graphs, concurrency, prefix reuse, tensor parallelism and pipeline stages as
[Qwen3.5-core models](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#where-to-keep-moe-experts).
The engine reads text, images and video frames. Audio input, speech and the release's MTP head are not
available: the release holds no MTP weights, and a file converted here leaves the audio parts out.

## Convert

Download [openbmb/MiniCPM-o-5_5](https://huggingface.co/openbmb/MiniCPM-o-5_5) (72 GB) and run:

```bash
python3.11 -m tools.convert --model /path/to/MiniCPM-o-5_5 --recipe minicpm_o_5_5 \
  --components text,vision --proposal --out models/minicpm-o-5_5.ninfer
```

The recipe gives the text the formats of `qwen3_6_35b_a3b`: routed experts Q4 with `down` in Q5 or Q6,
other projections and the token table Q8, the output head Q6. The vision tower keeps the release's
BF16. The release cuts its vocabulary matrices at 248,168 rows; the converter appends zero rows up to the base
model's 248,320, which the head's layouts and the drafters of Qwen3.6-35B-A3B have.

## Run

```bash
ninfer-serve models/minicpm-o-5_5.ninfer --vision --max-context 32768 --port 8080
```

The release's generation defaults apply where a request names none: temperature 0.6, top-k 20, top-p 0.95. Thinking is off
unless the request turns it on (`"chat_template_kwargs": {"enable_thinking": true}`).

## Images and video

- **Images.** A picture becomes a thumbnail of about 448 x 448 pixels, aspect kept, and, where it is
  larger, up to nine slices of about that size in the grid nearest its aspect. Each tile takes up
  to 64 prompt positions, so a large picture takes at most 640 and 20 markers. `detail: low` keeps the thumbnail alone.
  `--vision-max-merged` lowers the number of slices, then the thumbnail's size; `--vision-min-merged`
  slices a small picture as if it were larger.
- **Video.** One frame a second, each a thumbnail; a clip longer than 64 seconds gives 64 frames
  spread over it. Sound tracks are ignored.
- **Positions.** The three rotary axes place a picture's slices on one canvas, as the release's `mrope_canvas.py` does.
- **The tower.** 27 SigLIP blocks of width 1152. After block 6 each 2 x 2 window of patches becomes
  one, and after the last block 2 x 2 of those become one prompt position. It stays on the GPU, in
  pinned memory (`--vision-residency overlay`) or on CPU threads (`cpu`), as
  [Qwen's tower](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html).

## Prompts

The artifact carries a chat template for the release's serialization with typed content parts, tool definitions and calls
in Qwen's XML form, and thinking. The tokenizer splits text as Qwen2 does: a combining mark belongs to no word.
Token ids and positions equal those of the release's processor for text, tools, thinking, pictures and video frames.
