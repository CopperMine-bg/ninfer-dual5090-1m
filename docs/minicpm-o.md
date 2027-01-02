# MiniCPM-o 5.5

[MiniCPM-o 5.5](https://huggingface.co/openbmb/MiniCPM-o-5_5) is OpenBMB's omni-modal model
(`MiniCPMO`, released on 2026-12-31 under Apache-2.0). Its text model has the mathematics and shapes of
Qwen3.6-35B-A3B, so NInfer runs it with that family's executor: expert placements, KV formats, CUDA
Graphs, concurrency, prefix reuse, tensor parallelism and pipeline stages as
[Qwen3.5-core models](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#where-to-keep-moe-experts).
The engine reads text, images, video and sound. Speech output is not available, nor is an MTP head:
the release holds no MTP weights.

## Convert

Download [openbmb/MiniCPM-o-5_5](https://huggingface.co/openbmb/MiniCPM-o-5_5) (72 GB) and run:

```bash
python3.11 -m tools.convert --model /path/to/MiniCPM-o-5_5 --recipe minicpm_o_5_5 \
  --components text,vision,audio --proposal --out models/minicpm-o-5_5.ninfer
```

The recipe gives the text the formats of `qwen3_6_35b_a3b`: routed experts Q4 with `down` in Q5 or Q6,
other projections and the token table Q8, the output head Q6. The vision and audio towers keep the
release's BF16. The release cuts its vocabulary matrices at 248,168 rows; the converter appends zero rows up to the base
model's 248,320, which the head's layouts and the drafters of Qwen3.6-35B-A3B have.

## Run

```bash
ninfer-serve models/minicpm-o-5_5.ninfer --vision --audio --max-context 32768 --port 8080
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
  spread over it. With `--audio` the clip's sound goes with its frames (below).
- **Positions.** The three rotary axes place a picture's slices on one canvas, as the release's `mrope_canvas.py` does.
- **The tower.** 27 SigLIP blocks of width 1152. After block 6 each 2 x 2 window of patches becomes
  one, and after the last block 2 x 2 of those become one prompt position. It stays on the GPU, in
  pinned memory (`--vision-residency overlay`) or on CPU threads (`cpu`), as
  [Qwen's tower](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html).

## Sound

[Requests carry sound](https://iamwavecut.github.io/ninfer-all/docs/media.html#sound) as
`input_audio` parts, as the track of a video, or as the file of a
[transcription](https://iamwavecut.github.io/ninfer-all/docs/media.html#transcription).

- **Preparation.** The sound becomes one channel at 16 kHz and 80 log-mel bins a 10 ms frame, in windows
  of up to 30 seconds. Ten prompt positions hold one second.
- **The tower.** Whisper's encoder of 24 blocks of width 1024, in which a frame attends to its own second and
  all before it, then a projector and the mean of each five frames. It follows `--vision-residency`.
- **Video with sound.** Each frame is followed by the sound up to the next one, with no line breaks
  between them. The windows run over the whole track, so a frame's sound knows what came before it.
  `"use_audio_in_video": false` on the part leaves the track out.
- **Answers.** The answer to a conversation with sound starts with the release's marker of a spoken answer
  (`<|tts_bos|>`), as the release's `chat` does: the model then writes what one says aloud.
  `"chat_template_kwargs": {"use_tts_template": false}` asks for a written one. An answer with
  thinking has no marker.
- **Several sounds.** Each `input_audio` part is encoded on its own. The release joins the sounds of
  one message before its encoder.

## Prompts

The artifact carries a chat template for the release's serialization with typed content parts, tool definitions and calls
in Qwen's XML form, and thinking. The tokenizer splits text as Qwen2 does: a combining mark belongs to no word.
Token ids and positions equal those of the release's processor for text, tools, thinking, pictures, video frames and sound.
