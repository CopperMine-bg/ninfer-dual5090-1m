# Images, video and sound

Submit media, transcribe recordings, allow remote URLs and control image reuse.

[Return to HTTP serving](https://iamwavecut.github.io/ninfer-all/docs/serving.html)

## Multimodal request

Start the server with `--vision` before sending media:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
        {"type": "text", "text": "Describe this image."}
      ]
    }],
    "max_tokens": 128
  }'
```

OpenAI image and video sources may be base64 data URLs, or HTTP(S) URLs on a server started with
[`--media-urls`](#media-urls), as this example needs.

## Sound

A model with an audio tower ([MiniCPM-o 5.5](https://iamwavecut.github.io/ninfer-all/docs/minicpm-o.html)) hears sound on a server started with
`--audio`:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "minicpm-o-5.5",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "What does the speaker ask for?"},
        {"type": "input_audio", "input_audio": {"data": "'"$(base64 -w0 question.wav)"'", "format": "wav"}}
      ]
    }]
  }'
```

- **Chat Completions.** `input_audio` holds `data` in base64 and its `format`: `wav`, `mp3` or another
  [format the server decodes](#media-formats), or `pcm16`, raw 16-bit samples of one channel at 24 kHz. `data` may
  also be a data URL or an HTTP(S) URL, as Alibaba's Qwen-Omni sends it, and vLLM's `audio_url` part
  is accepted. System, user and tool messages take sound.
- **Responses.** `input_audio` with an `audio_url` or the fields above, in messages and tool outputs;
  `format` may be `{"type": "audio/pcm", "sample_rate": 16000}`.
- **Decisions.** `/v1/systemone` takes `data:audio/...` URLs among its `files` and `input_audio` in a
  conversation, `/v1/decisions` takes `input_audio` parts.
- **Video.** A video brings its own sound track, each frame followed by what is heard until the next.
  `"mm_processor_kwargs": {"use_audio_in_video": false}` in a Chat Completions request leaves it out.
- **Length.** The model takes ten prompt tokens a second, in windows of 30 seconds that the tower
  encodes apart. `usage.prompt_tokens_details.audio_tokens` counts them.

Without `--audio`, a request with sound fails with HTTP 400 `audio_disabled`, and videos lose theirs.

### Transcription

`POST /v1/audio/transcriptions` writes down what a file says, and `POST /v1/audio/translations` says
it in English. Both take OpenAI's multipart form:

```bash
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@meeting.mp3 -F model=minicpm-o-5.5 -F language=en
```

`language` and `prompt` (the text before, for names and style) go into the instruction that the model
reads. `temperature` is 0 unless given. `response_format` is `json` or `text`, `stream=true` sends
`transcript.text.delta` and `transcript.text.done` events, and `include[]=logprobs` adds the tokens'
log probabilities. The model gives no times of the words, so `srt`, `vtt`, `verbose_json` and
`timestamp_granularities` are refused.

## Media URLs

The server fetches the HTTP(S) image, video and audio URLs of a request (Chat Completions, Responses,
Messages, `/v1/systemone` and `/v1/decisions`) only when it is started with `--media-urls SIZE`,
for example `--media-urls 20M`, or `media-urls = 20M` in a
[launch configuration file](https://iamwavecut.github.io/ninfer-all/docs/configuration.html#launch-configuration-files). SIZE is the largest file that one
URL may return: a number with the unit `K`, `M` or `G`, each a power of 1024 (`KB`, `KiB` and the
like are the same), at most `256M`. The default `0` refuses every media URL with 400
`media_urls_disabled`; data URLs need no option. A request's media together stay within 256 MiB
and `--max-request-mib`.

A fetch:

- uses HTTP or HTTPS only, verifies the server's TLS certificate and host name, and sends no
  credentials, goes through no proxy and decodes no `Content-Encoding`;
- connects only to the address that the host name resolved to, and only when that address is
  outside loopback, private, shared, link-local, documentation, benchmarking, reserved and multicast
  networks, including the IPv6 forms that carry such an IPv4 address;
- follows at most 3 redirects, checks each new address the same way, and refuses a redirect from
  HTTPS to HTTP;
- stops at SIZE bytes, 5 s without a connection, 60 s in all, or the request's deadline or
  cancellation.

A refused URL or address returns 400 `invalid_media`, a file over SIZE 400
`media_budget_exceeded`, a failed fetch 502 `media_fetch_failed` (an untrusted certificate among
them) and a timeout 504 `media_fetch_timeout`.

### Trusted certificates

HTTPS (media URLs and the [MCP relay](https://iamwavecut.github.io/ninfer-all/docs/server-endpoints.html#webui)) uses Mbed TLS 4.3.0, which every build compiles in
from its pinned release (TLS 1.2 and 1.3), so no build needs a system TLS or HTTP library. It
trusts the PEM bundle that the `SSL_CERT_FILE` environment variable names, else the certificate
directory that `SSL_CERT_DIR` names, else the system's certificates: on Windows the certificate
store, on Linux the first of `/etc/ssl/certs/ca-certificates.crt`, `/etc/pki/tls/certs/ca-bundle.crt`,
`/etc/ssl/ca-bundle.pem`, `/etc/pki/tls/cacert.pem` and `/etc/ssl/cert.pem` that exists (else the
first of the directories `/etc/ssl/certs`, `/etc/pki/tls/certs` and `/usr/share/ca-certificates`).
The container images install Ubuntu's or Debian's `ca-certificates`. A host without any of these
needs `SSL_CERT_FILE`.

## Media formats

Linux builds, the Linux archives and the container images contain FFmpeg 9.0.2, built with only
these formats ([`cmake/NinferFFmpeg.cmake`](../cmake/NinferFFmpeg.cmake)):

| Media | Formats |
|---|---|
| Images | JPEG, PNG, WebP, BMP, GIF, PPM, PGM, PBM |
| Video containers | MP4, MOV, WebM, Matroska, animated GIF |
| Video codecs | H.264, HEVC, AV1, VP8, VP9, MPEG-4 Part 2 |
| Sound containers | WAV, W64, AIFF, AU, CAF, MP3, FLAC, Ogg, AAC (ADTS), AMR, M4A, and the video containers |
| Sound codecs | PCM, A-law, mu-law, MP1, MP2, MP3, AAC, ALAC, FLAC, Opus, Vorbis, AMR |

Sound of any rate and number of channels is mixed to one channel and resampled to the tower's rate. A file in another format returns HTTP 400 `invalid_media`.
`tests/test_media_decode.cpp` and `tests/test_media_sound.cpp` decode a sample of each listed format
and refuse AVI, FFV1 video in Matroska and TIFF. The Windows archives decode through the FFmpeg DLLs they ship, which come from
vcpkg and read more formats; PNG images decode without FFmpeg there. On every build a file must hold
its own pixels: a playlist or another text that names files or addresses gets the same HTTP 400.

A JPEG, PNG or WebP image with an Exif orientation reaches the model upright, as a viewer shows it.
A transparent image or animation reaches it over white, on every platform. Colors stored at half
resolution (4:2:0 and 4:2:2 in JPEG, WebP and video) are interpolated between their samples, as Pillow
does, and video is converted with the color matrix and range it states.

Text and media requests use one complete-prompt context contract. After chat-template rendering and
media-token expansion, the result must fit Engine `--max-context`. The Vision tower encodes a
prompt's items one at a time, so their merged tokens together are bounded only by the context;
`--vision-max-merged` bounds one item. A prompt's prepared patches all stay referenced until its
tower has run, so together they take at most `--media-live-mib` (2 GiB holds about 170,000 merged
Qwen tokens). There is no fixed image/video item-count limit: item count is admitted through
aggregate source-byte, decoded-pixel, context and live-memory budgets.

### Small images

An image reaches the Vision tower at its own size unless the model's processor enlarges it, so a
small screenshot takes few merged tokens and its small text and buttons are hard to read.
`--vision-min-merged N` enlarges an image of fewer than `N` merged tokens to about `N`, aspect kept,
within `--vision-max-merged` and the model's own bound. The default 0 keeps the model's size. Images
at `detail: low` and videos keep their sizes; Gemma 4 takes the next of its budgets 70, 140, 280,
560, 1120. The added tokens are prompt tokens: they take context and prompt time.

Qwen3.6-35B-A3B on an RTX 5070 with its experts in RAM, pictures of 448 x 320 pixels: 24 with seven
random codes each in letters of 7 to 9 pixels, 24 with a letter of 10 pixels to point at, no
thinking, 2026-12-26:

| `--vision-min-merged` | Prompt tokens | First token (median) | Codes read | Letters within 8 pixels | Median error |
|---:|---:|---:|---:|---:|---:|
| 0 | 170 | 0.41 s | 49.4% | 4 of 24 | 13.8 px |
| 512 | 570 | 0.60 s | 81.0% | 19 of 24 | 4.8 px |
| 1024 | 1,094 | 0.76 s | 85.1% | 23 of 24 | 2.0 px |

### Adaptive video geometry

`--vision-adaptive-video` (off by default) enables resource-bounded native video geometry on
Qwen4 and Qwen3.8-Flash-Next. It keeps the checkpoint's sampling and timestamps, scales the
spatial area on the 32-pixel grid, and caps each two-frame group at half of
`--vision-max-merged`. The clip's merged-token budget is also bounded by 75% of the configured
context and the live-media capacity; aggregate request admission still applies. Selected frames
are resized before retaining them, and immutable patch-buffer views split the clip into native
execution items that fit the existing Vision workspace. The sampled source-work limit for this
mode is 8 Gi-pixels; encoded-media and HTTP limits stay unchanged. Images and other model
families retain their existing preprocessing. This option changes spatial detail and token
counts; it does not promise identical model output to checkpoint geometry.

### Vision embedding cache

The server keeps the tower's BF16 output for each image and each video unit in RAM and reuses it in
later requests, whatever text surrounds the media and wherever they stand in the prompt. Every
family with a Vision tower does this, with the tower resident, streamed or on CPU threads. It is on
with `--vision`; `--no-vision-embedding-cache` turns it off.

An entry belongs to the loaded tower and is keyed by the media's SHA-256 with its preprocessing,
its grid and the rows it covers. A miss runs the usual encoder and copies the output into the
[prepared media cache](#prepared-media-cache), if it fits both byte limits; the copy counts against
the live limit until the last reference is released. `--media-cache-mib 0` disables reuse. Entries
end when they are evicted or the engine exits.

Vision seconds of a request on one RTX 3090, where a 1,280x960 image comes first, returns under
another prompt, returns beside a new 640x480 one, and returns with two more seen before. Outputs
and log probabilities were the same with the cache off and on:

| model, tower | first image | same image, new prompt | one known, one new | three known |
|---|---:|---:|---:|---:|
| Qwen3.8-27B, resident | 0.160 | 0.159 → 0.000 | 0.194 → 0.036 | 0.283 → 0.000 |
| Qwen3.8-27B, overlay | 0.227 | 0.204 → 0.000 | 0.303 → 0.152 | 0.443 → 0.000 |
| Qwen4-35B-A3B, resident | 0.139 | 0.138 → 0.001 | 0.168 → 0.030 | 0.247 → 0.001 |
| Qwen4-35B-A3B, overlay | 0.151 | 0.147 → 0.001 | 0.224 → 0.071 | 0.307 → 0.001 |
| Qwen3.6-35B-A3B, resident | 0.171 | 0.155 → 0.000 | 0.192 → 0.034 | 0.280 → 0.000 |
| Gemma 4 26B, resident | 0.081 | 0.073 → 0.000 | 0.147 → 0.073 | 0.218 → 0.000 |
| Inkling 2 Mini, resident | 0.129 | 0.062 → 0.000 | 0.078 → 0.016 | 0.099 → 0.000 |
| DeepSeek-V4.1 Coder, resident | 0.266 | 0.205 → 0.000 | 0.244 → 0.037 | 0.304 → 0.000 |
| Mistral 5 Nano, resident | 0.505 | 0.494 → 0.001 | 0.604 → 0.109 | 0.760 → 0.004 |
| Mistral 5 Nano, overlay | 0.518 | 0.499 → 0.001 | 0.629 → 0.131 | 0.789 → 0.004 |
| Muse Glimmer 1.5 30B, resident | 0.680 | 0.610 → 0.002 | 0.758 → 0.152 | 1.001 → 0.005 |

DeepSeek-V4.1 (the 1017 Coder, IQ2_XXS) ran with host experts and without its Engram table.
Mistral 5 Nano ran with host experts; its tower encodes the 1,280x960 image to 1,610 tokens. Its
replies, 24 tokens of reasoning, were the same with the cache off and on; its responses carried
no log probabilities. Muse Glimmer's tower encodes the 1,280x960 image to 1,530 tokens in 50
blocks of width 1,536. With `--vision-residency overlay`, its block matrices occupy
2,206 MiB of pinned memory and an 88 MiB device window. On an RTX 5090, encoding a 486-row
image took 82.1 ms with the overlay and 82.5 ms with the resident tower.

On CPU threads an image costs seconds, and a repeated one nothing: 4.46 s against 0.00 s for
Qwen3.6-35B-A3B's 256-token one.

### Prepared media cache

Media cache misses run as independent decode → resize → BF16-pack tasks on a bounded host worker
pool. Prepared payloads are keyed by SHA-256 of the acquired bytes plus modality and applicable
preprocessing settings (including the adaptive video geometry policy), so repeated media
in later requests reuses the exact immutable BF16 patch input; concurrent identical misses use one
single-flight build. `--media-cache-mib` bounds LRU-retained payloads, while
`--media-live-mib` bounds every cache-, request-, or runtime-referenced payload. Cache eviction does
not invalidate a request reference, and live bytes are returned only when the final reference is
released. Requests preparing media hold, in arrival order, the most patch bytes their parts may take
(each image at its resize bound, each video at its clip budget in adaptive mode or one item's
budget otherwise), together at most `--media-live-mib`, so
concurrent partial builds cannot deadlock the memory account. A prompt without media does not wait
for them.

An expanded prompt beyond `--max-context` returns HTTP 400 `context_length_exceeded` with its
[token count and the limit](https://iamwavecut.github.io/ninfer-all/docs/chat-completions.html#openai-chat-completions). A prompt whose text
alone is too long is refused before its media are prepared, and its count is the text's ("at least"
so many tokens). A media preprocessing resource rejection,
such as prepared patches beyond `--media-live-mib`, returns HTTP 400 `media_budget_exceeded`.
HTTP 413 `request_too_large` means the body exceeded `--max-request-mib` before JSON parsing.
For a compressed System One request, the limit applies to both the encoded and decoded body.
