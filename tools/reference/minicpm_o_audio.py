"""FP64 reference of MiniCPM-o 5.5's audio tower (Whisper's encoder with block-causal attention and
the projector into the text model) over the release's safetensors.

A transcription of the release's MiniCPMWhisperEncoder and get_audio_embedding for golden values,
independent of the engine's kernels. Two convolutions of kernel 3 (strides 1 and 2) with the erf
GELU; the learned positions; per block x += attention(LN(x)) and x += fc2(gelu(fc1(LN(x)))), where
an encoder frame attends to its own second of sound and all before it; a last LayerNorm. The
projector is linear2(relu(linear1(x))), and audio_pool_step of its rows average into one prompt
position. Every value is FP64 over the checkpoint's BF16 values.

    python3.11 -m tools.reference.minicpm_o_audio --checkpoint DIR \\
        --mel mel.bin --windows windows.json --out reference.bin

`--mel` holds the engine's input, BF16 words [frames, mel bins] of each window in turn; `--windows`
is a JSON list of their frame counts; `--out` receives the rows [positions, text hidden] as raw FP64.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from tools.convert.sources.safetensors import SafetensorsSource

from .deepseek_v41_vision import bf16_words, gelu_erf


class Tower:
    def __init__(self, store: SafetensorsSource) -> None:
        config = store.config["audio_config"]
        self.store, self.cache = store, {}
        self.depth, self.heads = config["encoder_layers"], config["encoder_attention_heads"]
        self.bins = config["num_mel_bins"]
        self.pool = store.config["audio_pool_step"]
        self.block = round(store.config["audio_chunk_length"] * 50)

    def value(self, name: str) -> np.ndarray:
        if name not in self.cache:
            shape = self.store.describe(name).shape
            values = self.store.read_flat(name, 0, math.prod(shape))
            self.cache[name] = values.double().numpy().reshape(shape)
        return self.cache[name]

    def linear(self, x: np.ndarray, name: str) -> np.ndarray:
        y = x @ self.value(name + ".weight").T
        return y + self.value(name + ".bias") if self.store.has(name + ".bias") else y

    def norm(self, x: np.ndarray, name: str) -> np.ndarray:
        x = x - x.mean(axis=-1, keepdims=True)
        x = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)
        return x * self.value(name + ".weight") + self.value(name + ".bias")

    def convolve(self, x: np.ndarray, name: str, stride: int) -> np.ndarray:
        """x [frames, channels]; a frame of zeros on each side."""
        weight = self.value(name + ".weight")
        padded = np.pad(x, ((1, 1), (0, 0)))
        starts = np.arange(0, len(x), stride)
        reads = np.stack([padded[starts + tap] for tap in range(3)], axis=-1)
        return gelu_erf(np.einsum("tck,ock->to", reads, weight) + self.value(name + ".bias"))

    def attention(self, x: np.ndarray, name: str) -> np.ndarray:
        rows, hidden = x.shape
        q, k, v = (
            self.linear(x, f"{name}.{role}_proj").reshape(rows, self.heads, -1).transpose(1, 0, 2)
            for role in "qkv"
        )
        scores = q @ k.transpose(0, 2, 1) / math.sqrt(hidden // self.heads)
        blocks = np.arange(rows) // self.block
        scores = np.where(blocks[None, :] <= blocks[:, None], scores, -np.inf)
        scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
        out = scores / scores.sum(axis=-1, keepdims=True) @ v
        return self.linear(out.transpose(1, 0, 2).reshape(x.shape), name + ".out_proj")

    def window(self, mel: np.ndarray) -> np.ndarray:
        x = self.convolve(self.convolve(mel, "apm.conv1", 1), "apm.conv2", 2)
        x = x + self.value("apm.embed_positions.weight")[: len(x)]
        for i in range(self.depth):
            p = f"apm.layers.{i}."
            x = x + self.attention(self.norm(x, p + "self_attn_layer_norm"), p + "self_attn")
            x = x + self.linear(
                gelu_erf(self.linear(self.norm(x, p + "final_layer_norm"), p + "fc1")), p + "fc2"
            )
        p = "audio_projection_layer."
        x = self.linear(self.norm(x, "apm.layer_norm"), p + "linear1")
        x = self.linear(np.maximum(x, 0.0), p + "linear2")
        positions = len(x) // self.pool
        return x[: positions * self.pool].reshape(positions, self.pool, -1).mean(axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--mel", required=True, type=Path)
    parser.add_argument("--windows", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with SafetensorsSource(args.checkpoint) as store:
        tower = Tower(store)
        mel = bf16_words(np.fromfile(args.mel, dtype="<u2").reshape(-1, tower.bins))
        windows, begin = json.loads(args.windows.read_text()), 0
        rows = []
        for frames in windows:
            rows.append(tower.window(mel[begin : begin + frames]))
            begin += frames
        if begin != len(mel):
            raise ValueError("the windows do not cover the mel frames")
    out = np.concatenate(rows)
    print(f"rows {out.shape}, mean |v| {np.abs(out).mean():.6g}")
    out.astype("<f8").tofile(args.out)


if __name__ == "__main__":
    main()
