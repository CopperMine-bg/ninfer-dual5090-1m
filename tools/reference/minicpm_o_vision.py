"""FP64 reference of MiniCPM-o 5.5's vision tower (the SigLIP blocks, the window merger after block
insert_layer_id, and the merger into the text model) over the release's safetensors.

A transcription of the release's tower (transformers' MiniCPMV4_7VisionModel and MiniCPMV4_7Merger
with two merges) for golden values, independent of the engine's kernels and of its patch order: every
tile is computed as its raster grid of patches. The patch projection with its bias; the learned
position of bucket floor(i * 70 / n) on each axis; per block x += attention(LN(x)) and
x += fc2(gelu_tanh(fc1(LN(x)))), separate Q, K and V with biases, softmax attention with scale
1 / sqrt(D) over the tile. The window merger attends within each 2 x 2 window, then takes it to one
row: its mean plus fc2(gelu_tanh(fc1(LN(the four rows joined)))). After the last block a LayerNorm,
and each 2 x 2 window joined again: LN, fc1, the erf GELU and fc2 into the text width. Every value is
FP64 over the checkpoint's BF16 values.

    python3.11 -m tools.reference.minicpm_o_vision --checkpoint DIR \\
        --patches patches.bin --grids grids.json --out reference.bin

`--patches` holds the engine's input, BF16 words [patches, 640]: a patch's values (channel, y, x) with
x fastest and zeros behind them, tile by tile, in a tile the 4 x 4 cells row by row, in a cell its 2 x 2
squares and in a square its patches likewise. `--grids` is a JSON list of [tiles, h, w] in patches;
`--out` receives the rows [cells, text hidden] as raw FP64.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from tools.convert.sources.safetensors import SafetensorsSource

from .deepseek_v41_vision import bf16_words, gelu_erf
from .hy4_flash_vision import gelu_tanh

CELL = 4


def raster(h: int, w: int) -> np.ndarray:
    """The engine's place of each patch of an h x w tile, row by row."""
    y, x = np.mgrid[0:h, 0:w]
    cells = (y // CELL) * (w // CELL) + x // CELL
    squares = (y % CELL // 2) * 2 + x % CELL // 2
    return (cells * CELL * CELL + squares * 4 + (y % 2) * 2 + x % 2).reshape(-1)


def windows(x: np.ndarray, h: int, w: int) -> np.ndarray:
    """Rows [h * w, n] as [windows, 4, n], 2 x 2 windows and their rows row by row."""
    return (x.reshape(h // 2, 2, w // 2, 2, -1).transpose(0, 2, 1, 3, 4)
            .reshape(h * w // 4, 4, -1))


class Tower:
    def __init__(self, store: SafetensorsSource) -> None:
        config = store.config["vision_config"]
        self.store, self.cache = store, {}
        self.depth, self.heads = config["num_hidden_layers"], config["num_attention_heads"]
        self.insert, self.eps = config["insert_layer_id"], config["layer_norm_eps"]
        self.side = config["image_size"] // config["patch_size"]

    def value(self, name: str) -> np.ndarray:
        if name not in self.cache:
            shape = self.store.describe(name).shape
            values = self.store.read_flat(name, 0, math.prod(shape))
            self.cache[name] = values.double().numpy().reshape(shape)
        return self.cache[name]

    def linear(self, x: np.ndarray, name: str) -> np.ndarray:
        return x @ self.value(name + ".weight").T + self.value(name + ".bias")

    def norm(self, x: np.ndarray, name: str) -> np.ndarray:
        x = x - x.mean(axis=-1, keepdims=True)
        x = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.eps)
        return x * self.value(name + ".weight") + self.value(name + ".bias")

    def attention(self, x: np.ndarray, name: str) -> np.ndarray:
        """x [segments, rows, hidden]: each segment's rows attend to each other."""
        segments, rows, hidden = x.shape
        q, k, v = (
            self.linear(x, f"{name}.{role}_proj").reshape(segments, rows, self.heads, -1)
            .transpose(0, 2, 1, 3)
            for role in "qkv"
        )
        scores = q @ k.transpose(0, 1, 3, 2) / math.sqrt(hidden // self.heads)
        scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
        out = scores / scores.sum(axis=-1, keepdims=True) @ v
        return self.linear(out.transpose(0, 2, 1, 3).reshape(x.shape), name + ".out_proj")

    def tile(self, patches: np.ndarray, h: int, w: int) -> np.ndarray:
        kernel = self.value("vpm.embeddings.patch_embedding.weight")
        x = patches @ kernel.reshape(len(kernel), -1).T
        x = x + self.value("vpm.embeddings.patch_embedding.bias")
        rows, columns = np.arange(h) * self.side // h, np.arange(w) * self.side // w
        places = (rows[:, None] * self.side + columns[None]).reshape(-1)
        x = x + self.value("vpm.embeddings.position_embedding.weight")[places]
        for i in range(self.depth):
            p = f"vpm.encoder.layers.{i}."
            x = x + self.attention(self.norm(x, p + "layer_norm1")[None], p + "self_attn")[0]
            x = x + self.linear(
                gelu_tanh(self.linear(self.norm(x, p + "layer_norm2"), p + "mlp.fc1")), p + "mlp.fc2"
            )
            if i == self.insert:
                p = "vpm.vit_merger."
                x = windows(x, h, w)
                x = x + self.attention(self.norm(x, p + "layer_norm1"), p + "self_attn")
                joined = self.norm(x.reshape(len(x), -1), p + "pre_norm")
                x = x.mean(axis=1) + self.linear(
                    gelu_tanh(self.linear(joined, p + "linear_1")), p + "linear_2"
                )
                h, w = h // 2, w // 2
        x = windows(self.norm(x, "vpm.post_layernorm"), h, w)
        p = "resampler.mlp.0."
        x = self.norm(x.reshape(len(x), -1), p + "pre_norm")
        return self.linear(gelu_erf(self.linear(x, p + "linear_1")), p + "linear_2")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--patches", required=True, type=Path)
    parser.add_argument("--grids", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with SafetensorsSource(args.checkpoint) as store:
        tower = Tower(store)
        features = 3 * store.config["vision_config"]["patch_size"] ** 2
        words = np.fromfile(args.patches, dtype="<u2").reshape(-1, -(-features // 64) * 64)
        if words[:, features:].any():
            raise ValueError("the values behind a patch's own are not zero")
        patches, rows, begin = bf16_words(words[:, :features]), [], 0
        for tiles, h, w in json.loads(args.grids.read_text()):
            order = raster(h, w)
            for _ in range(tiles):
                rows.append(tower.tile(patches[begin : begin + h * w][order], h, w))
                begin += h * w
        if begin != len(patches):
            raise ValueError("the grids do not cover the patches")
    out = np.concatenate(rows)
    print(f"rows {out.shape}, mean |v| {np.abs(out).mean():.6g}")
    out.astype("<f8").tofile(args.out)


if __name__ == "__main__":
    main()
