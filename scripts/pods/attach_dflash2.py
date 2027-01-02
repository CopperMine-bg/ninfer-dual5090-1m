#!/usr/bin/env python3
"""Append a DFlash2 drafter to a Qwen4Exp target (Qwen3.8-Flash-Next, Qwen4-35B-A3B) unchanged.

From a llama.cpp GGUF (``--gguf``), every drafter matrix keeps its ggml blocks as stored
(``gguf_blocks_v1``); the norms and the convolution bases, F32 words in the GGUF whose values are
BF16, become BF16 words (a value that is not BF16 is refused). The selector reads its two codebooks
as Q4_0 rows or BF16 words; ``--codebooks-gguf`` takes them from a Q4_0 GGUF of the same drafter
where ``--gguf`` stores another type (Q8_0). From an SGLang safetensors release
(``--safetensors``, RadixArk's Qwen4-35B-A3B drafter), every tensor keeps its BF16 words, or
``--matrix-format q8_0`` or ``q4_0`` stores the projections as ggml Q8_0 or Q4_0 blocks
(quantize_row_q8_0_ref, quantize_row_q4_0_ref). ``--orbitquant FOLDER`` takes the projections that an
OrbitQuant calibration of the drafter holds, STQ tiles and row norms bit for bit, under their names
here (``dflash2/layers/0/mlp/down``, docs/weight-conversion.md), and ``--matrix-format`` the others.
The selector's codebooks stay BF16 unless ``--codebook-format q4_0`` stores their rows as Q4_0 blocks.
Each layer's context K/V projections share the block's own K/V objects, as in the official recipe, and
the drafter invokes the target's output head with the activation contract the target declares for its
own final hidden state. The component's config is the release's ``config.json``, checked against the
target's text geometry, with the feature the drafter reads at its taps (``--target-feature``): the mean
of a tapped layer's streams for a GGUF release (incoai's Flash-Next drafter) or a configuration that
sets ``stream_mean`` (Dyluhn's Agnes-3.1-Pro drafter), the next layer's attention read of them for
another SGLang release (as SGLang serves RadixArk's Qwen4-35B-A3B drafter). The engine keeps a window
of context for each layer, so a release whose layers attend to the whole text (version 15 of Prexon's
Qwen4-35B-A3B drafter) needs ``--window``: 2,048 or 4,096 tokens.
"""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.pods.attach_mtp import spec, verify_copy
from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorSpec
from tools.artifact.writer import ArtifactWriter
from tools.artifact.formats import GGUF_Q4_0, GGUF_Q8_0
from tools.artifact.layouts import TRELLIS_TILE_ROWS, trellis_tiles_geometry
from tools.convert.gguf_blocks import quantize_q4_0, quantize_q8_0
from tools.convert.orbitquant import input_basis
from tools.convert.qwen3_5 import draft_config
from tools.convert.recipe import default_layout
from tools.convert.sources.gguf import BLOCK_FORMATS, TYPE_F32, GGUFFile
from tools.convert.sources.orbitquant import StqFolder

PREFIX = "dflash2-import/"

# The selector's two codebooks in a GGUF release.
CODEBOOKS = ("selector_predecessor.weight", "selector_successor.weight")

# Logical parameter (after "dflash2/") -> GGUF tensor, the drafter-wide tensors.
GLOBAL = {
    "feature_projection": "fc.weight",
    "context_norm": "enc.output_norm.weight",
    "final_norm": "output_norm.weight",
    "candidate_selector/hidden_projection": "selector_hidden.weight",
    "candidate_selector/predecessor_codebook": "selector_predecessor.weight",
    "candidate_selector/successor_codebook": "selector_successor.weight",
}
# Logical parameter (after "dflash2/layers/{l}/") -> GGUF tensor (after "blk.{l}.").
LAYER = {
    "input_norm": "attn_norm.weight",
    "post_attention_norm": "ffn_norm.weight",
    "attention/query": "attn_q.weight",
    "attention/key": "attn_k.weight",
    "attention/value": "attn_v.weight",
    "attention/output": "attn_output.weight",
    "attention/query_norm": "attn_q_norm.weight",
    "attention/key_norm": "attn_k_norm.weight",
    "mlp/gate": "ffn_gate.weight",
    "mlp/up": "ffn_up.weight",
    "mlp/down": "ffn_down.weight",
    "attention_conv/base_kernel": "attn_conv_base",
    "attention_conv/kernel_projection": "attn_conv_proj.weight",
    "mlp_conv/base_kernel": "ffn_conv_base",
    "mlp_conv/kernel_projection": "ffn_conv_proj.weight",
}

# The same parameters in an SGLang safetensors release (DFlash2DraftModel).
ST_GLOBAL = {
    "feature_projection": "fc.weight",
    "context_norm": "hidden_norm.weight",
    "final_norm": "norm.weight",
    "candidate_selector/hidden_projection": "candidate_selector.hidden_projection.weight",
    "candidate_selector/predecessor_codebook": "candidate_selector.predecessor_codebook",
    "candidate_selector/successor_codebook": "candidate_selector.successor_codebook",
}
ST_LAYER = {
    "input_norm": "input_layernorm.weight",
    "post_attention_norm": "post_attention_layernorm.weight",
    "attention/query": "self_attn.q_proj.weight",
    "attention/key": "self_attn.k_proj.weight",
    "attention/value": "self_attn.v_proj.weight",
    "attention/output": "self_attn.o_proj.weight",
    "attention/query_norm": "self_attn.q_norm.weight",
    "attention/key_norm": "self_attn.k_norm.weight",
    "mlp/gate": "mlp.gate_proj.weight",
    "mlp/up": "mlp.up_proj.weight",
    "mlp/down": "mlp.down_proj.weight",
    "attention_conv/base_kernel": "attention_conv.base_kernel",
    "attention_conv/kernel_projection": "attention_conv.kernel_projection.weight",
    "mlp_conv/base_kernel": "mlp_conv.base_kernel",
    "mlp_conv/kernel_projection": "mlp_conv.kernel_projection.weight",
}
ST_CODEBOOKS = tuple(ST_GLOBAL[f"candidate_selector/{side}_codebook"]
                     for side in ("predecessor", "successor"))


class Tables:
    """A rotated basis's tables as objects: the target's own where it has the same, or new ones."""

    def __init__(self, base):
        self.ids, self.data, self.specs = {}, {}, []
        objects = {obj.id: obj for obj in base.objects}
        for use in base.uses:
            for role, item in use.get("auxiliaries", {}).items():
                obj = objects.get(item.get("object"))
                if role.startswith("rpbh_") and obj is not None:
                    self.ids.setdefault((role, obj.format, tuple(obj.shape)), []).append(obj.id)
        self.ids = {key: sorted(set(ids)) for key, ids in self.ids.items()}

    def use(self, basis, read):
        """The ``auxiliaries`` of a Use over ``basis``; ``read(id)`` gives a target object's bytes."""
        out = {}
        for role, value in basis.items():
            ids = self.ids.setdefault((role, value.format, tuple(value.shape)), [])
            found = next((i for i in ids if self.data.get(i) == value.data or
                          (i not in self.data and read(i) == value.data)), None)
            if found is None:
                found = f"{PREFIX}basis/{role}/{len(self.specs)}"
                self.specs.append(TensorSpec(found, tuple(value.shape), value.format,
                                             default_layout(value.format)))
                self.data[found] = value.data
                ids.append(found)
            out[role] = {"object": found}
        return out

    def iter_object(self, object_id):
        yield self.data[object_id]


def geometry(config, target):
    """Each parameter's row-major shape and the activations its Uses name."""
    h, d = target["hidden_size"], config["head_dim"]
    q, k = config["num_attention_heads"] * d, config["num_key_value_heads"] * d
    i, draft = config["intermediate_size"], config["dflash_config"]
    taps, groups = draft["conv_kernel_size"], h // draft["conv_group_size"]
    n = "dflash2/"
    out = {
        n + "feature_projection": ((h, len(draft["target_layer_ids"]) * h), (n + "target_features",)),
        n + "context_norm": ((h,), ()),
        n + "final_norm": ((h,), ()),
        n + "candidate_selector/hidden_projection": ((draft["selector_rank"], h), (n + "final_hidden",)),
        n + "candidate_selector/predecessor_codebook": ((target["vocab_size"], draft["selector_rank"]), ()),
        n + "candidate_selector/successor_codebook": ((target["vocab_size"], draft["selector_rank"]), ()),
    }
    for layer in range(config["num_hidden_layers"]):
        p = f"{n}layers/{layer}/"
        out.update({
            p + "input_norm": ((h,), ()),
            p + "post_attention_norm": ((h,), ()),
            p + "attention/query": ((q, h), (p + "query_projection_input",)),
            p + "attention/key": ((k, h), (p + "query_projection_input",)),
            p + "attention/value": ((k, h), (p + "query_projection_input",)),
            p + "attention/output": ((h, q), (p + "attention_output",)),
            p + "attention/query_norm": ((d,), ()),
            p + "attention/key_norm": ((d,), ()),
            p + "mlp/gate": ((i, h), (p + "mlp_input",)),
            p + "mlp/up": ((i, h), (p + "mlp_input",)),
            p + "mlp/down": ((h, i), (p + "mlp_product",)),
            p + "attention_conv/base_kernel": ((2, taps, h), ()),
            p + "attention_conv/kernel_projection": ((2 * taps * groups, h), (p + "attention_conv_input",)),
            p + "mlp_conv/base_kernel": ((2, taps, h), ()),
            p + "mlp_conv/kernel_projection": ((2 * taps * groups, h), (p + "mlp_conv_input",)),
        })
    return out


def source_name(parameter):
    name = parameter.removeprefix("dflash2/")
    if name.startswith("layers/"):
        _, layer, rest = name.split("/", 2)
        return f"blk.{layer}.{LAYER[rest]}"
    return GLOBAL[name]


def safetensors_name(parameter):
    name = parameter.removeprefix("dflash2/")
    if name.startswith("layers/"):
        _, layer, rest = name.split("/", 2)
        return f"layers.{layer}.{ST_LAYER[rest]}"
    return ST_GLOBAL[name]


class Encoded:
    """The drafter's objects, read from the GGUF in the form the artifact stores them. ``codebooks``,
    another GGUF of the same drafter, supplies the selector's two codebooks instead."""

    # A GGUF projection must keep its blocks: its F32 words hold only the norms and bases.
    bf16_projections = False

    def __init__(self, gguf, codebooks=None):
        self.gguf, self.codebooks, self.objects = gguf, codebooks, {}
        self.tensors = set(gguf.tensors)

    @staticmethod
    def name(parameter):
        return source_name(parameter)

    def add(self, object_id, tensor, shape):
        codebook = tensor in CODEBOOKS
        source = self.codebooks if codebook and self.codebooks is not None else self.gguf
        info = source.info(tensor)
        if tuple(info.shape) != tuple(shape):
            raise ValueError(f"{tensor}: shape {info.shape}, expected {shape}")
        if info.type_id in BLOCK_FORMATS:
            fmt = BLOCK_FORMATS[info.type_id]
            # The selector reads its codebooks as Q4_0 rows or BF16 words.
            if codebook and fmt.name != GGUF_Q4_0.name:
                raise ValueError(f"{tensor}: {info.type_name} codebook; the selector reads Q4_0 "
                                 "rows or BF16 (--codebooks-gguf takes both codebooks from a Q4_0 "
                                 "GGUF of the same drafter)")
            self.objects[object_id] = ("blocks", source, tensor)
            return TensorSpec(object_id, tuple(shape), fmt.name, "gguf_blocks_v1")
        if info.type_id != TYPE_F32:
            raise ValueError(f"{tensor}: unsupported GGUF type {info.type_name}")
        words = source.read_direct(tensor).astype("<f4").view("<u4")
        if np.any(words & 0xFFFF):
            raise ValueError(f"{tensor}: F32 words are not BF16 values")
        self.objects[object_id] = ("bf16", (words >> 16).astype("<u2").tobytes())
        return TensorSpec(object_id, tuple(shape), "bf16", "contiguous_le_v1")

    def iter_object(self, object_id):
        kind, *value = self.objects[object_id]
        if kind == "bf16":
            yield value[0]
            return
        source, tensor = value
        data = source.tensor_bytes(tensor)
        for begin in range(0, len(data), 8 << 20):
            yield data[begin:begin + (8 << 20)].tobytes()


class SafetensorsEncoded:
    """The drafter's objects from an SGLang safetensors release: BF16 words as stored, or the
    projections as Q8_0 or Q4_0 blocks (``matrix_format="q8_0"`` or ``"q4_0"``) or, those that
    ``folder`` holds, as the STQ tiles of an OrbitQuant calibration, and the codebooks as Q4_0 rows
    (``codebook_format="q4_0"``)."""

    bf16_projections = True

    def __init__(self, path, matrix_format="bf16", *, folder=None, codebook_format="bf16"):
        if matrix_format not in ("bf16", "q8_0", "q4_0"):
            raise ValueError(f"matrix format {matrix_format!r}: expected bf16, q8_0 or q4_0")
        if codebook_format not in ("bf16", "q4_0"):
            raise ValueError(f"codebook format {codebook_format!r}: expected bf16 or q4_0")
        self.folder, self.codebook_format, self.bases = folder, codebook_format, {}
        self.path, self.matrix_format, self.objects = Path(path), matrix_format, {}
        with self.path.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            header = json.loads(stream.read(size))
        header.pop("__metadata__", None)
        self.base, self.header = 8 + size, header
        self.tensors = set(header)

    @staticmethod
    def name(parameter):
        return safetensors_name(parameter)

    def _words(self, tensor):
        info = self.header[tensor]
        begin, end = info["data_offsets"]
        with self.path.open("rb") as stream:
            stream.seek(self.base + begin)
            data = stream.read(end - begin)
        if len(data) != end - begin:
            raise ValueError(f"{tensor}: truncated data")
        return np.frombuffer(data, dtype="<u2")

    def basis(self, parameter, width):
        """The tables of the rotated basis that the rows of an STQ projection read, by role."""
        if self.folder is None or parameter not in self.folder:
            return {}
        if width not in self.bases:
            self.bases[width] = input_basis(self.folder.basis_config(), width)
        return self.bases[width]

    def add(self, object_id, tensor, shape, projection=False, parameter=None):
        info = self.header[tensor]
        if info["dtype"] != "BF16" or tuple(info["shape"]) != tuple(shape):
            raise ValueError(f"{tensor}: {info['dtype']} {info['shape']}, expected BF16 {shape}")
        if projection and self.folder is not None and parameter in self.folder:
            source = self.folder.source(parameter, tuple(shape))
            format = source.read_encoded(0, TRELLIS_TILE_ROWS).format
            self.objects[object_id] = ("stq", source, format)
            return TensorSpec(object_id, tuple(shape), format, default_layout(format))
        blocks = self.codebook_format if tensor in ST_CODEBOOKS else (
            self.matrix_format if projection else "bf16")
        if blocks != "bf16":
            if shape[-1] % 32:
                raise ValueError(f"{tensor}: rows are not whole {blocks} blocks")
            self.objects[object_id] = (blocks, tensor, shape)
            block = GGUF_Q8_0 if blocks == "q8_0" else GGUF_Q4_0
            return TensorSpec(object_id, tuple(shape), block.name, "gguf_blocks_v1")
        self.objects[object_id] = ("bf16", tensor, shape)
        return TensorSpec(object_id, tuple(shape), "bf16", "contiguous_le_v1")

    def iter_object(self, object_id):
        kind, tensor, shape = self.objects[object_id]
        if kind == "stq":
            rows = tensor.read_encoded(0, tensor.shape[0])
            plane = trellis_tiles_geometry(shape, tensor.shape)
            codes = rows.codes.contiguous().numpy().tobytes()
            yield codes + bytes(plane.scale_plane_offset - len(codes))
            yield rows.scales.view(torch.uint8).numpy().tobytes()
            return
        words = self._words(tensor)
        if kind == "bf16":
            data = words.tobytes()
            for begin in range(0, len(data), 8 << 20):
                yield data[begin:begin + (8 << 20)]
            return
        rows = words.reshape(shape[0], -1)
        quantize = quantize_q8_0 if kind == "q8_0" else quantize_q4_0
        for begin in range(0, shape[0], 4096):
            values = (rows[begin:begin + 4096].astype("<u4") << 16).view("<f4")
            yield quantize(values).tobytes()


def tapped(raw_config, layers):
    """The release's config with other target layers to read, as many as its own: a model that runs
    blocks of the drafter's target again has the same states at later layers."""
    draft = raw_config["dflash_config"]
    if len(layers) != len(draft["target_layer_ids"]):
        raise ValueError(f"the drafter reads {len(draft['target_layer_ids'])} target layers, "
                         f"--target-layers names {len(layers)}")
    return {**raw_config, "dflash_config": {**draft, "target_layer_ids": list(layers)}}


def windowed(raw_config, window):
    """The release's config with a context window of ``window`` tokens for layers that attend to the
    whole text."""
    kinds = raw_config.get("layer_types")
    if set(kinds or ()) != {"full_attention"}:
        raise ValueError("--window is for a release whose layers all attend to the whole text")
    return {**raw_config, "layer_types": ["sliding_attention"] * len(kinds),
            "use_sliding_window": True, "sliding_window": window}


def plan(base, encoded, raw_config, target_feature=None, read=None):
    """The drafter's component, objects, bindings and Uses beside the target's, and the tables of
    its rotated inputs. ``read(id)`` gives the bytes of a target's object."""
    if "dflash2" in base.components or any(k.startswith("dflash2/") for k in base.bindings):
        raise ValueError("target already contains DFlash2; refusing to replace it")
    text = base.components.get("text", {}).get("config", {})
    if text.get("architectures") != ["Qwen4ExpForCausalLM"]:
        raise ValueError("expected the Flash-Next architecture")
    mean = isinstance(encoded, Encoded) or raw_config.get("dflash_config", {}).get("stream_mean")
    feature = target_feature or ("stream_mean" if mean else "attention_read")
    raw_config = json.loads(json.dumps(raw_config))
    if feature != "stream_mean":
        raw_config.setdefault("dflash_config", {})["target_feature"] = feature
    config = draft_config(raw_config, text, "dflash2")
    shapes = geometry(config, text)
    existing = {obj.id for obj in base.objects}
    specs, bindings, uses = [], {}, []
    shared, tables = {}, Tables(base)
    for parameter, (shape, inputs) in shapes.items():
        role = parameter.rsplit("/", 1)[-1]
        if role in ("context_key", "context_value"):
            continue
        tensor = encoded.name(parameter)
        object_id = PREFIX + tensor
        if object_id in existing:
            raise ValueError(f"object {object_id} already exists in the target")
        basis = {}
        if encoded.bf16_projections:
            object_spec = encoded.add(object_id, tensor, shape, projection=bool(inputs),
                                      parameter=parameter)
            if inputs:
                basis = tables.use(encoded.basis(parameter, shape[-1]), read)
        else:
            object_spec = encoded.add(object_id, tensor, shape)
        specs.append(object_spec)
        bindings[parameter] = {"object": object_id}
        policy = "AllowA8" if basis or object_spec.layout == "gguf_blocks_v1" else (
            "A16Only" if encoded.bf16_projections else None)
        for name in inputs:
            if policy is None:
                raise ValueError(f"{parameter}: a projection must keep its GGUF blocks")
            uses.append({"parameter": parameter, "input": name, "activation_policy": policy,
                         **({"auxiliaries": basis} if basis else {})})
        if role in ("key", "value"):
            shared[parameter] = object_id
    # Each layer's context projections are its own K/V matrices over the committed features.
    for parameter, object_id in shared.items():
        context = parameter.rsplit("/", 1)[0] + "/context_" + parameter.rsplit("/", 1)[1]
        bindings[context] = {"object": object_id}
        own = next(u for u in uses if u["parameter"] == parameter)
        uses.append({**own, "parameter": context, "input": "dflash2/context_input"})
    used = {encoded.name(p) for p in shapes if not p.endswith(("/context_key", "/context_value"))}
    if encoded.tensors != used:
        raise ValueError(f"unexpected source tensors: {sorted(encoded.tensors ^ used)[:8]}")
    if left := encoded.folder.left() if getattr(encoded, "folder", None) is not None else ():
        raise ValueError(f"the drafter has no place for the calibration's {left[:4]}")
    head = [u for u in base.uses if u["parameter"] == "text/output_head"
            and u["input"] == "text/final_hidden"]
    if len(head) != 1:
        raise ValueError("target output head has no unambiguous activation contract")
    head_use = json.loads(json.dumps(head[0]))
    head_use["input"] = "dflash2/final_hidden"
    head_uses = [head_use]
    # A stored proposal head (--proposal) serves the drafter's drafts as it serves the MTP block's,
    # under the same activation contract.
    proposal = [u for u in base.uses if u["parameter"] == "proposal/head"
                and u["input"] == "mtp/final_hidden"]
    if len(proposal) == 1:
        proposal_use = json.loads(json.dumps(proposal[0]))
        proposal_use["input"] = "dflash2/final_hidden"
        head_uses.append(proposal_use)
    components = {**json.loads(json.dumps(base.components)),
                  "dflash2": {"config": config, "target": "text"}}
    all_bindings = {**json.loads(json.dumps(base.bindings)), **bindings}
    all_uses = [*json.loads(json.dumps(list(base.uses))), *uses, *head_uses]
    return specs, components, all_bindings, all_uses, tables


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def attach(base, encoded, raw_config, output: Path, *, provenance=None, target_feature=None):
    report_path = Path(str(output) + ".conversion.json")
    if output.exists() or report_path.exists():
        raise FileExistsError(output)
    started = time.monotonic()
    specs, components, bindings, uses, tables = plan(
        base.directory, encoded, raw_config, target_feature,
        lambda object_id: b"".join(base.iter_object(object_id)))
    kind = "append_dflash2_gguf" if isinstance(encoded, Encoded) else "append_dflash2_safetensors"
    transformation = {"type": kind, "parent_artifact_id": base.artifact_id.hex(),
                      "source": provenance or {},
                      "dflash2_bytes": sum(len(b) for o in specs for b in encoded.iter_object(o.id))}
    all_specs = [spec(obj, obj.id) for obj in base.objects] + specs + tables.specs
    sources = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with ArtifactWriter(output, all_specs, components=components, bindings=bindings, uses=uses,
                        metadata=base.directory.metadata,
                        provenance={**base.directory.provenance,
                                    "dflash2_attachment": transformation}) as writer:
        total = sum(obj.bytes for obj in base.objects)
        done, last = 0, time.monotonic()
        for obj in base.objects:
            writer.write_object(obj.id, base.iter_object(obj.id))
            sources[obj.id] = (base, obj.id)
            done += obj.bytes
            if time.monotonic() - last >= 15:
                print(json.dumps({"stage": "base", "bytes": done, "total": total}), flush=True)
                last = time.monotonic()
        for object_spec in specs:
            writer.write_object(object_spec.id, encoded.iter_object(object_spec.id))
            sources[object_spec.id] = (encoded, object_spec.id)
        for object_spec in tables.specs:
            writer.write_object(object_spec.id, tables.iter_object(object_spec.id))
            sources[object_spec.id] = (tables, object_spec.id)
        identity = writer.artifact_id.hex()
    with Artifact(output) as result:
        digests, file_digest = verify_copy(result, output, sources)
        if (result.directory.components != components or result.directory.bindings != bindings or
                list(result.directory.uses) != uses):
            raise ValueError("output metadata mismatch")
    report = {"artifact_id": identity, "file": output.name, "bytes": output.stat().st_size,
              "transformation": transformation, "components": components,
              "base_objects_verified": len(base.objects), "dflash2_objects_verified": len(specs),
              "dflash2_bindings": sum(k.startswith("dflash2/") for k in bindings),
              "object_sha256": digests, "file_sha256": file_digest,
              "elapsed_seconds": time.monotonic() - started}
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="the target .ninfer artifact")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--gguf", type=Path, help="the drafter's llama.cpp GGUF")
    source.add_argument("--safetensors", type=Path, help="the drafter's SGLang safetensors")
    parser.add_argument("--codebooks-gguf", type=Path,
                        help="the selector's two codebooks from this GGUF of the same drafter "
                             "(Q4_0), the other tensors from --gguf")
    parser.add_argument("--matrix-format", choices=("bf16", "q8_0", "q4_0"), default="bf16",
                        help="safetensors projections: BF16 as released, or Q8_0 or Q4_0 blocks")
    parser.add_argument("--orbitquant", type=Path, metavar="FOLDER",
                        help="STQ projections of an OrbitQuant calibration of the drafter, in place "
                             "of --matrix-format's")
    parser.add_argument("--codebook-format", choices=("bf16", "q4_0"), default="bf16",
                        help="the selector's two codebooks from --safetensors")
    parser.add_argument("--window", type=int, choices=(2048, 4096),
                        help="the context that the layers of a full-attention release keep")
    parser.add_argument("--target-layers", type=int, nargs="+", metavar="LAYER",
                        help="the target's layers that the drafter reads, in place of those its "
                             "configuration names: for a target with repeated blocks")
    parser.add_argument("--config", type=Path, required=True, help="the drafter's config.json")
    parser.add_argument("--target-feature", choices=("stream_mean", "attention_read"),
                        help="what the drafter reads at its taps (default: stream_mean from "
                             "--gguf or where the configuration sets stream_mean, otherwise "
                             "attention_read)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", action="append", default=[], metavar="KEY=VALUE",
                        help="provenance recorded with the attachment (repeatable)")
    args = parser.parse_args()
    provenance = dict(item.split("=", 1) for item in args.source)
    provenance["config_sha256"] = file_sha(args.config)
    raw = json.loads(args.config.read_text())
    if args.target_layers is not None:
        raw = tapped(raw, args.target_layers)
        provenance["target_layers"] = args.target_layers
    if args.window is not None:
        raw = windowed(raw, args.window)
        provenance["window"] = args.window
    if args.gguf is not None:
        if args.matrix_format != "bf16" or args.codebook_format != "bf16" or args.orbitquant:
            parser.error("--matrix-format, --codebook-format and --orbitquant apply to --safetensors")
        provenance["gguf_sha256"] = file_sha(args.gguf)
        with contextlib.ExitStack() as stack:
            base = stack.enter_context(Artifact(args.base))
            gguf = stack.enter_context(GGUFFile(args.gguf))
            codebooks = None
            if args.codebooks_gguf is not None:
                provenance["codebooks_gguf_sha256"] = file_sha(args.codebooks_gguf)
                codebooks = stack.enter_context(GGUFFile(args.codebooks_gguf))
            report = attach(base, Encoded(gguf, codebooks), raw, args.output,
                            provenance=provenance, target_feature=args.target_feature)
    else:
        if args.codebooks_gguf is not None:
            parser.error("--codebooks-gguf applies to --gguf")
        provenance["safetensors_sha256"] = file_sha(args.safetensors)
        provenance["matrix_format"] = args.matrix_format
        provenance["codebook_format"] = args.codebook_format
        with contextlib.ExitStack() as stack:
            base = stack.enter_context(Artifact(args.base))
            folder = stack.enter_context(StqFolder(args.orbitquant)) if args.orbitquant else None
            if folder is not None:
                provenance["orbitquant_sha256"] = {f.name: file_sha(f) for f in
                                                   sorted(args.orbitquant.glob("*.safetensors"))}
            encoded = SafetensorsEncoded(args.safetensors, args.matrix_format, folder=folder,
                                         codebook_format=args.codebook_format)
            report = attach(base, encoded, raw, args.output, provenance=provenance,
                            target_feature=args.target_feature)
    print(json.dumps({k: report[k] for k in ("artifact_id", "file", "bytes", "file_sha256",
                                              "dflash2_objects_verified", "dflash2_bindings")}))


if __name__ == "__main__":
    main()
