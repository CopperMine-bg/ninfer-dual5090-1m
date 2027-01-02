"""MiniCPM-o 5.5: its text and Vision tensors under this converter's names, and its recipe."""

from __future__ import annotations

import json

import pytest
from safetensors.torch import save_file
import torch

from tools.convert.official_recipes import Q4, Q5, Q6, Q8, minicpm_o_5_5
from tools.convert.qwen3_5 import audio_config, build_model, text_config, vision_config
from tools.convert.recipe import Recipe
from tools.convert.resources import QWEN2_SPLIT_PATTERN
from tools.convert.sources.logical import array_source, pad_source
from tools.convert.sources.safetensors import SafetensorsSource

H, VH, FFN, PATCH, AH, MELS = 64, 8, 12, 2, 8, 4


def _config(vocab=8):
    return {
        "architectures": ["MiniCPMO"],
        "model_type": "minicpmo",
        "text_model_type": "qwen3_5_moe_text",
        "hidden_size": H,
        "vocab_size": vocab,
        "num_hidden_layers": 2,
        "max_position_embeddings": 128,
        "tie_word_embeddings": False,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "rope_parameters": {"partial_rotary_factor": 0.5, "mrope_section": [1, 1, 0]},
        "linear_num_key_heads": 1,
        "linear_key_head_dim": 4,
        "linear_num_value_heads": 2,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 3,
        "num_experts": 3,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "downsample_mode": "16x",
        "drop_vision_last_layer": False,
        "insert_layer_id": 0,
        "vision_config": {
            "model_type": "minicpmv4_7_vision",
            "num_channels": 3,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": VH,
            "intermediate_size": FFN,
            "num_attention_heads": 2,
            "patch_size": PATCH,
            "image_size": 6,
            "num_hidden_layers": 2,
            "window_kernel_size": [2, 2],
        },
        "audio_pool_step": 5,
        "audio_chunk_length": 1.0,
        "audio_config": {
            "model_type": "whisper", "activation_function": "gelu", "scale_embedding": False,
            "num_mel_bins": MELS, "d_model": AH, "encoder_layers": 2, "encoder_attention_heads": 2,
            "encoder_ffn_dim": FFN, "max_source_positions": 20,
        },
    }


def _tensors(vocab=8):
    generator = torch.Generator().manual_seed(5)
    out = {}

    def add(name, *shape, dtype=torch.bfloat16):
        out[name] = torch.randn(shape, generator=generator).to(dtype)

    def linear(name, rows, columns):
        add(name + ".weight", rows, columns)
        add(name + ".bias", rows)

    def norm(name, width):
        add(name + ".weight", width)
        add(name + ".bias", width)

    add("llm.model.embed_tokens.weight", vocab, H)
    add("llm.lm_head.weight", vocab, H)
    add("llm.model.norm.weight", H)
    for layer in range(2):
        p = f"llm.model.layers.{layer}."
        add(p + "input_layernorm.weight", H)
        add(p + "post_attention_layernorm.weight", H)
        add(p + "mlp.gate.weight", 3, H)
        add(p + "mlp.shared_expert_gate.weight", 1, H)
        add(p + "mlp.experts.gate_up_proj", 3, 128, H)
        add(p + "mlp.experts.down_proj", 3, H, 64)
        for role, shape in (("gate", (64, H)), ("up", (64, H)), ("down", (H, 64))):
            add(p + f"mlp.shared_expert.{role}_proj.weight", *shape)
    p = "llm.model.layers.0.linear_attn."
    for name in ("A_log", "dt_bias"):
        add(p + name, 2, dtype=torch.float32)
    add(p + "conv1d.weight", 16, 1, 3)
    for name, shape in (("in_proj_a", (2, H)), ("in_proj_b", (2, H)), ("in_proj_qkv", (16, H)),
                        ("in_proj_z", (8, H)), ("norm", (4,)), ("out_proj", (H, 8))):
        add(p + name + ".weight", *shape)
    p = "llm.model.layers.1.self_attn."
    for name, shape in (("q_proj", (32, H)), ("k_proj", (8, H)), ("v_proj", (8, H)),
                        ("q_norm", (8,)), ("k_norm", (8,)), ("o_proj", (H, 16))):
        add(p + name + ".weight", *shape)
    add("vpm.embeddings.patch_embedding.weight", VH, 3, PATCH, PATCH)
    add("vpm.embeddings.patch_embedding.bias", VH)
    add("vpm.embeddings.position_embedding.weight", 9, VH)
    for p in ("vpm.encoder.layers.0.", "vpm.encoder.layers.1.", "vpm.vit_merger."):
        norm(p + "layer_norm1", VH)
        for role in ("q_proj", "k_proj", "v_proj", "out_proj"):
            linear(p + "self_attn." + role, VH, VH)
        if "layers" in p:
            norm(p + "layer_norm2", VH)
            linear(p + "mlp.fc1", FFN, VH)
            linear(p + "mlp.fc2", VH, FFN)
    norm("vpm.vit_merger.pre_norm", 4 * VH)
    linear("vpm.vit_merger.linear_1", 4 * FFN, 4 * VH)
    linear("vpm.vit_merger.linear_2", VH, 4 * FFN)
    norm("vpm.post_layernorm", VH)
    norm("resampler.mlp.0.pre_norm", 4 * VH)
    linear("resampler.mlp.0.linear_1", 4 * VH, 4 * VH)
    linear("resampler.mlp.0.linear_2", H, 4 * VH)
    for name, channels in (("conv1", MELS), ("conv2", AH)):
        add(f"apm.{name}.weight", AH, channels, 3)
        add(f"apm.{name}.bias", AH)
    add("apm.embed_positions.weight", 20, AH)
    for p in ("apm.layers.0.", "apm.layers.1."):
        norm(p + "self_attn_layer_norm", AH)
        norm(p + "final_layer_norm", AH)
        for role in ("q_proj", "v_proj", "out_proj"):
            linear(p + "self_attn." + role, AH, AH)
        add(p + "self_attn.k_proj.weight", AH, AH)
        linear(p + "fc1", FFN, AH)
        linear(p + "fc2", AH, FFN)
    norm("apm.layer_norm", AH)
    linear("audio_projection_layer.linear1", H, AH)
    linear("audio_projection_layer.linear2", H, H)
    return out


@pytest.fixture
def release(tmp_path):
    tensors = _tensors()
    (tmp_path / "config.json").write_text(json.dumps(_config()))
    save_file(tensors, tmp_path / "model.safetensors")
    split = {"type": "Split", "pattern": {"Regex": QWEN2_SPLIT_PATTERN}, "behavior": "Isolated",
             "invert": False}
    tokenizer = {"model": {"vocab": {str(i): i for i in range(6)}},
                 "pre_tokenizer": {"type": "Sequence",
                                   "pretokenizers": [split, {"type": "ByteLevel"}]}}
    for name, value in (("tokenizer.json", tokenizer), ("tokenizer_config.json", {}),
                        ("generation_config.json", {"eos_token_id": 5}),
                        ("preprocessor_config.json", {"patch_size": PATCH})):
        (tmp_path / name).write_text(json.dumps(value))
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}")
    return SafetensorsSource(tmp_path), tensors


def test_padding_puts_zeros_behind_rows_and_columns():
    values = torch.arange(1, 7, dtype=torch.float32).reshape(2, 3)
    source = pad_source(array_source(values, "m"), (4, 5))
    expected = torch.zeros(4, 5)
    expected[:2, :3] = values
    for begin in range(21):
        for end in range(begin, 21):
            assert torch.equal(source.values(begin, end), expected.reshape(-1)[begin:end])
    with pytest.raises(ValueError, match="cannot pad"):
        pad_source(array_source(values, "m"), (2, 2))


def test_config_is_qwen_moe_text_with_a_windowed_tower():
    text = text_config(_config(), mtp=False)
    assert text["architectures"] == ["Qwen3_5MoeForCausalLM"] and text["vocab_size"] == 248_320
    assert vision_config(_config(), text) == {
        "model_type": "minicpmv4_7_vision", "depth": 2, "hidden_size": VH, "intermediate_size": FFN,
        "num_heads": 2, "patch_size": PATCH, "num_position_embeddings": 9, "insert_layer_id": 0,
        "window_kernel_size": 2, "window_intermediate_size": 4 * FFN, "spatial_merge_size": 2,
        "padded_patch_width": 64,
    }
    assert audio_config(_config(), text) == {
        "model_type": "whisper_audio", "num_mel_bins": MELS, "d_model": AH, "encoder_layers": 2,
        "encoder_attention_heads": 2, "encoder_ffn_dim": FFN, "max_source_positions": 20,
        "output_hidden_size": H, "audio_pool_step": 5, "chunk_frames": 50, "layer_norm_eps": 1e-5,
    }
    other = _config() | {"text_model_type": "llama"}
    with pytest.raises(ValueError, match="text architecture"):
        text_config(other, mtp=False)
    with pytest.raises(ValueError, match="downsample_mode"):
        vision_config(_config() | {"downsample_mode": "4x"}, text)


def test_every_tensor_keeps_its_values(release):
    source, tensors = release
    model = build_model(source, components=("text", "vision", "audio"))

    def values(name):
        parameter = model.parameters[name]
        return parameter.source.values().reshape(parameter.shape)

    for role, name in (("token_embedding", "llm.model.embed_tokens"), ("output_head", "llm.lm_head")):
        rows = model.parameters["text/" + role].source.values(0, 10 * H).reshape(10, H)
        assert model.parameters["text/" + role].shape == (248_320, H)
        assert torch.equal(rows[:8], tensors[name + ".weight"]) and not rows[8:].any()
    assert torch.equal(values("text/layers/1/moe/experts/2/up"),
                       tensors["llm.model.layers.1.mlp.experts.gate_up_proj"][2, 64:])
    patch = values("vision/patch_embedding")
    assert patch.shape == (VH, 64) and not patch[:, 12:].any()
    assert torch.equal(patch[:, :12],
                       tensors["vpm.embeddings.patch_embedding.weight"].reshape(VH, 12))
    for name, stored in (
        ("vision/position_embedding", "vpm.embeddings.position_embedding.weight"),
        ("vision/layers/1/norm2_bias", "vpm.encoder.layers.1.layer_norm2.bias"),
        ("vision/layers/1/attention/key", "vpm.encoder.layers.1.self_attn.k_proj.weight"),
        ("vision/layers/1/attention/output_bias", "vpm.encoder.layers.1.self_attn.out_proj.bias"),
        ("vision/layers/0/mlp/fc2", "vpm.encoder.layers.0.mlp.fc2.weight"),
        ("vision/vit_merger/norm1_weight", "vpm.vit_merger.layer_norm1.weight"),
        ("vision/vit_merger/attention/value_bias", "vpm.vit_merger.self_attn.v_proj.bias"),
        ("vision/vit_merger/pre_norm_weight", "vpm.vit_merger.pre_norm.weight"),
        ("vision/vit_merger/fc1", "vpm.vit_merger.linear_1.weight"),
        ("vision/vit_merger/fc2_bias", "vpm.vit_merger.linear_2.bias"),
        ("vision/post_layernorm_bias", "vpm.post_layernorm.bias"),
        ("vision/merger/norm_weight", "resampler.mlp.0.pre_norm.weight"),
        ("vision/merger/fc2", "resampler.mlp.0.linear_2.weight"),
        ("audio/conv1/weight", "apm.conv1.weight"),
        ("audio/conv2/bias", "apm.conv2.bias"),
        ("audio/position_embedding", "apm.embed_positions.weight"),
        ("audio/layers/0/self_attn_norm_bias", "apm.layers.0.self_attn_layer_norm.bias"),
        ("audio/layers/1/final_norm_weight", "apm.layers.1.final_layer_norm.weight"),
        ("audio/layers/1/attention/key", "apm.layers.1.self_attn.k_proj.weight"),
        ("audio/layers/0/mlp/fc2", "apm.layers.0.fc2.weight"),
        ("audio/post_norm_weight", "apm.layer_norm.weight"),
        ("audio/projector/linear1_bias", "audio_projection_layer.linear1.bias"),
        ("audio/projector/linear2", "audio_projection_layer.linear2.weight"),
    ):
        assert torch.equal(values(name), tensors[stored]), name
    assert not values("audio/layers/1/attention/key_bias").any()
    # Every tower tensor has its parameter: the joined weights and biases, one to one.
    # The audio tower's key projections have no bias in the release and zeros in the artifact.
    for component, prefixes, zeros in (("vision/", ("vpm.", "resampler."), 0),
                                       ("audio/", ("apm.", "audio_projection_layer."), 2)):
        towers = [name for name in tensors if name.startswith(prefixes)]
        assert sum(n.startswith(component) for n in model.parameters) == len(towers) + zeros
    assert set(model.components["vision"]["resources"]) == {"preprocessor_config.json"}
    tokenizer = json.loads(model.resources["resource/text/tokenizer.json"])
    split = tokenizer["pre_tokenizer"]["pretokenizers"][0]
    assert split["pattern"]["Regex"] == QWEN2_SPLIT_PATTERN


def test_recipe_keeps_the_tower(release):
    source, _ = release
    model = build_model(source, components=("text", "vision", "audio"))
    recipe = Recipe(model)
    minicpm_o_5_5(model, recipe, {"base": source})
    formats = {name: recipe.selections[name][0].format for name in model.parameters}
    assert {formats[n] for n in formats if n.startswith(("vision/", "audio/"))} == {"bf16"}
    assert formats["text/token_embedding"] == Q8 and formats["text/output_head"] == Q6
    assert formats["text/layers/0/moe/experts/1/gate"] == Q4
    assert formats["text/layers/0/moe/experts/1/down"] == Q5
    assert formats["text/layers/0/gdn/z"] == Q8 and formats["text/layers/0/moe/router"] == "bf16"
