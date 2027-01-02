#!/usr/bin/env python3
"""Export a pinned AllenAI MolmoWeb2 checkpoint as Qwen3.5 GGUF + mmproj.

MolmoWeb2 declares the standard ``Qwen3_5ForConditionalGeneration``
architecture.  The 12 ModelScope repositories differ in size (2B / 4B / 9B /
27B), training stage (final RL, stage1 SFT, stage2 SFT), tied output head and
chat template.  This adapter validates the complete source contract before
asking the pinned llama.cpp converter to emit the decoder and vision files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


LLAMA_CPP_COMMIT = "b96806d96061049a5b574269b049bf6241d63d46"

# The conversion path can also be a source archive without .git.  These are
# the files whose behaviour this adapter depends on; they pin the same
# b96806d conversion code in that case.
LLAMA_CPP_FILES = {
    "convert_hf_to_gguf.py": "e38975e1c68d98ac1664dfd530616eb35c72294382a4dd873d4746b23f27779f",
    "conversion/base.py": "6f29557989688305b3b4160056adbca384bdcd9b4174a477f7ed77ce2fff03d5",
    "conversion/qwen.py": "3e3ea6be268c65915f8f5b8419edc15c291f0adf374b97216f436191d23456b4",
    "conversion/qwen3vl.py": "52bffac93e923d57cba2792eb109aa65d09c2a8bb34bf9bc72c922910b1241ad",
    "gguf-py/gguf/constants.py": "425024d367b166444f39ed724bd01b3ef9276775a68e6c71519d6866c7701ab8",
    "gguf-py/gguf/gguf_writer.py": "3f0f759149dbd9b1d860cc18667f6b3a4efd4bc25fb5449c07665482073363d8",
}

DIRECT = ("bf16", "f16", "f32", "q8_0")
QUANTIZED = (
    "q4_0",
    "q4_1",
    "q2_k",
    "q3_k_m",
    "q4_k_m",
    "q5_k_m",
    "q6_k",
    "iq4_nl",
    "iq4_xs",
)
FORMATS = DIRECT + QUANTIZED

SIZES = {
    "2B": {
        "hidden": 2048,
        "layers": 24,
        "heads": 8,
        "kv_heads": 2,
        "ffn": 6144,
        "linear_v": 16,
        "vision_depth": 24,
        "vision_hidden": 1024,
        "vision_ffn": 4096,
    },
    "4B": {
        "hidden": 2560,
        "layers": 32,
        "heads": 16,
        "kv_heads": 4,
        "ffn": 9216,
        "linear_v": 32,
        "vision_depth": 24,
        "vision_hidden": 1024,
        "vision_ffn": 4096,
    },
    "9B": {
        "hidden": 4096,
        "layers": 32,
        "heads": 16,
        "kv_heads": 4,
        "ffn": 12288,
        "linear_v": 32,
        "vision_depth": 27,
        "vision_hidden": 1152,
        "vision_ffn": 4304,
    },
    "27B": {
        "hidden": 5120,
        "layers": 64,
        "heads": 24,
        "kv_heads": 4,
        "ffn": 17408,
        "linear_v": 48,
        "vision_depth": 27,
        "vision_hidden": 1152,
        "vision_ffn": 4304,
    },
}

_TEXT_CONVERTER = r'''
import sys
from pathlib import Path

llama_cpp, model, outfile, outtype, model_name = sys.argv[1:6]
sys.path.insert(0, llama_cpp)
sys.path.insert(0, str(Path(llama_cpp) / "gguf-py"))
from conversion.qwen import Qwen3_5TextModel

original_set_vocab = Qwen3_5TextModel.set_vocab

def set_vocab(self):
    original_set_vocab(self)
    # The checkpoint's tokenizer applies NFC before BPE; llama.cpp's generic
    # exporter does not carry the normalizer into GGUF.
    self.gguf_writer.add_bool("tokenizer.ggml.normalizer.nfc", True)

Qwen3_5TextModel.set_vocab = set_vocab

original_filter_tensors = Qwen3_5TextModel.filter_tensors

@classmethod
def filter_tensors(cls, item):
    name = item[0]
    # Some SFT checkpoints carry a copy of the tied embedding as lm_head.weight.
    # Transformers ties it back to the input embedding; keep the GGUF tied too.
    if name in ("lm_head.weight", "model.lm_head.weight") and cls.hparams.get(
        "tie_word_embeddings", False
    ):
        return None
    return original_filter_tensors.__func__(cls, item)

Qwen3_5TextModel.filter_tensors = filter_tensors

import convert_hf_to_gguf

sys.argv = [
    "convert_hf_to_gguf.py",
    model,
    "--outfile", outfile,
    "--outtype", outtype,
    "--no-nextn",
    "--model-name", model_name,
]
convert_hf_to_gguf.main()
'''

_VISION_CONVERTER = r'''
import json
import sys
from pathlib import Path

llama_cpp, model, outfile, outtype, model_name = sys.argv[1:6]
sys.path.insert(0, llama_cpp)
sys.path.insert(0, str(Path(llama_cpp) / "gguf-py"))
from conversion.qwen3vl import Qwen3VLVisionModel

processor = json.loads((Path(model) / "processor_config.json").read_text(encoding="utf-8"))
image = processor["image_processor"]["size"]
video = processor["video_processor"]["size"]
original_set_parameters = Qwen3VLVisionModel.set_gguf_parameters

def set_parameters(self):
    original_set_parameters(self)
    self.gguf_writer.add_vision_min_pixels(image["shortest_edge"])
    self.gguf_writer.add_vision_max_pixels(image["longest_edge"])
    self.gguf_writer.add_uint32("clip.vision.video_min_pixels", video["shortest_edge"])
    self.gguf_writer.add_uint32("clip.vision.video_max_pixels", video["longest_edge"])

Qwen3VLVisionModel.set_gguf_parameters = set_parameters

import convert_hf_to_gguf

sys.argv = [
    "convert_hf_to_gguf.py",
    model,
    "--outfile", outfile,
    "--outtype", outtype,
    "--mmproj",
    "--model-name", model_name,
]
convert_hf_to_gguf.main()
'''


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(16 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_manifest() -> dict:
    return json.loads(Path(__file__).with_name("sources.json").read_text(encoding="utf-8"))


def _weight_files(files: dict) -> dict[str, int]:
    return {
        name: int(info["size"])
        for name, info in files.items()
        if name.endswith(".safetensors")
    }


def identify(source: Path, manifest: dict) -> str:
    config = digest(source / "config.json")
    template = digest(source / "chat_template.jinja")
    weights = {
        path.name: path.stat().st_size
        for path in sorted(source.glob("model*.safetensors"))
    }
    candidates = [
        (name, variant)
        for name, variant in manifest["variants"].items()
        if variant["files"]["config.json"]["sha256"] == config
        and variant["files"]["chat_template.jinja"]["sha256"] == template
        and _weight_files(variant["files"]) == weights
    ]
    if not candidates:
        raise ValueError("unknown MolmoWeb2 checkpoint: config/template/weights do not match a pinned release")

    matched = []
    for name, variant in candidates:
        if all(
            digest(source / filename) == info["sha256"]
            for filename, info in variant["files"].items()
            if filename.endswith(".safetensors")
        ):
            matched.append((name, variant))
    if len(matched) != 1:
        raise ValueError("MolmoWeb2 checkpoint is missing, modified, or mixes release shards")
    return matched[0][0]


def validate_source_files(source: Path, variant: dict, common: dict, *, check_weights: bool = True) -> None:
    expected = {**common, **variant["files"]}
    for filename, info in expected.items():
        path = source / filename
        if not path.is_file():
            raise FileNotFoundError(f"missing MolmoWeb2 source file: {filename}")
        if path.stat().st_size != int(info["size"]):
            raise ValueError(f"MolmoWeb2 {filename}: size mismatch")
        if check_weights and filename.endswith(".safetensors"):
            continue
        if digest(path) != info["sha256"]:
            raise ValueError(f"MolmoWeb2 {filename}: SHA-256 mismatch")
    readme = source / "README.md"
    if variant.get("readme", {}).get("sha256"):
        if not readme.is_file():
            raise FileNotFoundError("missing MolmoWeb2 source file: README.md")
        if digest(readme) != variant["readme"]["sha256"]:
            raise ValueError("MolmoWeb2 README.md: SHA-256 mismatch")

    overrides = {
        "added_tokens.json",
        "special_tokens_map.json",
        "tokenizer.model",
        "chat_template.json",
        "chat_templates",
        "hf_quant_config.json",
    }
    for name in sorted(overrides):
        if name not in expected and (source / name).exists():
            raise ValueError(f"unexpected MolmoWeb2 override: {name}")


def validate_config(config: dict, variant: dict) -> None:
    size = variant["size"]
    spec = SIZES[size]
    if config.get("architectures") != ["Qwen3_5ForConditionalGeneration"]:
        raise ValueError(f"unsupported architecture: {config.get('architectures')!r}")
    if config.get("model_type") != "qwen3_5":
        raise ValueError("expected model_type=qwen3_5")
    for key, expected in {
        "tie_word_embeddings": variant["tie_word_embeddings"],
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "eos_token_id": 248046,
        "pad_token_id": 248044,
    }.items():
        if config.get(key) != expected:
            raise ValueError(f"{key}: expected {expected!r}, got {config.get(key)!r}")
    if config.get("bos_token_id") not in (None, 248044):
        raise ValueError("unexpected top-level bos_token_id")

    text = config.get("text_config")
    vision = config.get("vision_config")
    if not isinstance(text, dict) or not isinstance(vision, dict):
        raise ValueError("MolmoWeb2 requires text_config and vision_config")
    required_text = {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attn_output_gate": True,
        "dtype": "bfloat16",
        "hidden_act": "silu",
        "hidden_size": spec["hidden"],
        "intermediate_size": spec["ffn"],
        "num_hidden_layers": spec["layers"],
        "num_attention_heads": spec["heads"],
        "num_key_value_heads": spec["kv_heads"],
        "head_dim": 256,
        "full_attention_interval": 4,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": spec["linear_v"],
        "linear_value_head_dim": 128,
        "rms_norm_eps": 1e-6,
        "vocab_size": 248320,
        "max_position_embeddings": 262144,
        "mamba_ssm_dtype": "float32",
        "model_type": "qwen3_5_text",
        "tie_word_embeddings": variant["tie_word_embeddings"],
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "eos_token_id": 248044,
    }
    for key, expected in required_text.items():
        if text.get(key) != expected:
            raise ValueError(f"text_config.{key}: expected {expected!r}, got {text.get(key)!r}")
    if text.get("bos_token_id") not in (None, 248044):
        raise ValueError("unexpected text_config.bos_token_id")
    # Qwen3.5's GDN output gate is silu (also spelled swish).  The 27B
    # checkpoints spell it out; a sigmoid gate is Qwen4's contract and must
    # not be silently accepted here.
    if text.get("output_gate_type") not in (None, "swish", "silu"):
        raise ValueError(f"unsupported output_gate_type: {text.get('output_gate_type')!r}")
    expected_layers = [
        "linear_attention" if index % 4 != 3 else "full_attention"
        for index in range(spec["layers"])
    ]
    if text.get("layer_types") != expected_layers:
        raise ValueError("text_config.layer_types does not match the Qwen3.5 pattern")
    rope = text.get("rope_parameters", {})
    for key, expected in {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    }.items():
        if rope.get(key) != expected:
            raise ValueError(f"rope_parameters.{key}: expected {expected!r}, got {rope.get(key)!r}")

    required_vision = {
        "model_type": "qwen3_5_vision",
        "dtype": "bfloat16",
        "hidden_act": "gelu_pytorch_tanh",
        "in_channels": 3,
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "num_position_embeddings": 2304,
        "num_heads": 16,
        "depth": spec["vision_depth"],
        "hidden_size": spec["vision_hidden"],
        "intermediate_size": spec["vision_ffn"],
        "out_hidden_size": spec["hidden"],
        "deepstack_visual_indexes": [],
    }
    for key, expected in required_vision.items():
        if vision.get(key) != expected:
            raise ValueError(f"vision_config.{key}: expected {expected!r}, got {vision.get(key)!r}")


def validate_tokenizer(source: Path) -> None:
    tokenizer = json.loads((source / "tokenizer.json").read_text(encoding="utf-8"))
    if tokenizer.get("model", {}).get("type") != "BPE":
        raise ValueError("MolmoWeb2 requires a BPE tokenizer")
    if tokenizer.get("normalizer") != {"type": "NFC"}:
        raise ValueError("MolmoWeb2 requires the NFC tokenizer normalizer")
    config = json.loads((source / "tokenizer_config.json").read_text(encoding="utf-8"))
    if config.get("tokenizer_class") != "Qwen2Tokenizer":
        raise ValueError("MolmoWeb2 requires Qwen2Tokenizer")
    if config.get("bos_token") is not None:
        raise ValueError("MolmoWeb2 requires no BOS token")
    if config.get("eos_token") != "<|im_end|>" or config.get("pad_token") != "<|endoftext|>":
        raise ValueError("MolmoWeb2 requires the Qwen3.5 EOS/PAD tokens")
    added = {entry["id"]: entry["content"] for entry in tokenizer.get("added_tokens", [])}
    for token_id, token in {
        248044: "<|endoftext|>",
        248046: "<|im_end|>",
        248053: "<|vision_start|>",
        248054: "<|vision_end|>",
        248055: "<|vision_pad|>",
        248056: "<|image_pad|>",
        248057: "<|video_pad|>",
        248058: "<tool_call>",
        248059: "</tool_call>",
        248068: "<think>",
        248069: "</think>",
        248070: "<|audio_start|>",
        248076: "<|audio_pad|>",
    }.items():
        if added.get(token_id) != token:
            raise ValueError(f"tokenizer special token {token_id} is not {token!r}")


def validate_processor(source: Path) -> None:
    processor = json.loads((source / "processor_config.json").read_text(encoding="utf-8"))
    image = processor.get("image_processor", {})
    video = processor.get("video_processor", {})
    for section, values in ((image, {"patch_size": 16, "merge_size": 2, "temporal_patch_size": 2}),
                            (video, {"patch_size": 16, "merge_size": 2, "temporal_patch_size": 2})):
        for key, expected in values.items():
            if section.get(key) != expected:
                raise ValueError(f"processor {key}: expected {expected!r}")
    for section in (image, video):
        if section.get("image_mean") != [0.5, 0.5, 0.5] or section.get("image_std") != [0.5, 0.5, 0.5]:
            raise ValueError("MolmoWeb2 requires image_mean/std = [0.5, 0.5, 0.5]")
    if image.get("size") != {"longest_edge": 16777216, "shortest_edge": 65536}:
        raise ValueError("unexpected MolmoWeb2 image pixel budget")
    if video.get("size") != {"longest_edge": 25165824, "shortest_edge": 4096}:
        raise ValueError("unexpected MolmoWeb2 video pixel budget")

    preprocessor = json.loads((source / "preprocessor_config.json").read_text(encoding="utf-8"))
    if preprocessor.get("size") != image["size"]:
        raise ValueError("preprocessor_config image pixel budget differs from processor_config")
    if preprocessor.get("patch_size") != 16 or preprocessor.get("merge_size") != 2:
        raise ValueError("unexpected preprocessor patch/merge size")
    if preprocessor.get("image_mean") != [0.5, 0.5, 0.5] or preprocessor.get("image_std") != [0.5, 0.5, 0.5]:
        raise ValueError("unexpected preprocessor image_mean/std")
    video_path = source / "video_preprocessor_config.json"
    if video_path.is_file():
        video_pre = json.loads(video_path.read_text(encoding="utf-8"))
        if video_pre.get("size") != video["size"]:
            raise ValueError("video_preprocessor_config pixel budget differs from processor_config")


def validate_template(source: Path, variant: dict) -> None:
    template = (source / "chat_template.jinja").read_text(encoding="utf-8")
    for token in ("<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"):
        if token not in template:
            raise ValueError(f"MolmoWeb2 chat template is missing {token}")
    # The pinned templates carry a Jinja comment mentioning enable_thinking
    # even though their generation branch is unconditional.  Inspect the
    # executable template, not the comment.
    executable = re.sub(r"\{#.*?#\}", "", template, flags=re.S)
    has_thinking = "enable_thinking" in executable
    if variant["thinking"] == "template" and not has_thinking:
        raise ValueError("MolmoWeb2 template should expose enable_thinking")
    if variant["thinking"] == "fixed_off" and has_thinking:
        raise ValueError("MolmoWeb2 pinned template should not branch on enable_thinking")


def _shape(config: dict, name: str) -> tuple[int, ...]:
    text = config["text_config"]
    vision = config["vision_config"]
    h = int(text["hidden_size"])
    ff = int(text["intermediate_size"])
    q = int(text["num_attention_heads"]) * int(text["head_dim"]) * 2
    kv = int(text["num_key_value_heads"]) * int(text["head_dim"])
    linear_qkv = 2 * int(text["linear_num_key_heads"]) * int(text["linear_key_head_dim"])
    linear_qkv += int(text["linear_num_value_heads"]) * int(text["linear_value_head_dim"])
    linear_z = int(text["linear_num_value_heads"]) * int(text["linear_value_head_dim"])
    if name == "model.language_model.embed_tokens.weight":
        return (int(text["vocab_size"]), h)
    if name == "lm_head.weight":
        return (int(text["vocab_size"]), h)
    if name == "model.language_model.norm.weight":
        return (h,)
    if name.startswith("model.language_model.layers."):
        parts = name.split(".")
        layer = int(parts[3])
        suffix = ".".join(parts[4:])
        full = text["layer_types"][layer] == "full_attention"
        common = {
            "input_layernorm.weight": (h,),
            "post_attention_layernorm.weight": (h,),
            "mlp.down_proj.weight": (h, ff),
            "mlp.gate_proj.weight": (ff, h),
            "mlp.up_proj.weight": (ff, h),
        }
        if suffix in common:
            return common[suffix]
        if full:
            return {
                "self_attn.k_norm.weight": (int(text["head_dim"]),),
                "self_attn.k_proj.weight": (kv, h),
                "self_attn.o_proj.weight": (h, q // 2),
                "self_attn.q_norm.weight": (int(text["head_dim"]),),
                "self_attn.q_proj.weight": (q, h),
                "self_attn.v_proj.weight": (kv, h),
            }[suffix]
        return {
            "linear_attn.A_log": (int(text["linear_num_value_heads"]),),
            "linear_attn.conv1d.weight": (
                linear_qkv,
                1,
                int(text["linear_conv_kernel_dim"]),
            ),
            "linear_attn.dt_bias": (int(text["linear_num_value_heads"]),),
            "linear_attn.in_proj_a.weight": (int(text["linear_num_value_heads"]), h),
            "linear_attn.in_proj_b.weight": (int(text["linear_num_value_heads"]), h),
            "linear_attn.in_proj_qkv.weight": (linear_qkv, h),
            "linear_attn.in_proj_z.weight": (linear_z, h),
            "linear_attn.norm.weight": (int(text["linear_value_head_dim"]),),
            "linear_attn.out_proj.weight": (h, linear_z),
        }[suffix]
    if name == "model.visual.patch_embed.proj.weight":
        return (
            int(vision["hidden_size"]),
            int(vision["in_channels"]),
            int(vision["temporal_patch_size"]),
            int(vision["patch_size"]),
            int(vision["patch_size"]),
        )
    if name == "model.visual.patch_embed.proj.bias":
        return (int(vision["hidden_size"]),)
    if name == "model.visual.pos_embed.weight":
        return (int(vision["num_position_embeddings"]), int(vision["hidden_size"]))
    if name.startswith("model.visual.blocks."):
        suffix = ".".join(name.split(".")[4:])
        vh = int(vision["hidden_size"])
        vf = int(vision["intermediate_size"])
        return {
            "attn.proj.bias": (vh,),
            "attn.proj.weight": (vh, vh),
            "attn.qkv.bias": (3 * vh,),
            "attn.qkv.weight": (3 * vh, vh),
            "mlp.linear_fc1.bias": (vf,),
            "mlp.linear_fc1.weight": (vf, vh),
            "mlp.linear_fc2.bias": (vh,),
            "mlp.linear_fc2.weight": (vh, vf),
            "norm1.bias": (vh,),
            "norm1.weight": (vh,),
            "norm2.bias": (vh,),
            "norm2.weight": (vh,),
        }[suffix]
    if name.startswith("model.visual.merger."):
        suffix = name.removeprefix("model.visual.merger.")
        vh = int(vision["hidden_size"])
        merged = vh * int(vision["spatial_merge_size"]) ** 2
        out = int(vision["out_hidden_size"])
        return {
            "norm.bias": (vh,),
            "norm.weight": (vh,),
            "linear_fc1.bias": (merged,),
            "linear_fc1.weight": (merged, merged),
            "linear_fc2.bias": (out,),
            "linear_fc2.weight": (out, merged),
        }[suffix]
    raise KeyError(name)


def expected_tensor_shapes(config: dict, variant: dict) -> dict[str, tuple[int, ...]]:
    text = config["text_config"]
    vision = config["vision_config"]
    names = [
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
    ]
    for layer in range(int(text["num_hidden_layers"])):
        prefix = f"model.language_model.layers.{layer}."
        names.extend(
            prefix + suffix
            for suffix in [
                "input_layernorm.weight",
                "mlp.down_proj.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "post_attention_layernorm.weight",
            ]
        )
        if text["layer_types"][layer] == "full_attention":
            names.extend(
                prefix + suffix
                for suffix in [
                    "self_attn.k_norm.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.o_proj.weight",
                    "self_attn.q_norm.weight",
                    "self_attn.q_proj.weight",
                    "self_attn.v_proj.weight",
                ]
            )
        else:
            names.extend(
                prefix + suffix
                for suffix in [
                    "linear_attn.A_log",
                    "linear_attn.conv1d.weight",
                    "linear_attn.dt_bias",
                    "linear_attn.in_proj_a.weight",
                    "linear_attn.in_proj_b.weight",
                    "linear_attn.in_proj_qkv.weight",
                    "linear_attn.in_proj_z.weight",
                    "linear_attn.norm.weight",
                    "linear_attn.out_proj.weight",
                ]
            )
    if variant["lm_head"]:
        names.append("lm_head.weight")
    visual = [
        "model.visual.patch_embed.proj.weight",
        "model.visual.patch_embed.proj.bias",
        "model.visual.pos_embed.weight",
    ]
    for layer in range(int(vision["depth"])):
        visual.extend(
            f"model.visual.blocks.{layer}.{suffix}"
            for suffix in [
                "attn.proj.bias",
                "attn.proj.weight",
                "attn.qkv.bias",
                "attn.qkv.weight",
                "mlp.linear_fc1.bias",
                "mlp.linear_fc1.weight",
                "mlp.linear_fc2.bias",
                "mlp.linear_fc2.weight",
                "norm1.bias",
                "norm1.weight",
                "norm2.bias",
                "norm2.weight",
            ]
        )
    visual.extend(
        f"model.visual.merger.{suffix}"
        for suffix in [
            "norm.bias",
            "norm.weight",
            "linear_fc1.bias",
            "linear_fc1.weight",
            "linear_fc2.bias",
            "linear_fc2.weight",
        ]
    )
    names.extend(visual)
    return {name: _shape(config, name) for name in names}


def validate_tensor_inventory(
    inventory: dict[str, tuple[str, tuple[int, ...]]],
    expected: dict[str, tuple[int, ...]],
) -> None:
    for name in inventory:
        if "mtp" in name.lower() or "nextn" in name.lower():
            raise ValueError(f"unexpected MTP tensor {name!r}")
    actual = set(inventory)
    wanted = set(expected)
    if extra := sorted(actual - wanted):
        raise ValueError(f"unexpected tensor {extra[0]!r}")
    if missing := sorted(wanted - actual):
        raise ValueError(f"missing tensor {missing[0]!r}")
    for name, shape in expected.items():
        dtype, actual_shape = inventory[name]
        if dtype != "BF16":
            raise ValueError(f"{name}: dtype {dtype}, expected BF16")
        if tuple(actual_shape) != tuple(shape):
            raise ValueError(f"{name}: shape {actual_shape}, expected {shape}")


def _read_header(path: Path) -> dict:
    with path.open("rb") as source:
        header_len = int.from_bytes(source.read(8), "little")
        return json.loads(source.read(header_len))


def _tensor_entries(source: Path, variant: dict) -> dict[str, tuple[str, tuple[int, ...], Path, int, int]]:
    shards = sorted(source.glob("model*.safetensors"))
    if not shards:
        raise FileNotFoundError("missing MolmoWeb2 safetensors weights")
    expected_shards = {
        name for name in variant["files"] if name.endswith(".safetensors")
    }
    if {path.name for path in shards} != expected_shards:
        raise ValueError("MolmoWeb2 safetensors shard set does not match the pinned release")
    entries = {}
    for shard in shards:
        header = _read_header(shard)
        # The header JSON is read as raw bytes; its exact length is stored in
        # the first eight bytes.
        with shard.open("rb") as file:
            header_len = int.from_bytes(file.read(8), "little")
        base = 8 + header_len
        for name, info in header.items():
            if name == "__metadata__":
                continue
            if name in entries:
                raise ValueError(f"duplicate tensor {name!r} across MolmoWeb2 shards")
            start, end = info["data_offsets"]
            entries[name] = (
                info["dtype"],
                tuple(info["shape"]),
                shard,
                base + start,
                base + end,
            )
    return entries


def _compare_tied_lm_head(entries: dict) -> None:
    if "lm_head.weight" not in entries:
        return
    embed_name = "model.language_model.embed_tokens.weight"
    if embed_name not in entries:
        raise ValueError("tied MolmoWeb2 checkpoint is missing its input embedding")
    embed = entries[embed_name]
    head = entries["lm_head.weight"]
    if embed[1] != head[1] or (embed[4] - embed[3]) != (head[4] - head[3]):
        raise ValueError("tied lm_head.weight shape differs from embed_tokens.weight")
    with embed[2].open("rb") as a, head[2].open("rb") as b:
        a.seek(embed[3])
        b.seek(head[3])
        remaining = embed[4] - embed[3]
        while remaining:
            chunk = min(16 * 1024 * 1024, remaining)
            if a.read(chunk) != b.read(chunk):
                raise ValueError("lm_head.weight differs from embed_tokens.weight despite tie_word_embeddings=true")
            remaining -= chunk


def validate_weights(source: Path, config: dict, variant: dict) -> None:
    entries = _tensor_entries(source, variant)
    inventory = {name: (value[0], value[1]) for name, value in entries.items()}
    if variant["tie_word_embeddings"]:
        _compare_tied_lm_head(entries)
    expected = expected_tensor_shapes(config, variant)
    validate_tensor_inventory(inventory, expected)


def validate_source(source: Path, manifest: dict | None = None) -> tuple[str, dict, dict]:
    manifest = manifest or load_manifest()
    name = identify(source, manifest)
    variant = manifest["variants"][name]
    validate_source_files(source, variant, manifest["common"])
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    validate_config(config, variant)
    validate_tokenizer(source)
    validate_processor(source)
    validate_template(source, variant)
    validate_weights(source, config, variant)
    return name, config, variant


def quantize_args(fmt: str, size: str) -> list[str]:
    # Inherited from the Qwen3.5 UniMerge calibration: protect attention, SSM
    # and FFN projections at the lowest bit-widths.  MolmoWeb2 has not been
    # re-calibrated per checkpoint; the defaults are recorded in validation.md.
    args: list[str] = []
    if fmt == "q2_k":
        ffn = "(ffn_up|ffn_down)=q4_k" if size == "9B" else "ffn_up=q3_k"
        args = ["--tensor-type", "(attn_|ssm_)=q4_k", "--tensor-type", ffn]
    if size == "2B" and fmt == "q4_0":
        args = ["--tensor-type", "attn_qkv=q5_k"]
    if size == "2B" and fmt == "q4_1":
        args = ["--tensor-type", "(ssm_out|ffn_up|ffn_down)=q5_k", "--tensor-type", "attn_qkv=q6_k"]
    if size == "9B" and fmt in ("q2_k", "q3_k_m", "q4_k_m", "q5_k_m", "q6_k", "iq4_xs"):
        embedding = "q6_k" if fmt in ("q2_k", "iq4_xs") else "q8_0"
        args.extend(["--token-embedding-type", embedding])
        if fmt == "q3_k_m":
            args.extend(["--tensor-type", "(attn_|ssm_)=q5_k"])
        if fmt == "q4_k_m":
            args.extend(["--tensor-type", "(attn_qkv|ssm_)=q5_k"])
        if fmt == "q6_k":
            args.extend(["--tensor-type", "(attn_qkv|ssm_)=q8_0"])
    return args


def _check_llama_cpp(llama_cpp: Path) -> None:
    if (llama_cpp / ".git").exists():
        head = subprocess.check_output(
            ["git", "-C", str(llama_cpp), "rev-parse", "HEAD"], text=True
        ).strip()
        if head != LLAMA_CPP_COMMIT:
            raise ValueError(f"expected llama.cpp {LLAMA_CPP_COMMIT}, got {head}")
        if subprocess.check_output(["git", "-C", str(llama_cpp), "status", "--porcelain"]):
            raise ValueError("expected a clean llama.cpp checkout")
        return
    for relative, expected in LLAMA_CPP_FILES.items():
        path = llama_cpp / relative
        if not path.is_file():
            raise FileNotFoundError(f"missing pinned llama.cpp file: {relative}")
        if digest(path) != expected:
            raise ValueError(f"llama.cpp source does not match {LLAMA_CPP_COMMIT}: {relative}")


def build_commands(
    llama_cpp: Path,
    model: Path,
    outfile: Path,
    mmproj_outfile: Path,
    *,
    outtype: str = "bf16",
    model_name: str | None = None,
    python: str = sys.executable,
) -> list[list[str]]:
    model_name = model_name or model.name
    return [
        [python, "-c", _TEXT_CONVERTER, str(llama_cpp), str(model), str(outfile), outtype, model_name],
        [python, "-c", _VISION_CONVERTER, str(llama_cpp), str(model), str(mmproj_outfile), outtype, model_name],
    ]


def export(source: Path, out_dir: Path, llama_cpp: Path, fmt: str) -> tuple[Path, Path]:
    if fmt not in FORMATS:
        raise ValueError(f"unsupported format {fmt!r}")
    name, _config, variant = validate_source(source)
    _check_llama_cpp(llama_cpp)
    if out_dir.exists():
        raise FileExistsError(out_dir)
    base = fmt if fmt in DIRECT else "bf16"
    vision_base = fmt if fmt in DIRECT else "bf16"
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir.parent) as tmp:
        stage = Path(tmp)
        text_base = stage / f"{name}-{base.upper()}.gguf"
        mmproj_base = stage / f"mmproj-{name}-{vision_base.upper()}.gguf"
        commands = build_commands(
            llama_cpp, source, text_base, mmproj_base,
            outtype=base, model_name=name,
        )
        for command in commands:
            subprocess.run(command, check=True)
        text_out = stage / f"{name}-{fmt.upper()}.gguf"
        if fmt != base:
            subprocess.run(
                [
                    str(llama_cpp / "build/bin/llama-quantize"),
                    *quantize_args(fmt, variant["size"]),
                    str(text_base),
                    str(text_out),
                    fmt.upper(),
                ],
                check=True,
            )
            text_base.unlink()
        else:
            text_out = text_base
        final_dir = stage / "final"
        final_dir.mkdir()
        final_text = final_dir / text_out.name
        final_mmproj = final_dir / mmproj_base.name
        # Move through the staging directory so an interrupted export never
        # leaves a half-written file in the requested output directory.
        text_out.rename(final_text)
        mmproj_base.rename(final_mmproj)
        final_dir.rename(out_dir)
    out_dir = out_dir.resolve()
    final_text = out_dir / final_text.name
    final_mmproj = out_dir / final_mmproj.name
    return final_text, final_mmproj


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--llama-cpp", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--format", choices=FORMATS, default="bf16")
    args = parser.parse_args()
    text, mmproj = export(
        args.source.resolve(), args.out_dir.resolve(), args.llama_cpp.resolve(), args.format
    )
    print(text)
    print(mmproj)


if __name__ == "__main__":
    main()
