import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from tools.converter.molmoweb2.convert import (
    LLAMA_CPP_COMMIT,
    build_commands,
    expected_tensor_shapes,
    load_manifest,
    quantize_args,
    validate_config,
    validate_source_files,
    validate_tensor_inventory,
    validate_template,
)


def processor_config() -> dict:
    return {
        "image_processor": {
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "merge_size": 2,
            "patch_size": 16,
            "size": {"longest_edge": 16777216, "shortest_edge": 65536},
            "temporal_patch_size": 2,
        },
        "video_processor": {
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "merge_size": 2,
            "patch_size": 16,
            "size": {"longest_edge": 25165824, "shortest_edge": 4096},
            "temporal_patch_size": 2,
        },
    }


def model_config(size: str = "2B") -> dict:
    dims = {
        "2B": (2048, 24, 8, 2, 6144, 16, 24, 1024, 4096, True),
        "4B": (2560, 32, 16, 4, 9216, 32, 24, 1024, 4096, True),
        "9B": (4096, 32, 16, 4, 12288, 32, 27, 1152, 4304, False),
        "27B": (5120, 64, 24, 4, 17408, 48, 27, 1152, 4304, False),
    }[size]
    hidden, layers, heads, kv, ffn, linear_v, vdepth, vhidden, vffn, tie = dims
    text = {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attn_output_gate": True,
        "dtype": "bfloat16",
        "eos_token_id": 248044,
        "full_attention_interval": 4,
        "head_dim": 256,
        "hidden_act": "silu",
        "hidden_size": hidden,
        "intermediate_size": ffn,
        "layer_types": [
            "linear_attention" if i % 4 != 3 else "full_attention"
            for i in range(layers)
        ],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": linear_v,
        "linear_value_head_dim": 128,
        "max_position_embeddings": 262144,
        "mamba_ssm_dtype": "float32",
        "model_type": "qwen3_5_text",
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "num_attention_heads": heads,
        "num_hidden_layers": layers,
        "num_key_value_heads": kv,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "tie_word_embeddings": tie,
        "vocab_size": 248320,
    }
    if size == "27B":
        text["output_gate_type"] = "swish"
        text["bos_token_id"] = 248044
    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "eos_token_id": 248046,
        "image_token_id": 248056,
        "model_type": "qwen3_5",
        "pad_token_id": 248044,
        "tie_word_embeddings": tie,
        "text_config": text,
        "video_token_id": 248057,
        "vision_config": {
            "deepstack_visual_indexes": [],
            "depth": vdepth,
            "dtype": "bfloat16",
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": vhidden,
            "in_channels": 3,
            "intermediate_size": vffn,
            "model_type": "qwen3_5_vision",
            "num_heads": 16,
            "num_position_embeddings": 2304,
            "out_hidden_size": hidden,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
        "vision_end_token_id": 248054,
        "vision_start_token_id": 248053,
    }


def variant(size: str = "2B", *, stage: str = "final", thinking: str = "fixed_off") -> dict:
    return {
        "size": size,
        "stage": stage,
        "tie_word_embeddings": size in ("2B", "4B"),
        "lm_head": size in ("9B", "27B") or stage != "final",
        "thinking": thinking,
    }


class MolmoWeb2ContractTest(unittest.TestCase):
    def test_all_sizes_match_their_pinned_configs(self):
        for size in ("2B", "4B", "9B", "27B"):
            with self.subTest(size=size):
                validate_config(model_config(size), variant(size))

    def test_rejects_nearby_architecture_and_wrong_vision_width(self):
        invalid = model_config()
        invalid["architectures"] = ["Qwen3VLForConditionalGeneration"]
        with self.assertRaisesRegex(ValueError, "architecture"):
            validate_config(invalid, variant())
        invalid = model_config()
        invalid["vision_config"]["out_hidden_size"] = 4096
        with self.assertRaisesRegex(ValueError, "out_hidden_size"):
            validate_config(invalid, variant())

    def test_rejects_sigmoid_output_gate(self):
        invalid = model_config()
        invalid["text_config"]["output_gate_type"] = "sigmoid"
        with self.assertRaisesRegex(ValueError, "output_gate_type"):
            validate_config(invalid, variant())

    def test_catalogues_every_tensor_for_all_sizes(self):
        counts = {"2B": 617, "4B": 723, "9B": 760, "27B": 1184}
        for size, count in counts.items():
            with self.subTest(size=size):
                shapes = expected_tensor_shapes(model_config(size), variant(size))
                self.assertEqual(len(shapes), count)
        shapes = expected_tensor_shapes(model_config(), variant())
        self.assertEqual(
            shapes["model.visual.patch_embed.proj.weight"], (1024, 3, 2, 16, 16)
        )
        self.assertEqual(shapes["model.visual.merger.linear_fc2.weight"], (2048, 4096))

    def test_sft_tied_head_is_catalogued_and_compared(self):
        shapes = expected_tensor_shapes(
            model_config(), variant(stage="stage1")
        )
        self.assertIn("lm_head.weight", shapes)
        self.assertEqual(shapes["lm_head.weight"], (248320, 2048))

    def test_rejects_unknown_wrong_dtype_and_mtp_tensors(self):
        shapes = expected_tensor_shapes(model_config(), variant())
        inventory = {name: ("BF16", shape) for name, shape in shapes.items()}
        inventory["extra.weight"] = ("BF16", (1,))
        with self.assertRaisesRegex(ValueError, "unexpected tensor"):
            validate_tensor_inventory(inventory, shapes)
        inventory.pop("extra.weight")
        inventory["model.language_model.norm.weight"] = ("F16", (2048,))
        with self.assertRaisesRegex(ValueError, "dtype"):
            validate_tensor_inventory(inventory, shapes)
        inventory["model.language_model.norm.weight"] = ("BF16", (2048,))
        inventory["mtp.fc.weight"] = ("BF16", (2048, 4096))
        with self.assertRaisesRegex(ValueError, "MTP"):
            validate_tensor_inventory(inventory, shapes)

    def test_pinned_template_comment_is_not_thinking_support(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pinned = "{# enable_thinking: false #}<|vision_start|><|image_pad|><|vision_end|><|im_start|><|im_end|>"
            (root / "chat_template.jinja").write_text(pinned, encoding="utf-8")
            validate_template(root, variant())
            with self.assertRaisesRegex(ValueError, "enable_thinking"):
                validate_template(root, variant(thinking="template"))
            (root / "chat_template.jinja").write_text(
                pinned + "{% if enable_thinking is defined %}{% endif %}",
                encoding="utf-8",
            )
            validate_template(root, variant("4B", stage="stage1", thinking="template"))

    def test_quantize_args_keep_qwen35_protections(self):
        self.assertEqual(
            quantize_args("q2_k", "9B"),
            [
                "--tensor-type", "(attn_|ssm_)=q4_k",
                "--tensor-type", "(ffn_up|ffn_down)=q4_k",
                "--token-embedding-type", "q6_k",
            ],
        )
        self.assertEqual(quantize_args("q4_0", "2B"), ["--tensor-type", "attn_qkv=q5_k"])
        self.assertIn("--token-embedding-type", quantize_args("q4_k_m", "9B"))
        self.assertEqual(quantize_args("q4_k_m", "27B"), [])

    def test_commands_pin_oracle_and_patch_contracts(self):
        commands = build_commands(
            Path("/opt/llama.cpp"),
            Path("/models/molmoweb2"),
            Path("/out/MolmoWeb2-2B-BF16.gguf"),
            Path("/out/mmproj-MolmoWeb2-2B-BF16.gguf"),
            outtype="bf16",
            model_name="MolmoWeb2-2B",
            python="python3",
        )
        self.assertEqual(commands[0][:2], ["python3", "-c"])
        self.assertIn("tokenizer.ggml.normalizer.nfc", commands[0][2])
        self.assertIn("--no-nextn", commands[0][2])
        self.assertIn("--model-name", commands[0][2])
        self.assertEqual(
            commands[0][-5:],
            ["/opt/llama.cpp", "/models/molmoweb2", "/out/MolmoWeb2-2B-BF16.gguf", "bf16", "MolmoWeb2-2B"],
        )
        self.assertIn("add_vision_min_pixels", commands[1][2])
        self.assertIn("clip.vision.video_min_pixels", commands[1][2])
        self.assertIn("--mmproj", commands[1][2])
        self.assertEqual(LLAMA_CPP_COMMIT, "b96806d96061049a5b574269b049bf6241d63d46")

    def test_text_wrapper_adds_nfc_and_drops_tied_lm_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "conversion").mkdir()
            (root / "conversion/__init__.py").touch()
            (root / "conversion/qwen.py").write_text(
                """
class Writer:
    def __init__(self):
        self.values = {}
    def add_bool(self, key, value):
        self.values[key] = value
class Qwen3_5TextModel:
    hparams = {"tie_word_embeddings": True}
    def __init__(self):
        self.gguf_writer = Writer()
    def set_vocab(self):
        pass
    @classmethod
    def filter_tensors(cls, item):
        return item
""",
                encoding="utf-8",
            )
            (root / "convert_hf_to_gguf.py").write_text(
                """
import json, sys
from pathlib import Path
from conversion.qwen import Qwen3_5TextModel
def main():
    model = Qwen3_5TextModel()
    model.set_vocab()
    kept = []
    for name in ("lm_head.weight", "model.language_model.embed_tokens.weight"):
        result = model.filter_tensors((name, None))
        if result is not None:
            kept.append(result[0])
    Path(sys.argv[sys.argv.index("--outfile") + 1]).write_text(json.dumps({
        "metadata": model.gguf_writer.values,
        "kept": kept,
        "argv": sys.argv[1:],
    }))
if __name__ == "__main__":
    main()
""",
                encoding="utf-8",
            )
            output = root / "text.gguf"
            command = build_commands(
                root, root, output, root / "mmproj.gguf",
                outtype="bf16", model_name="MolmoWeb2-2B",
            )[0]
            subprocess.run(command, check=True)
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["metadata"], {"tokenizer.ggml.normalizer.nfc": True})
            self.assertEqual(result["kept"], ["model.language_model.embed_tokens.weight"])
            self.assertIn("--no-nextn", result["argv"])
            self.assertIn("MolmoWeb2-2B", result["argv"])

    def test_vision_wrapper_writes_pixel_budgets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "processor_config.json").write_text(
                json.dumps(processor_config()), encoding="utf-8"
            )
            (root / "conversion").mkdir()
            (root / "conversion/__init__.py").touch()
            (root / "conversion/qwen3vl.py").write_text(
                """
class Writer:
    def __init__(self):
        self.values = {}
    def add_vision_min_pixels(self, value):
        self.values["clip.vision.image_min_pixels"] = value
    def add_vision_max_pixels(self, value):
        self.values["clip.vision.image_max_pixels"] = value
    def add_uint32(self, key, value):
        self.values[key] = value
class Qwen3VLVisionModel:
    def __init__(self):
        self.gguf_writer = Writer()
    def set_gguf_parameters(self):
        self.gguf_writer.values["base"] = True
""",
                encoding="utf-8",
            )
            (root / "convert_hf_to_gguf.py").write_text(
                """
import json, sys
from pathlib import Path
from conversion.qwen3vl import Qwen3VLVisionModel
def main():
    model = Qwen3VLVisionModel()
    model.set_gguf_parameters()
    Path(sys.argv[sys.argv.index("--outfile") + 1]).write_text(json.dumps(model.gguf_writer.values))
if __name__ == "__main__":
    main()
""",
                encoding="utf-8",
            )
            output = root / "mmproj.gguf"
            command = build_commands(
                root, root, root / "text.gguf", output,
                outtype="bf16", model_name="MolmoWeb2-2B",
            )[1]
            subprocess.run(command, check=True)
            self.assertEqual(
                json.loads(output.read_text(encoding="utf-8")),
                {
                    "base": True,
                    "clip.vision.image_min_pixels": 65536,
                    "clip.vision.image_max_pixels": 16777216,
                    "clip.vision.video_min_pixels": 4096,
                    "clip.vision.video_max_pixels": 25165824,
                },
            )

    def test_manifest_pins_every_model_revision(self):
        manifest = load_manifest()
        self.assertEqual(len(manifest["variants"]), 12)
        for name, variant in manifest["variants"].items():
            with self.subTest(name=name):
                revision = variant["revision"]
                self.assertEqual(len(revision), 40)
                int(revision, 16)

    def test_missing_pinned_readme_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            variant = {
                "files": {},
                "readme": {"sha256": "0" * 64},
            }
            with self.assertRaisesRegex(FileNotFoundError, "README.md"):
                validate_source_files(root, variant, {}, check_weights=False)
            (root / "README.md").write_text("license and model card\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "README.md"):
                validate_source_files(root, variant, {}, check_weights=False)


if __name__ == "__main__":
    unittest.main()
