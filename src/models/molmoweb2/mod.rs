//! MolmoWeb2 keeps the Qwen3.5 decoder and vision encoder.
//!
//! The 12 ModelScope checkpoints differ in size (2B / 4B / 9B / 27B), training
//! stage (final RL, stage1 SFT, stage2 SFT), tied output head and chat
//! template. The converter pins those contracts and writes the checkpoint's
//! own template into the GGUF. At runtime this module keeps that template
//! authoritative and rejects combinations the checkpoints were not trained
//! for.

use crate::app::CliOptions;
use crate::core::scratchpad::KvFormat;
use crate::core::tensor::{require_tensor_meta, GGMLType, MetaValue, MetaValueType, TensorSource};
use crate::core::tokenizer::BPETokenizer;
use std::path::Path;

/// The fixed system prompt used by the official MolmoWeb2 harness.
pub const SYSTEM_PROMPT: &str = "molmoweb";

fn name(source: &dyn TensorSource) -> Option<&str> {
    source
        .metadata("general.name")
        .and_then(MetaValue::to_string_val)
}

pub fn is_model(source: &dyn TensorSource) -> bool {
    source
        .metadata("general.architecture")
        .and_then(MetaValue::to_string_val)
        == Some("qwen35")
        && name(source).and_then(expected_size).is_some()
}

pub fn validate_system_prompt(text: &str) -> Result<(), String> {
    if text == SYSTEM_PROMPT {
        Ok(())
    } else {
        Err(
            "MolmoWeb2 requires the fixed system prompt \"molmoweb\"; custom system/developer prompts are unsupported"
                .into(),
        )
    }
}

/// Whether a rendered prompt ends inside an open `<think>` block.
///
/// The 4B SFT checkpoints ship the Qwen3.5 template that defaults to thinking
/// when `enable_thinking` is undefined; the final and other-stage checkpoints
/// pin the empty think block. Reading the rendered prompt handles both without
/// guessing from the model name.
pub(crate) fn prompt_starts_thinking(tokenizer: &BPETokenizer, ids: &[u32]) -> bool {
    tokenizer
        .decode(&ids[ids.len().saturating_sub(8)..], true)
        .trim_end()
        .ends_with("<think>")
}

fn template_source(source: &dyn TensorSource, file: Option<&Path>) -> Result<String, String> {
    if let Some(path) = file {
        return std::fs::read_to_string(path)
            .map_err(|error| format!("cannot read chat template {}: {error}", path.display()));
    }
    source
        .metadata("tokenizer.chat_template")
        .and_then(|value| value.to_string_val())
        .filter(|value| !value.trim().is_empty())
        .map(str::to_owned)
        .ok_or_else(|| "MolmoWeb2 needs tokenizer.chat_template or --chat-template-file".into())
}

/// MolmoWeb2 was trained with the same `enable_thinking=false` prompt format
/// at every size and stage. The final templates pin it unconditionally; the
/// 4B SFT templates branch, so passing `false` is required there as well.
pub(crate) fn validate_thinking(
    _source: &dyn TensorSource,
    _template_file: Option<&Path>,
    enable_thinking: Option<bool>,
) -> Result<(), String> {
    if enable_thinking == Some(true) {
        return Err(
            "MolmoWeb2 uses the fixed enable_thinking=false prompt format; --thinking / enable_thinking=true is unsupported"
                .into(),
        );
    }
    Ok(())
}

pub fn validate_options(options: &CliOptions, source: &dyn TensorSource) -> Result<(), String> {
    template_source(source, options.chat_template_file.as_deref())?;
    validate_thinking(
        source,
        options.chat_template_file.as_deref(),
        options.thinking,
    )?;
    if options.invalid_kv_cache
        || (options.kv_format_explicit && options.kv_format != KvFormat::F32)
    {
        return Err("MolmoWeb2 supports only --kv-cache f32".into());
    }
    if options.video.is_some() {
        return Err("MolmoWeb2 supports text and a single image; video is not supported".into());
    }
    if !options.previous_images.is_empty() {
        return Err("MolmoWeb2 supports at most one screenshot per request".into());
    }
    if options.effective_mtp_draft() > 0 {
        return Err("MolmoWeb2 checkpoints do not carry an MTP draft head".into());
    }
    for (enabled, flag) in [
        (options.embedding, "--embedding"),
        (options.rerank, "--rerank"),
        (options.tts, "--tts"),
        (options.audio.is_some(), "--audio"),
        (options.bench, "--bench"),
        (options.profile, "--profile"),
        (options.dump_logits, "--dump-logits"),
        (options.chat_template.is_some(), "--chat-template"),
    ] {
        if enabled {
            return Err(format!("{flag} is not supported for MolmoWeb2"));
        }
    }
    if options
        .image
        .as_deref()
        .is_some_and(|path| path.as_os_str().is_empty())
    {
        return Err("Missing value for --image".into());
    }
    if options.image.is_some()
        && options
            .mmproj
            .as_deref()
            .is_none_or(|path| path.as_os_str().is_empty())
    {
        return Err("MolmoWeb2 image input requires a matching --mmproj".into());
    }
    Ok(())
}

fn expected_size(name: &str) -> Option<(usize, usize, usize, usize)> {
    match name {
        "MolmoWeb2-2B" | "MolmoWeb2-2B-stage1" | "MolmoWeb2-2B-stage2" => {
            Some((2048, 24, 1024, 24))
        }
        "MolmoWeb2-4B" | "MolmoWeb2-4B-stage1" | "MolmoWeb2-4B-stage2" => {
            Some((2560, 32, 1024, 24))
        }
        "MolmoWeb2-9B" | "MolmoWeb2-9B-stage1" | "MolmoWeb2-9B-stage2" => {
            Some((4096, 32, 1152, 27))
        }
        "MolmoWeb2-27B" | "MolmoWeb2-27B-stage1" | "MolmoWeb2-27B-stage2" => {
            Some((5120, 64, 1152, 27))
        }
        _ => None,
    }
}

pub fn validate_components(
    decoder: &dyn TensorSource,
    projector: &dyn TensorSource,
) -> Result<(), String> {
    let decoder_is_model = is_model(decoder);
    let projector_is_model = name(projector).and_then(expected_size).is_some();
    if !decoder_is_model && !projector_is_model {
        return Ok(());
    }
    let decoder_name = name(decoder).unwrap_or("<unnamed>");
    let projector_name = name(projector).unwrap_or("<unnamed>");
    if !decoder_is_model || !projector_is_model {
        return Err(format!(
            "MolmoWeb2 needs a matching Qwen3.5 decoder and vision projector, got {decoder_name} and {projector_name}"
        ));
    }
    let Some((width, _layers, visual, vision_layers)) = expected_size(decoder_name) else {
        return Err(format!("unknown MolmoWeb2 checkpoint name: {decoder_name}"));
    };
    if decoder_name != projector_name
        || projector
            .metadata("general.architecture")
            .and_then(MetaValue::to_string_val)
            != Some("clip")
        || projector
            .metadata("clip.projector_type")
            .and_then(MetaValue::to_string_val)
            != Some("qwen3vl_merger")
        || decoder
            .metadata("qwen35.embedding_length")
            .and_then(MetaValue::to_u64)
            != Some(width as u64)
    {
        return Err(format!(
            "MolmoWeb2 needs a matching Qwen3.5 decoder and vision projector, got {decoder_name} and {projector_name}"
        ));
    }
    for (key, value) in [
        ("clip.vision.projection_dim", width as u64),
        ("clip.vision.embedding_length", visual as u64),
        ("clip.vision.block_count", vision_layers as u64),
        ("clip.vision.patch_size", 16),
        ("clip.vision.spatial_merge_size", 2),
        ("clip.vision.image_size", 768),
        ("clip.vision.image_min_pixels", 65536),
        ("clip.vision.image_max_pixels", 16777216),
    ] {
        if projector.metadata(key).and_then(MetaValue::to_u64) != Some(value) {
            return Err(format!("MolmoWeb2 projector requires {key} = {value}"));
        }
    }
    if let Some(mask) = projector.metadata("clip.vision.is_deepstack_layers") {
        match mask {
            MetaValue::Array(MetaValueType::Bool, flags)
                if flags
                    .iter()
                    .all(|value| matches!(value, MetaValue::Bool(false))) => {}
            _ => return Err("MolmoWeb2 requires a vision projector without DeepStack".into()),
        }
    }
    require_tensor_meta(
        projector,
        "mm.2.weight",
        &[4 * visual as u64, width as u64],
        &[GGMLType::F32, GGMLType::F16, GGMLType::BF16, GGMLType::Q8_0],
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tensor::{GGMLType, MetaValue, TensorInfo, TensorSource};
    use std::collections::HashMap;

    struct Metadata(HashMap<String, MetaValue>);

    impl TensorSource for Metadata {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            self.0.get(key)
        }
        fn tensor_info(&self, _: &str) -> Option<&crate::core::tensor::TensorInfo> {
            panic!("metadata-only test source")
        }
        fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
            panic!("metadata-only test source")
        }
    }

    fn source(name: &str, template: &str) -> Metadata {
        Metadata(HashMap::from([
            (
                "general.architecture".into(),
                MetaValue::String("qwen35".into()),
            ),
            ("general.name".into(), MetaValue::String(name.into())),
            (
                "tokenizer.chat_template".into(),
                MetaValue::String(template.into()),
            ),
        ]))
    }

    struct ComponentSource {
        metadata: HashMap<String, MetaValue>,
        tensors: HashMap<String, TensorInfo>,
    }

    impl TensorSource for ComponentSource {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            self.metadata.get(key)
        }

        fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
            self.tensors.get(name)
        }

        fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
            None
        }
    }

    fn decoder(name: &str, width: u64) -> ComponentSource {
        ComponentSource {
            metadata: HashMap::from([
                (
                    "general.architecture".into(),
                    MetaValue::String("qwen35".into()),
                ),
                ("general.name".into(), MetaValue::String(name.into())),
                (
                    "qwen35.embedding_length".into(),
                    MetaValue::Uint32(width as u32),
                ),
            ]),
            tensors: HashMap::new(),
        }
    }

    fn projector(name: &str, width: u64, visual: u64, layers: u64) -> ComponentSource {
        ComponentSource {
            metadata: HashMap::from([
                (
                    "general.architecture".into(),
                    MetaValue::String("clip".into()),
                ),
                ("general.name".into(), MetaValue::String(name.into())),
                (
                    "clip.projector_type".into(),
                    MetaValue::String("qwen3vl_merger".into()),
                ),
                (
                    "clip.vision.projection_dim".into(),
                    MetaValue::Uint32(width as u32),
                ),
                (
                    "clip.vision.embedding_length".into(),
                    MetaValue::Uint32(visual as u32),
                ),
                (
                    "clip.vision.block_count".into(),
                    MetaValue::Uint32(layers as u32),
                ),
                ("clip.vision.patch_size".into(), MetaValue::Uint32(16)),
                (
                    "clip.vision.spatial_merge_size".into(),
                    MetaValue::Uint32(2),
                ),
                ("clip.vision.image_size".into(), MetaValue::Uint32(768)),
                (
                    "clip.vision.image_min_pixels".into(),
                    MetaValue::Uint32(65536),
                ),
                (
                    "clip.vision.image_max_pixels".into(),
                    MetaValue::Uint32(16777216),
                ),
            ]),
            tensors: HashMap::from([(
                "mm.2.weight".into(),
                TensorInfo {
                    name: "mm.2.weight".into(),
                    dims: vec![4 * visual, width],
                    ggml_type: GGMLType::BF16,
                    offset: 0,
                },
            )]),
        }
    }

    #[test]
    fn molmoweb2_defaults_to_the_official_system_prompt_and_one_screenshot() {
        assert_eq!(SYSTEM_PROMPT, "molmoweb");
        let mut options = CliOptions::default();
        let source = source("MolmoWeb2-2B", "<think>\n\n</think>\n\n");
        options.previous_images = vec!["first.png".into()];
        options.image = Some("second.png".into());
        options.mmproj = Some("mmproj.gguf".into());
        assert!(validate_options(&options, &source)
            .unwrap_err()
            .contains("one screenshot"));
    }

    #[test]
    fn thinking_is_fixed_off_for_every_variant() {
        let source = source("MolmoWeb2-4B-stage1", "");
        assert!(validate_thinking(&source, None, Some(true))
            .unwrap_err()
            .contains("enable_thinking=false"));
        assert!(validate_thinking(&source, None, Some(false)).is_ok());
        assert!(validate_thinking(&source, None, None).is_ok());
    }

    #[test]
    fn model_identity_requires_both_name_and_architecture() {
        let base_source = source("MolmoWeb2-2B", "");
        assert!(is_model(&base_source));
        for name in [
            "MolmoWeb2-2B-stage1",
            "MolmoWeb2-2B-stage2",
            "MolmoWeb2-4B",
            "MolmoWeb2-4B-stage1",
            "MolmoWeb2-4B-stage2",
            "MolmoWeb2-9B",
            "MolmoWeb2-9B-stage1",
            "MolmoWeb2-9B-stage2",
            "MolmoWeb2-27B",
            "MolmoWeb2-27B-stage1",
            "MolmoWeb2-27B-stage2",
        ] {
            assert!(is_model(&source(name, "")), "{name}");
        }
        assert!(!is_model(&source("MolmoWeb2-2B-experimental", "")));
        let wrong = Metadata(HashMap::from([
            (
                "general.architecture".into(),
                MetaValue::String("qwen35moe".into()),
            ),
            (
                "general.name".into(),
                MetaValue::String("MolmoWeb2-2B".into()),
            ),
        ]));
        assert!(!is_model(&wrong));
    }

    #[test]
    fn system_prompt_is_fixed_to_the_official_harness() {
        assert!(validate_system_prompt("molmoweb").is_ok());
        assert!(validate_system_prompt("You are a helpful assistant")
            .unwrap_err()
            .contains("fixed system prompt"));
    }

    #[test]
    fn components_must_match_the_pinned_decoder_contract() {
        let text = decoder("MolmoWeb2-2B", 2048);
        let vision = projector("MolmoWeb2-2B", 2048, 1024, 24);
        assert!(validate_components(&text, &vision).is_ok());

        let wrong_name = projector("MolmoWeb2-4B", 2048, 1024, 24);
        assert!(validate_components(&text, &wrong_name)
            .unwrap_err()
            .contains("matching Qwen3.5 decoder"));

        let mut wrong_shape = projector("MolmoWeb2-2B", 2048, 1024, 24);
        wrong_shape.tensors.get_mut("mm.2.weight").unwrap().dims = vec![2048, 2048];
        assert!(validate_components(&text, &wrong_shape)
            .unwrap_err()
            .contains("mm.2.weight"));
    }
}
