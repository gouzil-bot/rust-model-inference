//! Real-model smoke for `KvFormat::for_this_cpu()`.
//!
//! Set `RMI_KV_FORMAT_MODEL` to a Qwen3 GGUF (the repository's Qwen3-0.6B
//! Q8_0 is enough):
//!
//! ```sh
//! RMI_KV_FORMAT_MODEL=/path/to/Qwen3-0.6B-Q8_0.gguf \
//!   cargo test --locked --test kv_format_cpu_selection -- --nocapture
//! ```

use std::path::PathBuf;
use std::sync::Arc;

use rust_model_inference::app::text::{build_text_runtime, RuntimeOptions};
use rust_model_inference::compute::ComputePolicy;
use rust_model_inference::core::loader::GGUFLoader;
use rust_model_inference::core::tensor::TensorSource;
use rust_model_inference::core::tokenizer::{BPETokenizer, EncodeOptions};
use rust_model_inference::ops::generation_runtime::{CollectSink, GenerationRequest, TextRuntime};
use rust_model_inference::{ComputePool, KvFormat};

fn model_path() -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os("RMI_KV_FORMAT_MODEL")?);
    path.is_file().then_some(path)
}

fn runtime(
    source: Arc<dyn TensorSource>,
    tokenizer: Arc<BPETokenizer>,
    arch: &str,
    format: KvFormat,
) -> Box<dyn TextRuntime> {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(4);
    let options =
        RuntimeOptions::from_model(source, Arc::new(ComputePool::new(threads)), tokenizer)
            .with_compute(ComputePolicy::Cpu)
            .with_threads(threads)
            .with_max_context(512)
            .with_kv_format(format);
    build_text_runtime(arch, options).expect("build Qwen3 text runtime")
}

fn run(
    source: Arc<dyn TensorSource>,
    tokenizer: Arc<BPETokenizer>,
    arch: &str,
    format: KvFormat,
    prompt: &[u32],
) -> (Vec<f32>, Vec<u32>, String) {
    let mut runtime = runtime(source, tokenizer, arch, format);
    let mut request = GenerationRequest::new(prompt.to_vec(), 6);
    request.sampling.temperature = 0.0;
    request.sampling.top_k = 1;
    request.sampling.seed = Some(0);

    let logits = runtime.logits(&request).expect("score prompt");
    let mut sink = CollectSink::default();
    let generated = runtime
        .generate(&request, &mut sink)
        .expect("generate greedily");
    (logits, generated.token_ids, generated.text)
}

#[test]
fn auto_selection_matches_explicit_same_precision_on_a_real_model() {
    let Some(path) = model_path() else {
        eprintln!("skipping: set RMI_KV_FORMAT_MODEL to a Qwen3 GGUF");
        return;
    };
    let source: Arc<dyn TensorSource> = Arc::new(
        GGUFLoader::from_file(&path)
            .unwrap_or_else(|error| panic!("open {}: {error}", path.display())),
    );
    let arch = source
        .metadata("general.architecture")
        .and_then(|value| value.to_string_val())
        .expect("model architecture")
        .to_string();
    assert_eq!(arch, "qwen3", "this smoke uses the Qwen3 runtime");
    let tokenizer = Arc::new(
        BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned())
            .expect("model tokenizer"),
    );
    let prompt = tokenizer.encode("2 + 3 =", EncodeOptions::default());

    let automatic = KvFormat::for_this_cpu();
    let explicit = match automatic {
        KvFormat::F32 => KvFormat::F32,
        KvFormat::F16 => KvFormat::F16,
    };
    eprintln!("KvFormat::for_this_cpu() selected {automatic:?}");

    let (auto_logits, auto_tokens, auto_text) =
        run(source.clone(), tokenizer.clone(), &arch, automatic, &prompt);
    let (explicit_logits, explicit_tokens, explicit_text) =
        run(source, tokenizer, &arch, explicit, &prompt);

    assert_eq!(auto_logits.len(), explicit_logits.len());
    let max_abs = auto_logits
        .iter()
        .zip(&explicit_logits)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f32, f32::max);
    assert_eq!(
        max_abs, 0.0,
        "automatic and explicit {explicit:?} logits must follow the same path"
    );
    assert_eq!(auto_tokens, explicit_tokens);
    assert_eq!(auto_text, explicit_text);
}
