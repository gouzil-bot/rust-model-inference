# MolmoWeb2

[MolmoWeb2](https://www.modelscope.cn/organization/allenai?tab=model) 是 AllenAI
发布的视觉网页操作模型。模型本身使用
`Qwen3_5ForConditionalGeneration`：语言塔复用仓库现有的 `qwen35`（GDN +
全注意力混合解码器），视觉塔复用 `qwen3vl_merger`。本次适配没有新增算子，
而是在转换器、模型身份、提示词约束和组件校验上补齐 MolmoWeb2 的契约。

## 检查点契约

ModelScope 上的 12 个仓库是 2B / 4B / 9B / 27B 与 final RL / stage1 SFT /
stage2 SFT 的组合：

- final 2B、4B 使用 tied embedding，`lm_head.weight` 不写入 GGUF。
- stage1 / stage2 的 2B、4B 在 safetensors 中带有与 embedding 完全相同的
  `lm_head.weight`；转换器逐字节比较后只保留 tied 表。
- 9B、27B 使用独立输出头。
- 所有发布权重都没有 MTP tensor。转换器固定传入 `--no-nextn`，运行时拒绝
  `--mtp-draft`。
- 27B 的 `output_gate_type="swish"` 对应现有 Qwen3.5 的 SiLU 门控；转换器拒绝
  `sigmoid`，避免把不同架构的门控静默套用到该模型。
- 词表保留 NFC、`tokenizer.ggml.pre="qwen35"` 和发布方的特殊 token。
  单独读取 `tokenizer.json` 会丢失官方 `AutoTokenizer` 使用的 combining-mark
  预分词规则，因此转换器显式写入 NFC 元数据。

完整的仓库 revision、文件 SHA-256 和逐张量契约见
[`tools/converter/molmoweb2/sources.json`](../../tools/converter/molmoweb2/sources.json)。
运行时只识别转换器写入的 12 个 `general.name`；改写 GGUF 内部的模型名会让
文件按普通 Qwen3.5 处理，从而失去 MolmoWeb2 的提示词和输入约束。

## 官方 harness 行为

运行时按 `allenai/molmoweb` 的官方 agent
（`511cd60c89ca2c89fc577e5080c23a312ba8a9a0`）实现以下默认行为：

- 系统提示固定为 `molmoweb`。客户端省略 system turn 时自动补上；显式 system
  turn 只能是第一个消息且内容必须完全相同，developer prompt 会被拒绝。
- `enable_thinking` 固定为 `false`，对应模板里的空 `<think>` 块；显式请求
  thinking 会被拒绝。
- 每次请求最多一张截图，且截图只能属于最新的 user turn；旧的 user turn 只能
  是文本。
- 模型的动作空间是固定的 `computer_use`。请求不能发送 tool definitions，
  也不能使用结构化 `tool_calls` / `tool` role；历史中的 `<tool_call>` 文本会
  作为普通 assistant content 保留并原样返回。
- 不支持视频、音频、embedding、rerank、TTS、MTP、非 F32 KV、`--bench`、
  `--profile`、`--dump-logits` 和内置 `--chat-template` 预设。
- 自定义 `--chat-template-file` 仍可用于诊断，但默认路径始终使用 GGUF 内嵌模板。

官方 agent 的评估策略还固定了 30 步历史裁剪、URL 截断、`temperature=0.7`、
`top_p=0.8` 和 `max_tokens=4096`；这些属于上层浏览器循环策略，本仓库不把它们
硬编码进模型运行时。需要复现官方评估时请在 CLI/HTTP 请求中显式设置这些参数，
不要沿用本仓库为通用推理设置的默认采样值。

## 转换

先准备固定版本的 llama.cpp：

```sh
git clone https://github.com/ggml-org/llama.cpp /path/to/llama-b96806d
git -C /path/to/llama-b96806d checkout b96806d96061049a5b574269b049bf6241d63d46
```

在仓库根目录转换任意一个发布目录。转换器会先校验配置、模板、tokenizer、
全部 safetensors 分片、张量 shape/dtype、tied head 字节和源文件哈希：

```sh
.venv/bin/python -m tools.converter.molmoweb2.convert \
  /path/to/molmoweb2_2B \
  --llama-cpp /path/to/llama-b96806d \
  --format q8_0 \
  --out-dir /path/to/molmoweb2_2B/gguf/q8_0
```

支持的格式为 `bf16`、`f16`、`f32`、`q8_0`、`q4_0`、`q4_1`、`q2_k`、
`q3_k_m`、`q4_k_m`、`q5_k_m`、`q6_k`、`iq4_nl`、`iq4_xs`。直接格式的
主模型和 mmproj 使用同一档存储类型；块量化从 BF16 主模型量化，mmproj
保持 BF16。输出目录必须不存在，转换器使用临时目录原子落盘。

当前真实权重验证只覆盖 2B final 的 BF16、F16、F32、Q8_0 和 Q4_K_M；
其余 11 个发布目录的配置、模板、tokenizer、processor、README 与发布文件
哈希契约已固定并核验，但尚未下载权重做端到端运行。

## CLI

```sh
cargo build --locked --profile release-fast --features vulkan \
  --bin rust-model-inference --bin rust-model-server

MODEL=/path/to/MolmoWeb2-2B-Q8_0.gguf
MMPROJ=/path/to/mmproj-MolmoWeb2-2B-Q8_0.gguf

target/release-fast/rust-model-inference \
  --model "$MODEL" --mmproj "$MMPROJ" \
  --image screenshot.png \
  --prompt 'Find the vegetarian lasagna recipe with at least 4.8 stars.' \
  --temp 0 --max-tokens 64 --compute auto
```

文本-only 输入可以省略 `--mmproj`，但 `--image` 必须同时提供匹配的
`--mmproj`。`--compute cpu`、`--compute auto` 和严格 `--compute vulkan`
都会把语言塔交给共享 Qwen3.5 路径；严格 Vulkan 会报告
`backend=partial mode=mmproj`，因为视觉编码仍有 CPU 步骤，而解码器的实际
设备提交可用 `RMI_COMPUTE_TRACE=1` 观察。模型当前只接受 F32 KV。

官方浏览器动作是带 `<tool_call>` 的普通文本，CLI 会把模型原始输出打印出来；
需要机器可读解析时，按官方 harness 的正则读取 JSON，不要把请求改成
OpenAI structured tools。

## HTTP

```sh
target/release-fast/rust-model-server \
  --model "$MODEL" --mmproj "$MMPROJ" \
  --host 127.0.0.1 --port 8080 --compute auto --max-context 65536
```

`POST /v1/chat/completions` 的 system turn 可以省略（默认 `molmoweb`），也可以
显式发送完全相同的第一个 system turn。截图放在最新 user turn 的
`image_url` content block，文本放在同一 turn：

```json
{
  "model": "MolmoWeb2-2B-Q8_0",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
        {"type": "text", "text": "\nHere is the next screenshot. Think about what to do next."}
      ]
    }
  ],
  "temperature": 0,
  "max_tokens": 64,
  "chat_template_kwargs": {"enable_thinking": false}
}
```

非流式和 `"stream": true` 都可用。`/v1/video/chat` 不注册到 MolmoWeb2，
`/v1/jev/score` 与 `/v1/jev/image` 可以复用 Qwen3.5 的通用评分路径（见
[验证记录](../../tools/oracle/molmoweb2/validation.md)），但它们不属于官方
浏览器 harness，官方对齐结论以 chat / action 路径为准。

## 验证范围

2B final 的真实权重验证结果、逐后端/入口矩阵、tokenizer token ID、JEV 样例、
错误路径和性能见
[`tools/oracle/molmoweb2/validation.md`](../../tools/oracle/molmoweb2/validation.md)。
当前状态是 **Experimental（部分适配）**：

- 已实现并实测：2B final 的 BF16 / F16 / F32 / Q8_0 / Q4_K_M，CPU CLI/HTTP，
  Auto 与严格 Vulkan 的文本解码路径（F32 仅 CPU）。
- 已实现但未实测：4B / 9B / 27B 和所有 stage1 / stage2 的真实权重；
  Q4_0 / Q4_1 / Q2_K / Q3_K_M / Q5_K_M / Q6_K / IQ4_NL / IQ4_XS 的真实推理。
- 未运行：F32 的 Auto/Vulkan（本机 16 GiB 主机不足以同时容纳 7.0 GiB 主模型、
  1.2 GiB mmproj 和设备副本）；JEV 的设备路径；长上下文和网页任务准确率基准。
- 有损算术（BF16/F16/量化、SIMD、Vulkan）不要求逐位一致。验收以 tokenizer
  精确、模型/组件契约精确、官方风格浏览器任务动作一致和错误路径明确为准。
