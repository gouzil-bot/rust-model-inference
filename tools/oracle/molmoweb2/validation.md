# MolmoWeb2 Validation

日期：2027-01-02<br>
主机：Apple M4、16 GiB 统一内存、macOS 27.2.1（26B131）<br>
构建：`release-fast --features vulkan`，8 threads，F32 KV，greedy

官方参考固定为 `allenai/molmoweb@511cd60c89ca2c89fc577e5080c23a312ba8a9a0`
与 llama.cpp `b96806d96061049a5b574269b049bf6241d63d46`。本次下载并运行的真实
权重只有 2B final；其余 11 个仓库按 `sources.json` 的固定 revision 拉取了配置、
模板、tokenizer、processor、README 等非权重文件，逐个核对 size/SHA-256 并执行
`validate_config` / `validate_tokenizer` / `validate_processor` /
`validate_template`，12/12 通过；没有下载这些仓库的 safetensors，因此它们的
实际张量清单和端到端运行仍未验证。

## 离散契约

2B final 的源 safetensors 为 4,426,558,832 bytes，SHA-256
`f100dc14dcebb90d9a6745df1aae19fa4f9c0dc41b4d4dbb47dc77b7c9c9cb3f`。
转换器验证了：

- `general.architecture=qwen35`、`general.name=MolmoWeb2-2B`；
- text GGUF 320 张量，mmproj 298 张量，均无 `mtp`/`nextn` tensor；
- `tokenizer.ggml.pre=qwen35`、`tokenizer.ggml.normalizer.nfc=true`；
- mmproj 为 `clip` + `qwen3vl_merger`，`projection_dim=2048`、
  `embedding_length=1024`、`block_count=24`、`patch_size=16`、
  `spatial_merge_size=2`、无 DeepStack，像素预算
  `65536..16777216`。

### Tokenizer / chat template

用官方 `AutoTokenizer.from_pretrained`（本地 2B final 目录）与 Rust CLI 的
`[RUST_TOKENS]` 逐项比较：

- `café` 与 `cafe\u0301` 在官方和 Rust 中都得到相同 23 个 ID：
  `[248045,8678,198,42872,76,358,2967,248046,198,248045,846,198,895,56868,248046,198,248045,74455,198,248068,271,248069,271]`。
- 官方带图模板（system `molmoweb`、user `[image, "\nDescribe the image."]`、
  `enable_thinking=false`）得到 29 个 ID，其中 1 个 `<|image_pad|>`：
  `[248045,8678,198,42872,76,358,2967,248046,198,248045,846,198,248053,248056,248054,198,72240,279,2099,13,248046,198,248045,74455,198,248068,271,248069,271]`。
  Rust 把 64×64 红图展开为 64 个视觉 token，得到同样的 92 个 ID（29 - 1 + 64）。
- system 提示词缺省注入为 `molmoweb`，thinking 缺省为 `false`；两者的行为已在
  Rust 单测和真实 HTTP 错误路径中覆盖。

## 入口矩阵

“Auto”在本机实际选择 Vulkan 解码器；“Vulkan”是严格设备模式，启动时报告
`backend=partial mode=mmproj`，因为视觉编码仍含 CPU 步骤。`RMI_COMPUTE_TRACE=1`
的模型生成日志显示 `scope=resident_hybrid_decoder backend=Vulkan rows=...`。
提示词预处理 task 本身不执行 forward，严格模式会在该 task 结束时打印一次
`device submissions = 0`；随后生成 task 的提交计数递增。这是日志分段，不是
解码回退 CPU。

| 能力 | 权重格式 | 计算/KV | 后端 | CLI | HTTP | 实际证据 |
|---|---|---|---|---|---|---|
| 文本 + 单图生成 | BF16 | F32 | cpu | 通过 | 通过（JSON） | 红图 91 prompt / 16 token；浏览器图输出同一卡片动作；`bf16-cpu` |
| 文本 + 单图生成 | BF16 | F32 | auto | 通过 | 通过 | `backend=Vulkan`，64-row 提交计数 20→27 |
| 文本 + 单图生成 | BF16 | F32 | vulkan | 通过 | 通过 | `backend=Vulkan`，严格模式仍执行解码器提交 |
| 文本 + 单图生成 | F16 | F32 | cpu | 通过 | 通过（JSON/SSE） | 红图输出 `computer_use` 前缀；8 token |
| 文本 + 单图生成 | F16 | F32 | auto | 通过 | 通过 | Vulkan 启动与 `Qwen3 Vulkan` 检查；8 token |
| 文本 + 单图生成 | F16 | F32 | vulkan | 通过 | 通过 | 严格模式 `backend=partial mode=mmproj` + Vulkan 解码 |
| 文本 + 单图生成 | Q8_0 | F32 | cpu | 通过 | 通过（JSON/SSE） | 红图 91/16；浏览器图 958/64；JEV 见下 |
| 文本 + 单图生成 | Q8_0 | F32 | auto | 通过 | 通过 | 64-row 提交 24731→24744；Vulkan |
| 文本 + 单图生成 | Q8_0 | F32 | vulkan | 通过 | 通过（JSON/SSE） | 64-row 提交 24731→24744；Vulkan |
| 文本 + 单图生成 | Q4_K_M | F32 | cpu | 通过 | 通过（JSON/SSE） | 红图 91/16；浏览器图 958/64 |
| 文本 + 单图生成 | Q4_K_M | F32 | auto | 通过 | 通过 | 64-row 提交 27→40；Vulkan |
| 文本 + 单图生成 | Q4_K_M | F32 | vulkan | 通过 | 通过 | 64-row 提交 27→40；Vulkan |
| 文本 + 单图生成 | F32 | F32 | cpu | 通过 | 通过 | 红图 91/8；7.0 GiB 主模型 + 1.2 GiB mmproj |
| 文本 + 单图生成 | F32 | F32 | auto/vulkan | 未运行 | 未运行 | 16 GiB 主机无法同时容纳主模型、mmproj 和设备副本 |
| 文本生成（无图） | Q8_0 | F32 | cpu | 通过（不传 `--mmproj`） | 通过（JSON） | `Hello` 22 prompt token，含固定 system `molmoweb`；HTTP `hi` 200 |
| 文本生成（无图） | Q8_0 | F32 | cpu | 通过（ngram） | 未运行 | `--ngram-draft 2 --ngram-lookup 2`，8/8 无草稿接受但输出与 greedy 相同 |
| JEV 文本 | Q8_0 | F32 | cpu | 通过 | 通过 | 官方/HTTP 概率 A=0.976379、B=0.023621 |
| JEV 图像 | Q8_0 | F32 | cpu | 通过 | 通过 | 红图 A=0.972649、B=0.027351；CLI/HTTP 相同 |
| JEV 图像/文本 | Q8_0 | F32 | auto/vulkan | 未运行 | 未运行 | JEV 只验证 CPU 路径 |
| 视频、音频、embedding、rerank、TTS | — | — | — | 明确拒绝 | 路由未注册/400 | CLI 与 HTTP 错误路径 |

所有“通过”的 CLI 都使用 `--temp 0`；HTTP 使用 `temperature: 0`。图片路径均使用
匹配的 mmproj。表格中未列出的 4B/9B/27B、stage1/stage2、Q4_0/Q4_1/Q2_K/
Q3_K_M/Q5_K_M/Q6_K/IQ4_NL/IQ4_XS 和 F32 设备路径属于未运行项，不应从本表推导
为已通过。

### 官方风格浏览器任务

固定 `browser.png`（1280×736，920 视觉 token）与提示：

```text
Find the vegetarian lasagna recipe with at least 4.8 stars.
```

system 使用 `molmoweb`，thinking=false，greedy，64 token：

- BF16 CPU 选择 “Vegetarian Lasagna / 4.8 stars / View recipe”，输出
  `computer_use` `left_click`，记录坐标 `[253.9, 869.4]`。
- Q8_0 CPU 选择同一卡片和 `left_click`，输出中的说明文字与 BF16 略有不同。
- Q4_K_M CPU 选择同一卡片和 `left_click`，输出说明文字与 Q8_0 略有不同。
- 固定 llama.cpp `b96806d` 的 Q8_0 CPU 对同一图片、同一 prompt、system 和
  `enable_thinking=false` 也选择同一卡片并给出 `left_click`。
- HTTP 侧用 Q4_K_M CPU 同一浏览器图复跑 64 token，响应 `content` 中保留了
  `<tool_call>` 开头（64-token 上限截断在闭合标签前）；完整成对标签的解析由
  Rust 单元测试覆盖，未把模型动作转换成结构化 tool call。

这里比较的是任务动作与目标卡片，不比较有损算术下的自然语言逐 token 或逐位
logits。红图上的 `Describe the image.` 是非官方任务提示：BF16/Q8_0 会输出
`computer_use` 前缀，Q4_K_M 输出描述性文本；这属于量化质量差异，不能据此声称
官方动作路径失败，也不能把 Q4_K_M 写成与 BF16 逐 token 相同。

### 错误路径

以下均在模型加载前或请求解析阶段失败，并返回明确信息：

- CLI `--kv-cache f16` → `MolmoWeb2 supports only --kv-cache f32`；
- CLI `--video` → `text and a single image; video is not supported`；
- CLI 无 `--mmproj` 的 `--image` → `image input requires a matching --mmproj`；
- CLI 两个 `--image` → `at most one screenshot`；
- CLI `--mtp-draft` → `checkpoints do not carry an MTP draft head`；
- CLI `--bench` / `--profile` / `--dump-logits` / `--chat-template` 均明确拒绝；
- HTTP `enable_thinking=true`、tool definitions、结构化 `tool_calls` / `tool`、
  两个截图、非最新 user turn 的截图、custom system、developer prompt 均返回 400；
- 无 mmproj 的 HTTP 图像请求返回 400；`/v1/video/chat` 未注册（404）。

## 性能与量化观察

同机、同图、同 greedy 参数的计时（毫秒；视觉编码单列，prompt/decode 为
`[pipeline-timing]`）：

| 格式 | 后端 | 红图 vision | prompt | decode | 生成 token |
|---|---|---:|---:|---:|---:|
| BF16 | CPU | 2391 | 16297 | 3337 | 16 |
| BF16 | Auto/Vulkan | 1280/1288 | 4944/4949 | 820/819 | 8 |
| F16 | CPU | 1396 | 2277 | 360 | 8 |
| F16 | Auto/Vulkan | 1401/1327 | 5504/5592 | 897/685 | 8 |
| Q8_0 | CPU | 2185 | 2312 | 479 | 16 |
| Q8_0 | Auto/Vulkan | 8817/8704 | 1915/1811 | 778/778 | 16 |
| Q4_K_M | CPU | 1285 | 1089 | 313 | 16 |
| Q4_K_M | Auto/Vulkan | 1281/1281 | 14641/14520 | 2029/2034 | 16 |
| F32 | CPU | 2576 | 7301 | 1724 | 8 |

Q4_K_M 的块量化投影在 Vulkan 上明显慢于 CPU；Q8_0 的 Vulkan prompt 略快于 CPU，
但单 token decode 更慢，且本机 Q8 mmproj 的视觉编码走设备 attention 后反而比
CPU 慢。Q4_K_M 使用 BF16 mmproj，视觉编码留在 CPU，红图约 1.28 秒。

浏览器大图（920 视觉 token）下，Q8_0 CPU 的 vision 为 49.75 秒，语言塔
prefill/decode 为 8.62/2.25 秒；Q4_K_M CPU 的 vision 为 65.59 秒，语言塔为
11.88/1.50 秒。llama.cpp Q8_0 CPU 同图同 prompt 报告约 92.7 prompt token/s、
39.8 generation token/s，CLI 墙钟约 13.9 秒（含启动与图像处理），说明当前 Rust
视觉编码是主要差距，而不是语言塔内核。完整原始值见
[`performance.json`](performance.json)。

## 转换产物与复现

2B final 产物（源文件、mmproj 与 GGUF 的 SHA-256）：

| 产物 | bytes | SHA-256 |
|---|---:|---|
| `MolmoWeb2-2B-BF16.gguf` | 3775710464 | `63d1ef18761e45d142d5c5a11596001de4fdcfc77989ff20a324432bf34cb6fe` |
| `mmproj-MolmoWeb2-2B-BF16.gguf` | 671373664 | `47a6d07aac3b37173242c95be89d8f31570a7e7c25a2ba4899f0902d7eac36ef` |
| `MolmoWeb2-2B-F16.gguf` | 3775710464 | `9c44487414427408421b35d52af81117479a47c3c35edb70f696904eb17d0286` |
| `mmproj-MolmoWeb2-2B-F16.gguf` | 668227936 | `f9e1cfa49f006bbb69d294f841bc44b786c13f85742f7166168649876fd33580` |
| `MolmoWeb2-2B-F32.gguf` | 7538263296 | `cc69186bc04aaf4144ec7ecc1f550d69b84cd26d84c2254b02eb1064ccad1080` |
| `mmproj-MolmoWeb2-2B-F32.gguf` | 1325685088 | `c2a94ad8db6cf475328bdffa0c31d55ec40a4dc4a516c4ed0c899ddb992d1625` |
| `MolmoWeb2-2B-Q8_0.gguf` | 2012013824 | `92b6db3042c883177d13dc0f57b5b55a56ac1800c0c723185092fed1c0be6e55` |
| `mmproj-MolmoWeb2-2B-Q8_0.gguf` | 364665184 | `f6a57262fdead099e94c1b6575afbe128bba7743736f3e85f32e25b52b10ae41` |
| `MolmoWeb2-2B-Q4_K_M.gguf` | 1274397952 | `20c8cc5851afc6d209e50b8300e8149906da19ed2170d91d7d61073360d58efa` |
| `mmproj-MolmoWeb2-2B-BF16.gguf`（Q4_K_M 配套） | 671373664 | `47a6d07aac3b37173242c95be89d8f31570a7e7c25a2ba4899f0902d7eac36ef` |

复现命令：

```sh
.venv/bin/python -m tools.converter.molmoweb2.convert \
  /path/to/molmoweb2_2B --llama-cpp /path/to/llama-b96806d \
  --format q8_0 --out-dir /path/to/q8_0

target/release-fast/rust-model-inference \
  --model /path/to/MolmoWeb2-2B-Q8_0.gguf \
  --mmproj /path/to/mmproj-MolmoWeb2-2B-Q8_0.gguf \
  --image /path/to/red.png --prompt 'Describe the image.' \
  --temp 0 --max-tokens 16 --threads 8 --compute cpu
```

转换器单元测试覆盖 12 个仓库 revision、四种尺寸的配置/期望张量清单、tied
head 字节、NFC 元数据、mmproj 像素预算、`--no-nextn` 和模板 thinking 分支。
Rust 定向测试覆盖模型身份、固定 system prompt、单截图/最新 user turn、
thinking=false、raw `<tool_call>` 和额外输入拒绝。
