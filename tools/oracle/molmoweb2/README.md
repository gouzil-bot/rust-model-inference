# MolmoWeb2 Oracle

MolmoWeb2 的官方行为参考固定为：

- `allenai/molmoweb`：`511cd60c89ca2c89fc577e5080c23a312ba8a9a0`
- llama.cpp 转换/运行参考：`b96806d96061049a5b574269b049bf6241d63d46`
- ModelScope 组织：[allenai](https://www.modelscope.cn/organization/allenai?tab=model)

12 个发布仓库和其文件内容哈希固定在
[`sources.json`](../../../converter/molmoweb2/sources.json)。各仓库的
ModelScope `master` 分支 revision 如下：

| 变体 | 仓库 | revision |
|---|---|---|
| MolmoWeb2-2B | allenai/molmoweb2_2B | `c19d24b076461bddde930554018680377fbc9284` |
| MolmoWeb2-2B-stage1 | allenai/molmoweb2_2B_stage1 | `fcda0b9d61152d14356a4cb43184dedc2ffd1b20` |
| MolmoWeb2-2B-stage2 | allenai/molmoweb2_2B_stage2 | `1f244a480a8a7e603b262467d7e39ea88889b1ac` |
| MolmoWeb2-4B | allenai/molmoweb2_4B | `c0df340798a3ba62a2b4495c6d04d93993d12578` |
| MolmoWeb2-4B-stage1 | allenai/molmoweb2_4B_stage1 | `170bb7a891771d21bad0ddc1ed6d0f911a3c0526` |
| MolmoWeb2-4B-stage2 | allenai/molmoweb2_4B_stage2 | `006232be12606850d2441b35d3fc822fd87ee154` |
| MolmoWeb2-9B | allenai/molmoweb2_9B | `b42f4b0a5392f3ed0c1fd295097fde1c712a905e` |
| MolmoWeb2-9B-stage1 | allenai/molmoweb2_9B_stage1 | `2a4bea28a3734dde01c66abd674de21c88bc58c1` |
| MolmoWeb2-9B-stage2 | allenai/molmoweb2_9B_stage2 | `b6c82ada80da04232fcdbb3bbca0e63ab2c3c468` |
| MolmoWeb2-27B | allenai/molmoweb2_27B | `e45515c300aecb7d70e73f93ab838215f18b6e5c` |
| MolmoWeb2-27B-stage1 | allenai/molmoweb2_27B_stage1 | `3549416192686556e6a02808c25ce13096b86f48` |
| MolmoWeb2-27B-stage2 | allenai/molmoweb2_27B_stage2 | `223fbdfb1297f064e7f5d0d26f5b54d3b93c01b1` |

ModelScope API 的 `master` revision 会移动，因此转换器实际以
`sources.json` 的**文件大小 + SHA-256** 识别版本，读取权重后还会核对张量
清单，不依赖当前分支名。转换前还必须保留发布目录里的 `README.md`，它承载
模型卡和许可证信息。

## 2B final 源文件

`model.safetensors` 为 4,426,558,832 bytes，SHA-256：

```text
f100dc14dcebb90d9a6745df1aae19fa4f9c0dc41b4d4dbb47dc77b7c9c9cb3f
```

## 验证夹具

两张固定图片位于验证机临时目录，不在仓库中提交：

| 文件 | bytes | SHA-256 | 用途 |
|---|---:|---|---|
| `browser.png` | 37,477 | `1e2e9b7be436cce388fb058fb1a19501aff8a5a3aa8df26794e18ef1757cfb74` | 1280×736 浏览器截图，920 个视觉 token，动作选择 |
| `red.png` | 184 | `c0fea7b3397b2dced72a548ca833b4e3a68cb62ca5de94ac1da1d55304d3e73e` | 64×64 纯红图，64 个视觉 token，快速入口/设备检查 |

## 转换与运行

```sh
.venv/bin/python -m tools.converter.molmoweb2.convert \
  /path/to/molmoweb2_2B \
  --llama-cpp /path/to/llama-b96806d \
  --format q8_0 \
  --out-dir /path/to/molmoweb2_2B/gguf/q8_0

target/release-fast/rust-model-inference \
  --model /path/to/MolmoWeb2-2B-Q8_0.gguf \
  --mmproj /path/to/mmproj-MolmoWeb2-2B-Q8_0.gguf \
  --image /path/to/red.png \
  --prompt 'Describe the image.' \
  --temp 0 --max-tokens 16 --threads 8 --compute cpu
```

严格 Vulkan 的设备工作用 `RMI_COMPUTE_TRACE=1` 验证；仅看到
`backend=partial mode=mmproj` 的启动提示不足以证明解码器执行了设备工作。
提示词预处理本身是一个不执行 forward 的 CPU task，严格模式会在这个 task
结束时打印一次 `device submissions = 0`；随后 `generate` task 应打印
`scope=resident_hybrid_decoder backend=Vulkan rows=...`。这是区分“提示词
预处理无设备工作”和“模型解码没有设备工作”的关键日志。

## 复现结果

实际数字、命令和未验证项见 [`validation.md`](validation.md)，计时原始数据见
[`performance.json`](performance.json)。仓库不提交权重、mmproj 或测试图片。
