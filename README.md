# STEPQuant for vLLM-Ascend (`stepQuant-vllm-ascend`)

基于 **Ascend C** 与 **CANN 9.1.0** 实现的 **STEPQuant**（*STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization*, arXiv:2609.38169v1）插件，面向 **vLLM-Ascend 0.23.0** 与 **Qwen3.8-27B**（Gated DeltaNet 混合架构）。

---

## 核心架构与性能设计

### 1. 昇腾 NPU 单通融合 Ascend C 算子（零中间 HBM 读写）
在 NVIDIA GPU 上，原论文的 Triton 实现由于 SM SRAM/寄存器容量受限，需要将 decode 拆分为 `readout` + `prepare_rows` + `fit` 三个 kernel，并在第二条 CUDA Stream 上二次读取旧状态与写入多层 HBM scratch。

在 **昇腾 Atlas A2 / A3 (`dav_c220`, 184 KiB 可用 UB) 与 Atlas A5 (`dav_3510`, 248 KiB UB)** 上，Qwen3.8-27B 单个 GDN head 的完整 FP32 状态矩阵（`128 × 128 × 4 B = 64 KiB`）可以**完整常驻单核片上 UB**：

| UB 缓冲区 | 大小 | 复用阶段 |
|---|---:|---|
| `xBuf` (`float[128, 128]`) | 64 KiB | 反量化状态 $S \to$ 更新后 $X \to X_{\text{scaled}} \to$ 打包输出字节流 |
| `workBuf` (`float[128, 128]`) | 64 KiB | 压缩码读入 / `|X|` 行均值归约 / `amax` 列树归约 / 量化码 $z^{(0)}, z^{(1)}$ |
| `auxBuf` (1D 向量与归约缓冲) | 24 KiB | `q, k, v, w, w^2, r, c, delta, out, 4-way Axpy 累加器` |
| **总计** | **152 KiB** | **< 184 KiB（A2/A3 留有 32 KiB 安全裕量）** |

因此 `stepquant_recurrent_gdn` 在单个 `KERNEL_TYPE_AIV_ONLY` 算子内一次性完成：
1. **单次 HBM 读取**：按 256B 对齐加载压缩页（INT2/4/6/8 + FP16 scales 或 FP16 pivot，平均 ~12.8 KiB/head，相比 FP32 64 KiB **带宽降低 ~5×**）。
2. **Flat-Quarter 2 次幂无分支向量解包**：利用精确 2 次幂乘除与 `CAST_FLOOR` 实现全向量解包（零 `dav_c220` `uint8`/`uint32` 位运算与 `int16->uint8` 空实现陷阱）。
3. **FP32 精确 Gated Delta-Rule 与 Readout**：将 $\exp(g)$ 融进列缩放，4 路展开 `Axpy` 计算 $k^\top S_{\text{ret}}$、$\delta$、rank-1 更新与 $y = X^\top (s \cdot q)$（量化前输出，严格对齐论文 Eq. 1/4）。
4. **Key-Row-Aware Dual-Axis Fitting**：完整在片上 UB 内执行行缩放 $r_i$（支持 Qwen INT2 `G=32` 分组行缩放）、初始列缩放 $c^{(0)}$、加权最小二乘列更新 $c^{(1)}$（Eq. 11–14, App. C.1/C.3）与最终编码。
5. **单次 HBM 原地写回**：单流执行、零额外 ACL Stream/Event、零 CPU-NPU 同步，完美兼容全部 35 个 `FULL_DECODE_ONLY` ACLGraph 捕获 batch size（避免 CANN `207008` 流资源耗尽）。

### 2. 无缝兼容 `vllm-ascend-0.23.0` 全特性
通过 `pyproject.toml` 注册 `vllm.general_plugins` 入口，**无需修改 `vllm serve` 启动参数**：
- **Prefix Caching (`--enable-prefix-caching`)**：压缩页以 `uint8[num_blocks, max_ssm_page_bytes]` 直接注册进 `MambaSpec` 与 `self.kv_cache[1]`，vllm-ascend 原生的 `batch_memcpy_kernel` 和 `postprocess_mamba_fused_kernel` 自动按字节复制前缀缓存块，零精度/状态破坏。
- **混合 KV 块紧致对齐**：自动替换 `HybridAttentionMambaModelConfig.verify_and_update_config`，消除 FP32 严格整除断言，将 Qwen3.8-27B TP=4 的统一混合块大小从 **1536 tokens (~1.59 MiB/layer)** 压缩至 **256–384 tokens (~0.28–0.41 MiB/layer)**，兼得显存压缩与更细粒度的前缀缓存命中率。
- **Prefill 边界零转置编解码**：`stepquant_decode_state` 直接输出 `[N, H_v, K, V]` FP32 并融合 `has_initial_state` 置零，`chunk_gated_delta_rule` 全程保持高精度计算，边界状态由 `stepquant_encode_state` 原地压缩写回。
- **ACLGraph (`FULL_DECODE_ONLY`) + `--async-scheduling` + TP=4**：静态设备元数据在 V1 profile 阶段预分配于图外，支持图 padding（`seqLen == 0` / `slot == -1` 安全跳过）与 MTP 多 token 投机解码。

---

## 目录结构

```text
stepQuant-vllm-ascend/
├── CMakeLists.txt / setup.py / pyproject.toml
├── csrc/
│   ├── stepquant_ops.h
│   ├── torch_binding.cpp                  # OpCommand + TORCH_LIBRARY(_stepquant_ascend)
│   ├── torch_binding_meta.cpp             # Meta/FakeTensor 注册 (torch.compile / ACLGraph)
│   └── kernels/
│       ├── stepquant_common.h             # 片上 UB 扁平四分位编解码 + 双轴拟合核心库
│       ├── stepquant_recurrent_gdn_kernel.cpp  # Decode 单通融合 AIV 算子
│       ├── stepquant_encode_state_kernel.cpp   # Prefill 边界压缩编码算子
│       └── stepquant_decode_state_kernel.cpp   # Prefill 边界解压缩算子（融合置零）
├── stepquant_ascend/
│   ├── core.py / allocation.py / calibration.py  # 精确算法、DP 比特分配、WikiText-2 离线校准
│   ├── layout.py / ops.py / config.py            # 256B 对齐页布局、TP 切分、算子分发
│   ├── mamba_config_patch.py / gdn_patch.py / plugin.py  # vllm-ascend 0.23.0 插件与补丁
│   └── cli.py
├── scripts/
│   ├── build.sh                           # CANN 9.1.0 + Ascend C 一键编译安装
│   ├── calibrate_qwen38.sh                # Qwen3.8-27B 离线校准脚本
│   └── serve_qwen38.sh                    # 目标 vllm serve 拉起脚本
└── tests/
    ├── test_codec_accuracy.py
    ├── test_ascend_kernels_npu.py
    └── test_vllm_integration.py
```

---

## 快速上手（昇腾 Linux 环境，CANN 9.1.0 + vllm-ascend 0.23.0）

### 第一步：编译并安装 Ascend C 扩展与插件
```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd stepQuant-vllm-ascend
bash scripts/build.sh
```
> 若处于离线环境或需要指定芯片版本，可设置 `export SOC_VERSION=ascend910b1`（或 `ascend910_9392`）。

### 第二步：验证 Ascend C 算子精度与 ACLGraph
```bash
stepquant-ascend verify-npu --device npu:0 --batch-size 128
pytest -v tests/
```

### 第三步：离线校准 Qwen3.8-27B（推荐 6-bit，近乎无损）
校准内置 **NPU 原生 Chunkwise WY（`chunk_size=64`）向量化前向与统计引擎**，无需安装 `flash-linear-attention`，单段 2048 tokens 仅需数秒即可完成；也可直接复用原论文 `STEPQuant` 仓库生成的 `format_version=2` `.pt` 计划文件：
```bash
# 在线下载 WikiText-2：
bash scripts/calibrate_qwen38.sh /softwarePlatform/models_directory/Qwen3.8-27B 6

# 若处于离线或代理 MITM 环境，传入本地 WikiText-2 文本即可：
bash scripts/calibrate_qwen38.sh \
  /softwarePlatform/models_directory/Qwen3.8-27B \
  6 \
  /softwarePlatform/models_directory/Qwen3.8-27B/stepquant_plan.pt \
  --calibration-file /tmp/opencode/wikitext2-train.txt
```
生成的 `/softwarePlatform/models_directory/Qwen3.8-27B/stepquant_plan.pt` 会被插件**自动发现**（也可通过 `export STEPQUANT_PLAN=/path/to/qwen-stepquant6.pt` 显式指定）。

### 第四步：使用目标命令直接拉起 vLLM 服务
无需增加任何额外 CLI 参数，直接执行：
```bash
vllm serve "/softwarePlatform/models_directory/Qwen3.8-27B/" \
  --served-model-name qwen3.8 \
  --host 0.0.0.0 \
  --port 2411 \
  --data-parallel-size 1 \
  --tensor-parallel-size 4 \
  --device-ids 0,1,2,3,4,5,6,7 \
  --max-model-len 262144 \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 128 \
  --gpu-memory-utilization 0.9 \
  --enable-prefix-caching \
  --compilation-config '{"cudagraph_capture_sizes":[1,4,8,12,16,24,32,48,56,64,72,84,96,108,112,128,160,172,196,200,212,232,272,288,312,328,344,360,384,400,416,432,448,480,512],"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --generation-config vllm \
  --trust-remote-code \
  --async-scheduling
```
或直接运行 `bash scripts/serve_qwen38.sh`。

---

## 环境变量开关

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `STEPQUANT_ASCEND_ENABLE` | `1` | 设为 `0` 可一键关闭插件回退原生 FP32 |
| `STEPQUANT_PLAN` | 自动发现 | 指定校准 `.pt` 文件路径（默认自动扫描模型目录下的 `stepquant_plan.pt` / `qwen-stepquant6.pt` 等） |
| `STEPQUANT_BITS` | `6` | 无校准文件时的回退名义位宽（`6` 或 `4`） |
| `STEPQUANT_USE_ASCENDC` | `1` | 设为 `0` 切换至 PyTorch 参考实现做精度对照 |
| `STEPQUANT_STRICT_PLAN` | `0` | 设为 `1` 时若未找到校准 `.pt` 文件则拒绝启动 |
| `STEPQUANT_TIGHT_HYBRID_ALIGN` | `1` | 启用紧致混合块对齐（按 `K+V` 整块对齐，压缩率更高） |
