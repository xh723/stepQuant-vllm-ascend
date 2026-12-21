# STEPQuant for vLLM-Ascend (`stepQuant-vllm-ascend`)

基于 **Ascend C** 与 **CANN 9.1.0** 实现的 **STEPQuant**（*STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization*, arXiv:2609.38169v1）插件，面向 **vLLM-Ascend 0.23.0** 与 **Qwen3.8-27B**（Gated DeltaNet 混合架构）。

---

## 核心架构与性能设计

### 1. 昇腾 NPU 单通融合 Ascend C 算子（P1.5 `[V, K]` 连续单头布局 + UB 全量元数据缓存 + `int16_t` 宽向量编解码）
在 NVIDIA GPU 上，原论文的 Triton 实现受限于 SM SRAM/寄存器容量，需要将 decode 拆分为 `readout` + `prepare_rows` + `fit` 三个 kernel，并依赖第二条 CUDA Stream 重复读取旧状态与写入多层 HBM scratch。

在 **昇腾 Atlas A2 / A3 (`dav_c220`, 184 KiB 可用 UB) 与 Atlas A5 (`dav_3510`, 248 KiB UB)** 上，Qwen3.8-27B 单个 GDN head 的完整 FP32 状态矩阵（`128 × 128 × 4 B = 64 KiB`）可以**完整常驻单核片上 UB**：

| UB 缓冲区 | 大小 | 复用阶段 |
|---|---:|---|
| `xBuf` (`float[128, 128]`) | 64.00 KiB | `[V, K]` 反量化状态 $T \to$ 更新后 $T \to T_{\text{scaled}} \to$ 连续 `[code \| r \| c]` 单突发 MTE3 输出 |
| `workBuf` (`float[128, 128]`) | 64.00 KiB | 压缩头载入 / `int16_t` 解包 / 归约缓冲 / 量化码 $z^{(0)}, z^{(1)}$ |
| `stripeBuf` (17 KiB) | 17.00 KiB | 32 行 WLS 分子分片缓冲；Pass A 结束后复用为**下一整数 head 完整 `[code \| r \| c]`（≤16,896 B）跨 batch MTE2 预取缓冲** |
| `auxBuf` (紧凑别名 1D 向量与 DMA 槽) | 16.50 KiB | `r, c, mWeight/v/delta/out, num/w2/c, Brcb, int16 掩码, 独立 async outIoStaging` |
| `cacheBuf` (片上全量常量/批缓存) | 16.03 KiB | `headBits/Offsets`、`seqLen(≤519)`、`stateSlot(≤512)`、`impact[12,128]`、整 token `Q/K/V` 批缓存 |
| **总计** | **177.53 KiB** | **< 184 KiB（A2/A3 保留安全裕量；A5 保留 70+ KiB）** |

因此 `stepquant_recurrent_gdn` 在单个 `KERNEL_TYPE_AIV_ONLY` 算子内一次性完成：
1. **`[V, K]`（K 轴内联连续）状态页 + 连续单头 `[code_h | r_h | c_h]` 布局**：
   - 全部 5 次高频 K 轴归约位于连续内轴；`kv_mem`/`readout`/`amax` 采用 2 指令折叠归约，WLS `num`/`den` 采用 4 阶精确 IEEE `vadd` 成对折叠（`128→64→32→16→8`）+ `WholeReduceSum(8)` 与精确 `Div(amax, qmax)`，彻底消除 100× 离群值下的 FP16 scale 漂移；
   - 每个 head 的 `[code|r|c]` 天然为 256B 整数倍（`5376/8704/12800/16896/32768 B`，零页大小开销），实现**单突发 MTE2 整头跨 batch 预取**与**单突发 MTE3 整头写回**。
2. **全量 UB 元数据/权重/Token QKV 批缓存**：`Init()` 一次性 DMA 缓存 `headBits/Offsets`、`actual_seq_lengths`、`ssm_state_indices` 与 `impact[12,128]`，彻底消除循环内 ~490 次非缓存标量 HBM `GetValue()` 停顿与 39× `impact` 重复读取；每个 token 单突发加载整批 `g/beta/Q/K/V`（单核同步 MTE2 往返从 ~56 次降至 ~4 次）。
3. **128 宽 `int16_t` 扁平四分位位运算编解码 + 无分支 INT2 量化**：利用 `dav_c220` 原生 `ShiftRight`/`ShiftLeft`/`And`/`Or`/`Adds` 与融合舍入指令 `Cast<int16_t, float>(CAST_RINT)`（以及全芯片兼容的 `CAST_RINT` `s16→f16`）以 **2× 向量宽度**完成编解码；INT2 采用无分支 16K `CAST_FLOOR` 量化。
4. **严格事件隔离与单流 ACLGraph 原生兼容**：使用 `TPipe::AllocEventID`/`ReleaseEventID` 为跨 head 异步 MTE3 写回与 MTE2 预取分配独占事件 ID（与 `SyncMTE2ToV`/`SyncMTE3ToV` 完全零冲突）；零额外 ACL Stream/Event，完美支持全部 35 档 `FULL_DECODE_ONLY` ACLGraph 捕获与 padding 槽位主动清零。

### 2. 无缝兼容 `vllm-ascend-0.23.0` 全特性
通过 `pyproject.toml` 注册 `vllm.general_plugins` 入口，**无需修改 `vllm serve` 启动参数**：
- **Prefix Caching (`--enable-prefix-caching`)**：压缩页以 `uint8[num_blocks, max_ssm_page_bytes]` 直接注册进 `MambaSpec` 与 `self.kv_cache[1]`，vllm-ascend 原生的 `batch_memcpy_kernel` 和 `postprocess_mamba_fused_kernel` 自动按字节复制前缀缓存块，零精度/状态破坏。
- **混合 KV 块紧致对齐（严格无内存冲突）**：自动挂载于 `vllm_ascend.utils.adapt_patch` 与 `NPUPlatform` 生命周期之后，替换 `HybridAttentionMambaModelConfig.verify_and_update_config`，在严格满足 vllm-ascend 共享混合 KV 缓冲区不变量（`ssm_block_page_size == attn_single_token_k_page_size * block_size`）的前提下，将 Qwen3.8-27B TP=4 的统一混合块大小从 **1536 tokens (~1.59 MiB/layer)** 压缩至 **384 tokens（6-bit，4.05× padded 压缩）** 或 **256–384 tokens（4-bit）**，大幅提升并发 GDN 物理块槽位与前缀缓存命中粒度。
- **TP-Shard 失真感知预算约束**：`calibrate` 与 `scripts/calibrate_qwen38.sh` 默认支持 `--target-block-size 384`（按真实失真代价矩阵直接约束 Layer 0 pivot 聚集）并保存 `.stats.pt`，同时提供秒级 CPU `rebalance-plan` 工具。
- **Prefill 边界自动编解码**：`stepquant_decode_state` / `stepquant_encode_state` 外部保持 `[N, H_v, K, V]` 接口（与 `chunk_gated_delta_rule` 零改动对接），内部自动转换 `[V, K]` 压缩页并融合 `has_initial_state` 置零。
- **ACLGraph (`FULL_DECODE_ONLY`) + `--async-scheduling` + TP=4**：静态设备元数据在 V1 profile 阶段预分配于图外，支持图 padding（`seqLen == 0` / `slot == -1` 安全清零）与 MTP 多 token 投机解码。

> **上游限制说明**：vLLM 0.23.0 的 `unify_hybrid_kv_cache_specs` 仅支持 Attention 家族规约、不支持 `MambaSpec`，因此 Qwen3.8 等混合架构模型无论是否启用 STEPQuant 均**不能**传入 `--disable-hybrid-kv-cache-manager`（请保持默认的混合 KV 管理器开启）。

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
│       ├── stepquant_common.h             # [V, K] 片上 UB + int16 位编解码 + 双轴拟合 + MTE2 预取
│       ├── stepquant_recurrent_gdn_kernel.cpp  # Decode 单通融合 AIV 算子（含融合 L2 norm）
│       ├── stepquant_encode_state_kernel.cpp   # Prefill 边界压缩编码算子
│       └── stepquant_decode_state_kernel.cpp   # Prefill 边界解压缩算子（融合置零）
├── stepquant_ascend/
│   ├── core.py / allocation.py / calibration.py  # 精确算法、TP-shard 约束 DP、WikiText-2 离线校准
│   ├── layout.py / ops.py / config.py            # 256B 对齐页布局、TP 切分、算子分发
│   ├── mamba_config_patch.py / gdn_patch.py / plugin.py  # vllm-ascend 0.23.0 插件与补丁
│   └── cli.py
├── scripts/
│   ├── build.sh                           # CANN 9.1.0 + Ascend C 一键编译安装
│   ├── calibrate_qwen38.sh                # Qwen3.8-27B 离线校准脚本（默认 target-block-size=384）
│   └── serve_qwen38.sh                    # 目标 vllm serve 拉起脚本
└── tests/
    ├── test_codec_accuracy.py
    ├── test_ascend_kernels_npu.py
    └── test_vllm_integration.py
```

---

## 最终验收步骤（昇腾 Linux 环境，CANN 9.1.0 + vllm-ascend 0.23.0）

### 第一步：编译并安装 Ascend C 扩展与插件
```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export SOC_VERSION=ascend910b4   # Atlas A3 (910C) 使用 ascend910_9392
cd stepQuant-vllm-ascend
bash scripts/build.sh
```

### 第二步：验证 P1 Ascend C 算子精度、融合 L2 Norm、带宽与 ACLGraph
```bash
# 同时验收全 5 位宽精度（含融合 L2 norm）与 mixed / qwen6 真实 6-bit 延迟及有效 HBM 带宽
stepquant-ascend verify-npu --device npu:0 --batch-size 128 --iters 50
pytest -v tests/
```

### 第三步：离线校准 Qwen3.8-27B（默认按真实 DP 失真约束至 `block_size=384`）
校准内置 **NPU 原生 Chunkwise WY（`chunk_size=64`）向量化引擎**，无需安装 `flash-linear-attention`，同时会保留 `.stats.pt` 原始统计文件以便后续零耗时重算 `384`/`512` 方案：
```bash
# 在线下载 WikiText-2（默认 TARGET_BLOCK_SIZE=384）：
bash scripts/calibrate_qwen38.sh /softwarePlatform/models_directory/Qwen3.8-27B 6

# 若处于离线或代理 MITM 环境，传入本地 WikiText-2 文本即可：
bash scripts/calibrate_qwen38.sh \
  /softwarePlatform/models_directory/Qwen3.8-27B \
  6 \
  ./stepquant_plan_bs384.pt \
  --calibration-file /tmp/opencode/wikitext2-train.txt
```
> 若已有旧版未约束 `.pt`（如 `block_size=768`），可秒级均衡或基于 `.stats.pt` 做精确 DP 重分配：
> ```bash
> stepquant-ascend inspect-plan --plan ./stepquant_plan.pt --tp-size 4
> stepquant-ascend rebalance-plan --plan ./stepquant_plan.pt --output ./stepquant_plan_bs384.pt --tp-size 4 --target-block-size 384
> # 若保留了 .stats.pt，推荐基于真实失真矩阵重算（更佳长链推理精度）：
> stepquant-ascend rebalance-plan --plan ./stepquant_plan.pt --statistics ./stepquant_plan.stats.pt --output ./stepquant_plan_dp384.pt --tp-size 4 --target-block-size 384
> ```

生成的 `.pt` 计划文件支持以下 **4 种加载方式**（按优先级从高到低，**全部兼容 vLLM EngineCore / Worker 子进程白名单，零 `Unknown vLLM environment variable` 告警**）：
1. **CLI `--additional-config`（通过 vLLM IPC 透传所有进程）**：`--additional-config '{"stepquant_plan": "/custom/path/stepquant_plan_bs384.pt"}'`
2. **白名单环境变量（推荐）**：`export ASCEND_STEPQUANT_PLAN="/custom/path/stepquant_plan_bs384.pt"`
3. **兼容环境变量（插件自动镜像至 `ASCEND_STEPQUANT_PLAN`）**：`export STEPQUANT_PLAN="/custom/path/stepquant_plan_bs384.pt"`
4. **模型目录自动发现**：放入模型目录并命名为 `stepquant_plan.pt`（或 `qwen-stepquant6.pt` / `qwen-stepquant4.pt`）。

### 第四步：拉起 vLLM 服务
> 注意：vLLM 0.23.0 CLI 不识别 `--device-ids`，请改用 `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3` 绑定 NPU 卡。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export ASCEND_STEPQUANT_PLAN="/custom/path/stepquant_plan_bs384.pt"

vllm serve "/softwarePlatform/models_directory/Qwen3.8-27B/" \
  --served-model-name qwen3.8 \
  --host 0.0.0.0 \
  --port 2411 \
  --data-parallel-size 1 \
  --tensor-parallel-size 4 \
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
或直接运行 `bash scripts/serve_qwen38.sh`（支持透传额外参数）。

成功启用时，vLLM 启动日志会输出：
- `Plugin registered (... adapt_patch_hook=True, customop_hook=True ...)`
- `Loaded calibrated STEPQuant plan from ...`
- `Hybrid block config: block_size=384 tokens (vs FP32 1536), ...`
- `STEPQuant GDN active on worker (layer=..., ssm_state=torch.uint8 (...), ascendc=True, ...)`

---

## 环境变量与配置开关

vLLM 子进程启动器会保留 `ASCEND_*` 前缀且不触发 `vllm.envs` 未知变量告警。插件原生使用 `ASCEND_STEPQUANT_*`，并自动将旧版 `STEPQUANT_*` 镜像过来：

| 白名单环境变量（推荐，零告警） | 兼容别名 | `--additional-config` 键 | 默认值 | 说明 |
|---|---|---|---|---|
| `ASCEND_STEPQUANT_ENABLE` | `STEPQUANT_ASCEND_ENABLE` | `stepquant_enable` | `1` | 设为 `0` / `false` 一键关闭插件回退原生 FP32 |
| `ASCEND_STEPQUANT_PLAN` | `STEPQUANT_PLAN` | `stepquant_plan` | 自动发现 | 自定义校准 `.pt` 文件路径或所在目录（跨子进程生效） |
| `ASCEND_STEPQUANT_BITS` | `STEPQUANT_BITS` | `stepquant_bits` | `6` | 无校准文件时的回退名义位宽（`6` 或 `4`） |
| `ASCEND_STEPQUANT_USE_ASCENDC` | `STEPQUANT_USE_ASCENDC` | `stepquant_use_ascendc` | `1` | 设为 `0` 切换至 PyTorch 参考实现做精度对照 |
| `ASCEND_STEPQUANT_STRICT_PLAN` | `STEPQUANT_STRICT_PLAN` | `stepquant_strict_plan` | `0` | 设为 `1` 时若未找到校准 `.pt` 文件则拒绝启动 |
