# STEPQuant for vLLM-Ascend (`stepQuant-vllm-ascend`)

基于 **Ascend C** 与 **CANN** 实现的 **STEPQuant**（*STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization*, arXiv:2609.38169v1）无损压缩与加速插件，面向 **vLLM-Ascend（0.23.0 至 0.30.0+ 版本无关适配）** 与 **Qwen3.8-27B**（Gated DeltaNet 混合架构）。

---

## 核心架构与收敛默认配置

### 1. 昇腾 NPU 单通融合 Ascend C 算子（默认生产路径：单流融合 + 融合 Gating + 融合 L2 Norm）
在 **昇腾 Atlas A2 / A3 (`dav_c220`, 184 KiB 可用 UB) 与 Atlas A5 (`dav_3510`, 248 KiB UB)** 上，Qwen3.8-27B 单个 GDN head 的完整 FP32 状态矩阵（`128 × 128 × 4 B = 64 KiB`）可完整常驻片上 UB：
1. **单流全融合 Decode 核函数 `stepquant_recurrent_gdn`（默认）**：
   - 在单次 `KERNEL_TYPE_AIV_ONLY` 调用内完成 **融合 FP32 GDN Gating（`A_log/a/b/dt_bias`，每步省去 48 次外部 gating 启动与 GM 往返）+ 融合 Q/K L2 Norm + 零 RW/RR Bank 冲突 `int16_t` 解包反量化 + Delta 更新 + Readout 输出 + Key-Row-Aware Dual-Axis 3-pass WLS 拟合 + `int16_t` 打包与单突发 MTE3 写回**；
   - 64 KiB `xBuf` + 64.25 KiB 错位 `workBuf` + 17 KiB `stripeBuf`（复用为下一整数 head 跨 batch MTE2 预取缓冲）+ 17.25 KiB `auxBuf` + 11 KiB `cacheBuf`，总 UB `173.50 KiB << 184 KiB`；
   - 全 5 个 Ascend C 核函数经形式化验证（18,750 条轨迹 0 竞争），严格采用独占 `AllocEventID`/`ReleaseEventID` 隔离、零 `MTE3_MTE2` 事件，且 `OpCommand::SetCustomHandler` 严格仅捕获裸 `data_ptr()` 指针与 POD 参数（杜绝 `torch_npu` 异步队列线程 GIL 死锁）。
2. **可选实验特性：双流异步 Readout / Writeback（`ASCEND_STEPQUANT_ASYNC_WRITEBACK=0` 默认关闭）**：
   - 已内置 `stepquant_recurrent_readout` + `stepquant_recurrent_writeback` 双流逐比特等价实现（含 `out_proj` 前置钩子与 `ASCEND_STEPQUANT_WB_CORES` 核数限制）；
   - 在 **910B4 (`dav_c220`) BF16** 实测中，由于 BF16 `MatMul` 运行在 `MIX`（AIC+AIV 耦合）模式且与大带宽 `writeback` 争抢 L2/HBM，单流融合在单层微基准与端到端压测上均显著优于双流，因此**默认关闭双流**（零额外 `NPUStream`、零 4 MiB 静态缓冲、零 `out_proj` hook 开销），保留开关供未来 910C/A5 或 W8A8 纯 `AIC_ONLY` 场景开启验证。

### 2. 全面适配 `vllm-ascend 0.30.0 + CANN 9.2.1`（并向下兼容 `0.23.0 + CANN 9.1.0`）
- **C++ / Ascend C 层零框架依赖 & MRV2 Strided 页池支持**：
  - `_stepquant_ascend_C` 仅链接 `torch`、`torch_npu`、`ascendcl`、`runtime`；`CMakeLists.txt` 优先引入 `${ASCEND_HOME_PATH}/include`（CANN 9.2.1 头文件优先于 `torch_npu` 内置快照）并新增 `cmake/asc/ascendc.cmake` 探测路径；
  - 全部 5 个算子统一使用 `state_pages.stride(0)` 作为物理槽步长，原生支持 `vllm-ascend 0.30.0` MRV2 / 混合 KV 池的非连续 strided `uint8` 视图（`stride(0) >= size(1)`）。
- **Python 能力探测适配层（`stepquant_ascend/compat.py`）**：
  - **`causal_conv1d`**：优先对接 `0.30.0` 原生 `fla_npu.ops.ascendc.{causal_conv1d_fn, causal_conv1d_update}`（复用预打包 `ascend_conv1d_weight`、混合 batch `split_conv` 与 head-first Prefill 输出），无缝向下回退 `0.23.0` `npu_causal_conv1d_custom`；
  - **Prefill 融合路径**：自动对接 `0.30.0` `DeviceOperator.fla_gdn_prefill`（FP32 状态 Ascend C）与 `torch_npu.npu_chunk_gated_delta_rule`（CANN 9.2.1），统一维护 `[N, H_v, K, V]` 状态契约，并在回退 Triton 时自动防护 `AscendGDNHostMetadataBuilder` 空设备张量；
  - **索引与配置解耦**：支持 `0.30.0` 1D/2D `state_indices` 零同步展平、`AscendStoreConnector` KV 传输同步钩子，并在 `0.30.0` 解除强页对齐后自动采用紧致 256B 对齐 `raw_max_ssm_page_bytes`（零多余 padding），在 `0.23.0` 遇强断言时自动回退 K-page 对齐重试。

---

## 目录结构

```text
stepQuant-vllm-ascend/
├── CMakeLists.txt / setup.py / pyproject.toml
├── csrc/
│   ├── stepquant_ops.h
│   ├── torch_binding.cpp                          # 裸指针 OpCommand + TORCH_LIBRARY(_stepquant_ascend)
│   ├── torch_binding_meta.cpp                     # Meta/FakeTensor 注册 (torch.compile / ACLGraph)
│   └── kernels/
│       ├── stepquant_common.h                     # [V, K] 零冲突 UB + 融合 Gating + int16 编解码 + 3-pass WLS
│       ├── stepquant_recurrent_gdn_kernel.cpp     # 默认单流融合 Decode AIV 算子（含融合 Gating & L2 norm）
│       ├── stepquant_recurrent_readout_kernel.cpp # 可选双流 Phase 1（主流 Readout + FP16 pivot）
│       ├── stepquant_recurrent_writeback_kernel.cpp # 可选双流 Phase 2（后台流整数 head 拟合写回）
│       ├── stepquant_encode_state_kernel.cpp      # Prefill 边界压缩编码算子
│       └── stepquant_decode_state_kernel.cpp      # Prefill 边界解压缩算子（融合置零）
├── stepquant_ascend/
│   ├── compat.py                                  # vLLM / vLLM-Ascend 0.23..0.30+ 版本无关适配层
│   ├── core.py / allocation.py / calibration.py   # 精确算法、TP-shard 约束 DP、WikiText-2 离线校准
│   ├── layout.py / ops.py / config.py             # 256B 对齐页布局、TP 切分、算子分发
│   ├── mamba_config_patch.py / gdn_patch.py / plugin.py  # 版本无关平台/Worker 插件补丁
│   └── cli.py
├── scripts/
│   ├── build.sh                                   # Ascend C 一键干净编译安装
│   ├── calibrate_qwen38.sh                        # Qwen3.8-27B 离线校准脚本（默认 target-block-size=384）
│   └── serve_qwen38.sh                            # 目标 vllm serve 拉起脚本
└── tests/
    ├── test_codec_accuracy.py
    ├── test_ascend_kernels_npu.py
    └── test_vllm_integration.py
```

---

## 快速上手与验收步骤（昇腾 910B4 / 910C，vLLM-Ascend 0.30.0 + CANN 9.2.1 / 0.23.0 + CANN 9.1.0）

### 第一步：编译并安装 Ascend C 扩展与插件
> 切换至 `vLLM-Ascend 0.30.0`（PyTorch 2.10.0 + CANN 9.2.1）时**必须重新编译** `.so` 以匹配 PyTorch/CANN ABI。
```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export SOC_VERSION=ascend910b4   # Atlas A3 (910C) 使用 ascend910_9392
cd stepQuant-vllm-ascend
bash scripts/build.sh
```

### 第二步：算子精度、融合 Gating 与全量单测验收
```bash
python -m stepquant_ascend.cli verify-npu --device npu:0 --batch-size 128 --iters 50
pytest -v tests/
```

### 第三步：离线校准 Qwen3.8-27B（默认 6-bit，约束至 `block_size=384`）
```bash
bash scripts/calibrate_qwen38.sh /softwarePlatform/models_directory/Qwen3.8-27B 6
# 离线 WikiText-2 文本：
bash scripts/calibrate_qwen38.sh \
  /softwarePlatform/models_directory/Qwen3.8-27B \
  6 \
  ./stepquant_plan_bs384.pt \
  --calibration-file /tmp/opencode/wikitext2-train.txt
```

### 第四步：拉起 vLLM 服务
```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export ASCEND_STEPQUANT_PLAN="/custom/path/stepquant_plan_bs384.pt"

bash scripts/serve_qwen38.sh
# 若需高并发（如 256 并发）可透传参数覆盖默认 128：
# bash scripts/serve_qwen38.sh --max-num-seqs 256
```

成功启用时，Worker 启动日志会打印：
- `Loaded calibrated STEPQuant plan from ...`
- `Hybrid block config (delegated=True): block_size=... tokens, raw_ssm_page=..., aligned_ssm_stride=...`
- `STEPQuant GDN active on worker (..., ascendc=True, conv1d=fla_npu_ascendc, fused_gating=True, async_wb=False, ...)`（`0.23.0` 下为 `conv1d=c_ascend_custom`）

---

## 环境变量与配置开关

vLLM 子进程启动器会保留 `ASCEND_*` 前缀且不触发 `vllm.envs` 未知变量告警。插件原生使用 `ASCEND_STEPQUANT_*`，并自动将旧版 `STEPQUANT_*` 镜像过来：

| 白名单环境变量（推荐，零告警） | 兼容别名 | `--additional-config` 键 | 默认值 | 说明 |
|---|---|---|---|---|
| `ASCEND_STEPQUANT_ENABLE` | `STEPQUANT_ASCEND_ENABLE` | `stepquant_enable` | `1` | 设为 `0` 一键关闭插件回退原生 FP32 |
| `ASCEND_STEPQUANT_PLAN` | `STEPQUANT_PLAN` | `stepquant_plan` | 自动发现 | 自定义校准 `.pt` 文件路径或所在目录（跨子进程生效） |
| `ASCEND_STEPQUANT_FUSED_GATING` | `STEPQUANT_FUSED_GATING` | `stepquant_fused_gating` | `1` | 在 Ascend C 核函数内融合 GDN Gating，消除 48 次/步 gating 启动 |
| `ASCEND_STEPQUANT_ASYNC_WRITEBACK` | `STEPQUANT_ASYNC_WRITEBACK` | `stepquant_async_writeback` | `0` | 可选实验开关：开启双流异步写回（910B4 BF16 默认 `0` 走单流最优） |
| `ASCEND_STEPQUANT_WB_CORES` | `STEPQUANT_WB_CORES` | `stepquant_wb_cores` | `0` (自动 70%) | 仅 `ASYNC_WRITEBACK=1` 时生效：后台写回流 AIV 核数上限 |
| `ASCEND_STEPQUANT_BITS` | `STEPQUANT_BITS` | `stepquant_bits` | `6` | 无校准文件时的回退名义位宽（`6` 或 `4`） |
| `ASCEND_STEPQUANT_USE_ASCENDC` | `STEPQUANT_USE_ASCENDC` | `stepquant_use_ascendc` | `1` | 设为 `0` 切换至 PyTorch 参考实现做精度对照 |
| `ASCEND_STEPQUANT_STRICT_PLAN` | `STEPQUANT_STRICT_PLAN` | `stepquant_strict_plan` | `0` | 设为 `1` 时若未找到校准 `.pt` 文件则拒绝启动 |
| `ASCEND_STEPQUANT_KERNEL_BLOCK_SIZE` | `STEPQUANT_KERNEL_BLOCK_SIZE` | `stepquant_kernel_block_size` | 自动探测 (128) | 可选覆盖注意力块对齐粒度（适配未来版本） |
