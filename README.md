# STEPQuant for vLLM-Ascend (`stepQuant-vllm-ascend`)

基于 **Ascend C** 与 **CANN** 实现的 **STEPQuant**（*STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization*, arXiv:2609.38169v1）无损加速插件，面向 **vLLM-Ascend（0.23.0 至 0.30.0+ 版本无关适配）** 与 **Qwen3.8-27B**（Gated DeltaNet 混合架构）。

---

## 核心架构与无损性能设计

### 1. 昇腾 NPU 双流 AIC/AIV 异步重叠 + 融合 Gating（P3 无损加速）
在 **昇腾 Atlas A2 / A3 (`dav_c220`, 184 KiB 可用 UB) 与 Atlas A5 (`dav_3510`, 248 KiB UB)** 上，AIC（Cube 核）与 AIV（Vector 核）物理分离：
1. **双流异步 Readout / Writeback（`ASCEND_STEPQUANT_ASYNC_WRITEBACK=1`，默认开启，与单流逐比特一致）**：
   - **主计算流 `stepquant_recurrent_readout`（关键路径）**：融合 GDN gating + Q/K L2 norm + 反量化 + Delta 更新 + Readout 输出 + FP16 pivot 写回，并仅输出 ~4 MiB 静态复用的 `(delta, k_norm, decay)` 轻量载荷（消除 ~65% 的 AIV 关键路径耗时）；
   - **后台写回流 `stepquant_recurrent_writeback`（单条复用 `NPUStream`）**：跳过已写完的 FP16 pivot，将整数 head 均匀分配到全部 AIV 核，在主计算流执行本层 `out_proj` / `MLP`（AIC Cube GEMM）+ HCCL AllReduce + 下层 `in_proj` / `conv1d` 期间，异步完成逐比特精确的 Delta 重放、Key-Row-Aware Dual-Axis 3-pass WLS 拟合、128 宽 `int16_t` 打包与 MTE3 写回；
   - **ACLGraph 安全收口**：前 `N-1` 个本地 GDN 层走双流重叠，最后一个本地 GDN 层合流后走单流融合，数学上保证进入图退出前 `wb_stream` 100% 汇合到主计算流，兼容 `FULL_DECODE_ONLY` 全档位捕获与 `PP >= 1`。
2. **融合 GDN Gating（`ASCEND_STEPQUANT_FUSED_GATING=1`，默认开启）**：
   - 在 Ascend C 核函数内以精确 FP32 直接计算 `softplus(a + dt_bias)`、`decay = exp(-exp(A_log) * softplus)` 与 `beta = sigmoid(b)`（含上界截断防溢出），每 Decode 步减少 **48 次外部 gating 内核启动**与 48 次 `g/beta` GM 读写往返。
3. **零 RW/RR Bank 冲突 `[V, K]` 片上 UB 架构 + 形式化验证的 1-bit 事件同步**：
   - 64 KiB `xBuf` + 64.25 KiB 错位 `workBuf` + 17 KiB `stripeBuf` + 17.25 KiB `auxBuf`，所有关键算子总 UB `145–173.5 KiB << 184 KiB`；
   - `LoadAndDequantHead` 与 `FitPackAndStoreHead` 全路径消除 `int16_t` 编解码 RW bank 冲突；
   - 全 5 个 Ascend C 核函数采用独占 `AllocEventID`/`ReleaseEventID` 隔离，零 `MTE3_MTE2` 事件，且 `OpCommand::SetCustomHandler` 严格只捕获裸 `data_ptr()` 指针与 POD 参数（杜绝异步队列线程 GIL 死锁）。

### 2. 无 `vllm-ascend` 版本强依赖（适配 `0.23.0 .. 0.30.0+`）
- **C++ / Ascend C 层零框架依赖**：`_stepquant_ascend_C` 仅链接 `torch`、`torch_npu`、`ascendcl`、`runtime`，完全不依赖 `vllm-ascend` 源码或头文件路径。
- **Python 能力探测适配层（`stepquant_ascend/compat.py`）**：
  - 所有 vLLM / vLLM-Ascend 内部符号（`adapt_patch`、`register_ascend_customop`、`NPUPlatform`、`DeviceOperator`、`npu_causal_conv1d_custom`、`chunk_gated_delta_rule`、`GDNAttentionMetadata`）统一经多候选路径 + `inspect.signature` 过滤探测与缓存，无硬编码版本路径；
  - 挂载 `GatedDeltaNetAttention.__init_subclass__` 钩子并递归遍历 `__subclasses__()`，即便 `0.30.0+` 移除 `adapt_patch` 或重命名 Ascend GDN 子类仍可自动生效；
  - `HybridAttentionMambaModelConfig.verify_and_update_config` 优先委托给当前安装版本的上游原生实现，自动继承 `0.23.0 .. 0.30.0+` 的 KV 管理器与混合池演进，仅在上游拒绝压缩页时回退内置对齐逻辑。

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
│       ├── stepquant_recurrent_gdn_kernel.cpp     # 单流融合 Decode AIV 算子（含融合 Gating & L2 norm）
│       ├── stepquant_recurrent_readout_kernel.cpp # 双流 Phase 1（主流关键路径 Readout + FP16 pivot）
│       ├── stepquant_recurrent_writeback_kernel.cpp # 双流 Phase 2（后台流整数 head 拟合打包写回）
│       ├── stepquant_encode_state_kernel.cpp      # Prefill 边界压缩编码算子
│       └── stepquant_decode_state_kernel.cpp      # Prefill 边界解压缩算子（融合置零）
├── stepquant_ascend/
│   ├── compat.py                                  # vLLM / vLLM-Ascend 0.23..0.30+ 版本无关适配层
│   ├── core.py / allocation.py / calibration.py   # 精确算法、TP-shard 约束 DP、WikiText-2 离线校准
│   ├── layout.py / ops.py / config.py             # 256B 对齐页布局、TP 切分、双流/单流算子分发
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

## 验收与部署步骤（昇腾 910B4 / 910C，vLLM-Ascend 0.23.0+）

### 第一步：编译并安装 Ascend C 扩展与插件
```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export SOC_VERSION=ascend910b4   # Atlas A3 (910C) 使用 ascend910_9392
cd stepQuant-vllm-ascend
bash scripts/build.sh
```

### 第二步：验证算子精度、融合 Gating、双流逐比特一致性与 ACLGraph
```bash
# 验证全 5 位宽精度、融合 Gating+L2Norm 精度、双流 vs 单流逐比特一致性，以及单流/双流延迟拆解
python -m stepquant_ascend.cli verify-npu --device npu:0 --batch-size 128 --iters 50
pytest -v tests/
```

### 第三步：离线校准 Qwen3.8-27B（默认按真实 DP 失真约束至 `block_size=384`）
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

---

## 环境变量与配置开关

vLLM 子进程启动器会保留 `ASCEND_*` 前缀且不触发 `vllm.envs` 未知变量告警。插件原生使用 `ASCEND_STEPQUANT_*`，并自动将旧版 `STEPQUANT_*` 镜像过来：

| 白名单环境变量（推荐，零告警） | 兼容别名 | `--additional-config` 键 | 默认值 | 说明 |
|---|---|---|---|---|
| `ASCEND_STEPQUANT_ENABLE` | `STEPQUANT_ASCEND_ENABLE` | `stepquant_enable` | `1` | 设为 `0` 一键关闭插件回退原生 FP32 |
| `ASCEND_STEPQUANT_PLAN` | `STEPQUANT_PLAN` | `stepquant_plan` | 自动发现 | 自定义校准 `.pt` 文件路径或所在目录（跨子进程生效） |
| `ASCEND_STEPQUANT_ASYNC_WRITEBACK` | `STEPQUANT_ASYNC_WRITEBACK` | `stepquant_async_writeback` | `1` | 开启双流异步 Readout/Writeback（在 `self.norm` 之后、`self.out_proj` 前发射，与 AIC Cube 重叠） |
| `ASCEND_STEPQUANT_WB_CORES` | `STEPQUANT_WB_CORES` | `stepquant_wb_cores` | `0` (自动 70%) | 后台 `writeback` 流 AIV 核数上限（`0`=自动留出 30% 空闲 AIV 核如 910B4 用 28/40 核；`>0`=指定核数；`-1`=不限） |
| `ASCEND_STEPQUANT_FUSED_GATING` | `STEPQUANT_FUSED_GATING` | `stepquant_fused_gating` | `1` | 在 Ascend C 核函数内融合 GDN Gating，消除 48 次/步 gating 启动 |
| `ASCEND_STEPQUANT_BITS` | `STEPQUANT_BITS` | `stepquant_bits` | `6` | 无校准文件时的回退名义位宽（`6` 或 `4`） |
| `ASCEND_STEPQUANT_USE_ASCENDC` | `STEPQUANT_USE_ASCENDC` | `stepquant_use_ascendc` | `1` | 设为 `0` 切换至 PyTorch 参考实现做精度对照 |
| `ASCEND_STEPQUANT_STRICT_PLAN` | `STEPQUANT_STRICT_PLAN` | `stepquant_strict_plan` | `0` | 设为 `1` 时若未找到校准 `.pt` 文件则拒绝启动 |
| `ASCEND_STEPQUANT_KERNEL_BLOCK_SIZE` | `STEPQUANT_KERNEL_BLOCK_SIZE` | `stepquant_kernel_block_size` | 自动探测 (128) | 可选覆盖注意力块对齐粒度（适配未来版本） |
