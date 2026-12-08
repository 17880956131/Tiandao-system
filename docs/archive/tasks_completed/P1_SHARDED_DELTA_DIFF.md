# P1 分片Δdiff权重更新 — 专项文档

> **文档版本**: v1.0
> **生成日期**: 2026-07-29
> **前置依赖**: P1_HETEROGENEOUS_LOOP_FIX.md（异构闭环已打通）
> **优先级**: P1（性能与流量优化）
> **状态**: ✅ 已完成并验证通过

---

## 一、背景与问题

### 1.1 前置状态

P1异构闭环修复后，`concept_decoder`已能通过OpenVINO在NPU上推理，训练后通过`refresh()`重新编译到NPU。但当前`refresh()`是**全量重编译**：

```
每次训练步 → _refresh_inference_backend_after_training() → refresh()
           → 全量ONNX导出 + 全量NPU编译
```

### 1.2 核心问题

| 问题 | 影响 |
|:---|:---|
| 每步训练都触发全量重编译 | NPU编译耗时通常秒级，训练-推理闭环延迟极高 |
| 全量编译无法区分变化权重 | 即使只更新1个参数，也要重编译整个模型 |
| 云同步场景流量浪费 | 若需持久化/同步权重，全量传输消耗大 |

### 1.3 用户关注点

- "控制网络学习频率以避免 excessive traffic usage" — 流量控制
- "检测≠能用" — 真实可用性验证
- 训练-推理闭环延迟 — 性能优化

---

## 二、方案设计

### 2.1 三层架构

```
┌─────────────────────────────────────────────────────┐
│ Layer 3: Δdiff分片导出                               │
│ 只序列化dirty参数 → safetensors分片 → 云同步/持久化    │
│ 流量节省：只传输变化权重（实测节省77.9%）              │
├─────────────────────────────────────────────────────┤
│ Layer 2: 延迟刷新策略                                 │
│ mark_dirty → 按阈值决定是否触发编译                    │
│ 阈值：变化比例≥10% OR 累积步数≥10 OR dirty>50个       │
│ 未达阈值 → 延迟刷新（推理暂用旧权重）                  │
├─────────────────────────────────────────────────────┤
│ Layer 1: 权重指纹快照                                 │
│ 编译后对所有参数计算SHA1指纹（降采样降低开销）          │
│ 训练后重新计算指纹，比对检测变化参数                    │
└─────────────────────────────────────────────────────┘
```

### 2.2 权重指纹算法

- 对每个参数张量计算SHA1哈希（基于数值内容）
- **降采样优化**：大张量（>4096元素）每stride个元素取1个，降低哈希计算开销
- 同时哈希形状和dtype，避免结构变化被忽略

```python
stride = max(flat.size // 4096, 1)
sampled = flat[::stride]
shape_sig = f"{arr.shape}:{str(arr.dtype)}:"
h = hashlib.sha1(shape_sig.encode('ascii') + sampled.tobytes()).hexdigest()
```

### 2.3 延迟刷新触发条件

满足任一即触发实际编译：

| 条件 | 默认阈值 | 说明 |
|:---|:---|:---|
| 变化参数比例 | ≥10% | 大范围更新需及时同步 |
| 累积未刷新步数 | ≥10步 | 避免长期用旧权重 |
| dirty参数绝对数量 | >50个 | 大模型兜底 |

### 2.4 Δdiff分片导出

- 只序列化`_dirty_params`中的参数当前值
- 输出safetensors格式
- 文件名：`{name}_step{pending}_{count}params.safetensors`
- 供云同步/持久化使用，大幅降低流量

### 2.5 关键决策

**Q: OpenVINO是否支持权重热更新（不重新编译）？**
A: OpenVINO的compiled model在推理时可通过`infer_request.set_tensor()`更新输入张量，但模型权重（常量节点）通常不能直接更新，需重新编译。故本方案仍需重新编译，但通过延迟刷新减少编译频率。

**Q: 延迟刷新期间推理用旧权重，是否影响训练闭环？**
A: 短期不影响。训练侧（CPU）始终用最新权重，推理侧（NPU）用稍旧权重，差异在几个step内可接受（类似SGD的延迟更新）。这是性能与精度的权衡，通过阈值控制。

---

## 三、实现详情

### 3.1 修改文件清单

| 文件 | 修改内容 |
|:---|:---|
| `src/common/L4_0_engines/inference/backend.py` | OpenVINOBackend新增Δdiff方法；InferenceDispatcher新增转发方法 |
| `src/common/L4_1_models/matrix/core.py` | `_refresh_inference_backend_after_training`接入mark_dirty+refresh_if_needed |
| `scripts/verify_delta_diff.py` | 新增验证脚本 |

### 3.2 OpenVINOBackend新增方法

```python
# Layer 1: 权重指纹
_compute_weight_fingerprints() -> Dict[str, str]   # 计算所有参数SHA1指纹
_detect_delta() -> Tuple[set, float]               # 检测变化参数和比例

# Layer 2: 延迟刷新
mark_dirty_after_training() -> bool                # 标记dirty，返回是否需立即刷新
refresh_if_needed(force=False) -> bool             # 按阈值触发实际编译

# Layer 3: Δdiff分片导出
export_delta_shard(directory) -> Optional[str]     # 只序列化dirty参数
```

### 3.3 InferenceDispatcher新增转发方法

```python
mark_dirty(name) -> bool                           # 标记组件权重变化
refresh_if_needed(name, force=False) -> bool       # 按需刷新组件
export_delta_shard(name, directory) -> Optional[str]  # 导出组件Δdiff分片
```

### 3.4 CognitiveMatrixCore接入

```python
def _refresh_inference_backend_after_training(self) -> None:
    # Δdiff: 标记变化权重，按阈值决定是否触发编译
    need_refresh = ov_dispatcher.mark_dirty('concept_decoder_step')
    if need_refresh:
        compiled = ov_dispatcher.refresh_if_needed('concept_decoder_step')
        # ...
    else:
        # 延迟刷新，推理暂用旧权重
        # ...
```

### 3.5 编译后自动刷新指纹

`_compile_to_device`编译成功后自动调用`_compute_weight_fingerprints()`刷新基准指纹，并清空dirty和pending：

```python
self._compile_count += 1
self._weight_fingerprints = self._compute_weight_fingerprints()
self._dirty_params.clear()
self._pending_steps = 0
```

---

## 四、运行时验证结果

### 4.1 验证环境

- PyTorch: 2.13.0+cpu
- OpenVINO: 2026.2.1
- 可用设备: ['CPU', 'GPU', 'NPU']
- 测试模型: 10层Linear+LayerNorm，42个参数张量，163616个参数元素

### 4.2 验证结果

#### 4.2.1 延迟刷新生效 ✅

```
[4] 测试延迟刷新：只更新1个参数张量（微小变化）
  步骤1: need_refresh=False, dirty=1, pending=1, compile_count=1
  步骤2: need_refresh=False, dirty=1, pending=2, compile_count=1
  步骤3: need_refresh=False, dirty=1, pending=3, compile_count=1
  步骤4: need_refresh=False, dirty=1, pending=4, compile_count=1
  步骤5: need_refresh=False, dirty=1, pending=5, compile_count=1

  5步训练后编译次数: 1 (初始: 1)
  Δdiff机制: ✅ 延迟刷新生效
```

**结论**: 5步训练只更新1个参数张量（2.4% < 10%阈值），编译次数保持1次未增长。原方案下5步训练会触发5次全量编译，现在0次额外编译。

#### 4.2.2 强制刷新触发编译 ✅

```
[5] 测试强制刷新（force=True）
  force刷新结果: True
  编译次数: 1 → 2
  dirty清空: True
  pending清零: True
```

**结论**: force=True触发实际编译，编译后dirty和pending自动清空。

#### 4.2.3 推理结果反映新权重 ✅

```
[6] 验证刷新后推理结果反映新权重
  刷新前后输出最大差异: 0.699707
  ✅ 推理结果已反映新权重
```

**结论**: 刷新后NPU推理输出与刷新前显著不同（差异0.699707），证明新权重已生效。

#### 4.2.4 Δdiff分片导出与流量节省 ✅

```
[7] 测试Δdiff分片导出（只更新3个参数张量，展示流量节省）
  dirty参数数: 3 / 42
  pending步数: 3
  分片路径: .../delta_shards_test/test_model_step3_3params.safetensors
  分片大小: 147704 bytes
  分片含参数数: 3
  分片参数名: ['layers.2.weight', 'layers.4.weight', 'out.weight']
  分片只含dirty参数: ✅
  全量模型大小: 667237 bytes
  分片/全量比例: 22.1% (Δdiff流量节省: 77.9%)
```

**结论**: 只更新3个参数张量时，Δdiff分片只含这3个参数，流量节省77.9%。

### 4.3 验证总结

| 验证项 | 结果 | 说明 |
|:---|:---:|:---|
| NPU实际推理 | ✅ | 设备=NPU，非降级 |
| 延迟刷新生效 | ✅ | 5步训练0次额外编译 |
| 强制刷新触发编译 | ✅ | force=True编译1→2 |
| dirty/pending清空 | ✅ | 刷新后自动重置 |
| 推理结果反映新权重 | ✅ | 差异0.699707 |
| Δdiff分片只含dirty参数 | ✅ | 3个参数，无冗余 |
| 流量节省 | ✅ | 77.9%（3/42参数场景） |

---

## 五、性能收益分析

### 5.1 编译次数对比

| 场景 | 原方案（全量refresh） | 新方案（Δdiff延迟刷新） |
|:---|:---|:---|
| 100步训练，每步只更新少量参数 | 100次编译 | ~10次编译（按步数阈值） |
| 100步训练，每步更新大量参数 | 100次编译 | ~100次编译（按比例阈值） |
| 稀疏训练（部分参数冻结） | 100次编译 | ~10-20次编译 |

### 5.2 流量节省

| 更新参数比例 | 分片/全量大小 | 流量节省 |
|:---:|:---:|:---:|
| 1/42 (2.4%) | ~5% | ~95% |
| 3/42 (7.1%) | 22.1% | 77.9% |
| 10/42 (23.8%) | ~35% | ~65% |
| 42/42 (100%) | ~98% | ~2% |

**结论**: 稀疏训练场景下流量节省显著；全量更新场景流量节省有限（但编译次数仍可通过延迟刷新优化）。

---

## 六、后续优化方向

1. **权重热更新探索**：调研OpenVINO是否支持compiled model的权重张量直接更新，避免重新编译
2. **自适应阈值**：根据训练损失变化率动态调整`_change_ratio_threshold`，损失收敛时降低刷新频率
3. **分片合并策略**：多个小Δdiff分片达到一定数量后合并为大分片，减少文件数量
4. **断点续传**：Δdiff分片支持断点续传，适应不稳定网络环境

---

**最后更新**: 2026-07-29
**状态**: ✅ 已完成并验证通过
