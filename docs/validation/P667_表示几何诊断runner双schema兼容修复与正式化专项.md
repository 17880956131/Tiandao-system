# P667 表示几何诊断 runner 双 schema 兼容修复与正式化专项

> 背景：P663 治理清单定位 84 个"registry 未注册"根因是诊断脚本 `load_registry_index()` 只读旧 `components:` 段、忽略 `modules:` 新分片（2726 条 P596 真源）。P666 静态审计已证主线读取路径全部兼容 `modules:`，盲区仅在 tmp/ 诊断脚本。本专项修脚本盲区 + 把 runner 从 tmp/ 提升为 scripts/ 正式资产。

---

## 一、根因与修复方式

### 1.1 旧函数盲区（tmp/representation_geometry_diag.py L61）

```python
for c in d.get("components", []):   # 只读旧段
    cid = c.get("id") or c.get("module_id")
    if cid and cid not in index:
        index[cid] = (c.get("file"), c.get("class"))
```

- 索引规模：~1132 条（仅 auto_generated_components.yaml）。
- 250 个 P596 真源分片里的 `modules:` 段（2726 条，含 `module_id`/`python_path`/`class_name`/`aliases`）完全未读。
- activity_layers.yaml 用短 id（如 `action_executor`），在新分片里这些短 id 要么直接做 `module_id`，要么在 `aliases` 里。

### 1.2 新函数修复要点

`scripts/geometry_diagnose.py` `load_registry_index()` 重写：

1. **遍历全部分片**（sorted glob，行为可复现），跳过 `quick_reference.yaml`（非分片真源）。
2. **新 `modules:` 段优先**：读 `python_path`（已是 dotted，如 `common.L4_1_models.neural.special.motor_cortex`）+ `class_name`；同时把 `module_id` 和每个 `alias` 都登记为短 id。
3. **旧 `components:` 段兜底**：`file=src/.../x.py` → dotted（去 `src.` 前缀与 `.py` 后缀）；仅当新段未覆盖该 id 时才登记（`modules_hits` 集合守门）。
4. **冲突规则**：同 id 双登记 → 新 `modules:` 段优先（P596 真源裁决）；同 schema 内 first-wins（分片按字典序，可复现）；缺 `python_path`/`file` 或 `class_name`/`class` 的条目跳过；不按 `status` 过滤（pending_owner/superseded 仍登记，交由实例化/forward 阶段如实失败——规则 Q 诚实）。
5. **`resolve_class()` 简化**：索引值统一为 `(dotted_module, class_name)`，旧 `file` 路径转换在加载时一次完成，不再运行时拼路径。

索引规模：1132 → **4575**（含 aliases 展开）。

---

## 二、解锁数实证（前后对比）

### 2.1 总数对比（固定种子 20261012，幂等两次逐值一致）

| 口径 | 修复前（v14） | 修复后（P667） | Δ |
|------|--------------|---------------|---|
| ok（可诊断） | 14 | **30** | **+16** |
| undiagnosable | 103 | 86 | −17 |
| 总计 | 117 | 116 | −1* |

\* 总数差 1 是去重逻辑：专用路径 `four_head_language_model`/`vision_encoder_l425` 在通用路径也命中后被去重覆盖，与本次修复无关。

### 2.2 新解锁 16 组件逐个实证（P600 口径：真 forward 出有限非 NaN 张量）

| 组件 | mode | entropy | curvature | shape | method | 有限性 |
|------|------|---------|-----------|-------|--------|--------|
| action_executor | adaptive_2d | 1.6221 | 2.1081 | 8x64 | forward | 全有限 ✓ |
| auditory_spike_train | strict_3d | 0.0000 | nan | 8x32x64 | forward | ent 有限，curv=nan（脉冲列样本数不足，规则允许） |
| snn_decoder | strict_3d | 0.2605 | 2.9484 | 8x64x12 | forward | 全有限 ✓ |
| stdp_spike | adaptive_2d | 1.6545 | 2.0719 | 8x64 | forward | 全有限 ✓ |
| touch_spike_train | strict_3d | 0.0000 | nan | 8x8x32 | forward | ent 有限，curv=nan（脉冲列） |
| wi_fi_csi_component | adaptive_2d | 2.0081 | 2.1336 | 8x128 | encode | 全有限 ✓ |
| common_L4_0_engines_language_four_head_transformer | strict_3d | 0.5353 | 1.9675 | 8x64x250000 | forward | 全有限，但输出为 vocab logits（250k 维）非隐表示——见 §2.4 诚实标注 |
| hilbert_consciousness | adaptive_2d | 0.0000 | 2.0775 | 64x64 | forward | 全有限，但 batch 维=64 而非 8（forward 忽略输入 batch），shape 异常 |
| multimodal_fusion | adaptive_2d | 1.9820 | 2.0982 | 8x128 | forward | 全有限 ✓ |
| self_assembling_model | strict_3d | 3.9861 | 2.0963 | 8x64x2048 | forward | 全有限，输出 2048 维疑似 logits/分类头，非隐表示 |
| unified_rl_system | adaptive_2d | 0.1979 | 2.1111 | 8x10 | forward | 全有限 ✓（维度 10，小） |
| vision_encoder | adaptive_2d | 2.0042 | 2.1084 | 8x128 | encode_flat | 全有限 ✓ |
| attention_network | adaptive_2d | 1.9484 | 2.0875 | 8x256 | forward | 全有限 ✓ |
| self_shape_mlp | strict_3d | 0.9078 | 2.1774 | 8x15x14 | forward | 全有限 ✓ |
| spatial_gradient_attention | adaptive_2d | 1.9793 | 2.1926 | 8x256 | forward | 全有限 ✓ |
| vision_understander | adaptive_2d | 1.9184 | 2.0429 | 8x128 | forward | 全有限 ✓ |

**无空输出、无 NaN entropy**（unified_neural_network 教训未重演）。

### 2.3 解锁数与 P663 预估的差距（诚实说明）

P663 预估"41 个在新 schema 已登记且 file/class 可解析"。实际：
- **索引层**：84 个"registry 未注册"全部从索引可解析（0 残留盲区），索引规模 1132→4575。
- **forward 层**：仅 16 个真正跑通 forward 出有限张量。
- **剩余 67 个仍 undiagnosable 的原因分布**：
  - 43 个"非 nn.Module"——service/factory/config 类，本就不是可训练模块（category b/c，设计层）；
  - 7 个 shape mismatch（forward 电池输入维度不对，category a 但需更富电池）；
  - ~10 个实例化失败（缺 required 参数，category b 设计层）；
  - ~7 个其他（conv2d 要 4D、缺 forward、导入失败等）。

**结论**：schema 盲区修复本身成功（84→0 索引盲区），但预估 41 解锁偏乐观——把"索引可解析"等同于"可诊断"了。真实解锁 16 个，其余 25 个 a 类组件暴露的是 forward 电池不够富/组件需配置化实例化，属下一轮工作（不在本专项范围）。

### 2.4 语义边界标注（规则 Q）

三行 ok 需读者警惕：
- `common_L4_0_engines_language_four_head_transformer`（8x64x250000）：是直接 forward `randint[B,64]` 得到的 vocab logits，不是隐状态。真正的语言隐表示由专用路径 `four_head_language_model`（hook:output_norm，8x32x896）捕获。此行测的是 logits 几何，不是表示几何。
- `self_assembling_model`（8x64x2048）：2048 维输出疑似分类头/logits。
- `hilbert_consciousness`（64x64）：batch 维 64 ≠ 8，forward 忽略了输入 batch，输出是内部固定尺寸张量。

这三行仍记 ok（P600 字面口径：有限非 NaN 张量），但判读时不应与真正的隐表示行混为一谈。

---

## 三、剩余不可诊断复核（对照 P663 a/b/c 分类漂移）

| P663 分类 | 原数 | 修复后状态 | 漂移判定 |
|----------|------|-----------|---------|
| a（可修=解析 modules 即解锁） | 51 | 16 ok + 35 仍失败（43 非 nn.Module 中的 a 子集 + 10 实例化/shape） | a 类预期高估；真实 a 类"修 schema 即通"=16，其余 35 实为 b（需配置/富电池） |
| b（设计层） | 31 | 约 40+（原 31 + 从 a 漂移过来的 ~9） | 漂移到 b 合理：缺参/非 Module 本就是设计层 |
| c（死代码） | 11 | 11（pending_owner/superseded/archived） | 未漂移 ✓ |

---

## 四、runner 正式化决策

**决策：正式化。** 把 `tmp/representation_geometry_diag.py` 提升为 `scripts/geometry_diagnose.py`，与 `scripts/representation_geometry.py`（纯函数库）、`scripts/geometry_compare.py`（基线对比）同列。

**理由**：
1. **P660 工具链已成形**：`geometry_compare.py` 已 subprocess 调 runner 做重跑对比，runner 是该工具链的一环，放 tmp/ 会让基线对比链断档。
2. **schema 修复后脚本稳定**：索引 4575、幂等两次逐值一致、pytest 653 基线不破、架构审查零新增（scripts/ 下新文件 ~430 行，低于 1000 行限）。
3. **解锁数虽 16 非 41，但方向确凿**：14→30 是 +114%，且脚本已成为可复现官方能力（P660 用户裁决方向："55 组件级体检成为可复现官方能力"——当前 30，后续富电池可继续解锁）。
4. **P297 出口条件**：验证阶段脚本一旦被另一正式脚本（geometry_compare.py）依赖并作为基线重跑入口，即不应停留在 tmp/。

**变更文件**：
- 新增 `scripts/geometry_diagnose.py`（正式版，docstring 标注 P665→实际 P667 正式化）。
- 修改 `scripts/geometry_compare.py`：`DIAG_RUNNER` 路径 `tmp/representation_geometry_diag.py` → `scripts/geometry_diagnose.py`；docstring/print 提示同步。
- tmp/ 旧版保留（不删，便于回退；tmp/ 不跟踪 git）。

---

## 五、验证数字

| 验证项 | 结果 |
|--------|------|
| 幂等（同种子 20261012 两次 run2 vs run3） | 逐值一致 ✓ |
| pytest（tests/perf/test_verify_basic_loss_fix.py + tests/test_smoke.py） | **653 passed** in 53.97s（与 P660 基线一致） |
| 架构审查（scripts/architecture_audit.py） | CRITICAL 0 / ERROR 2（存量 xpu/hardware，未碰）/ WARNING 2（存量 training_engine.py 1031 行 + dashboard.py 1037 行，未碰）；**零新增** |
| py_compile（scripts/geometry_diagnose.py） | OK |

---

## 六、关联

- P660（工具链落地）、P663（治理清单）、P666（主线 schema 盲区审计）、P297（验证阶段出口）、P600（真 forward 口径）、P596（modules: 真源裁决）、规则 Q（诚实）。
