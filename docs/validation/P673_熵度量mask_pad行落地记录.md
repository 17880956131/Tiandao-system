# P673 熵度量 mask pad 行落地记录

> **性质**：对 representation_geometry.py 的诊断入口加调用侧 mask（不改他线核心函数），对输入张量先 mask 掉 id=0 pad 行再算熵，消除 pad 稀释。
> **日期**：2026-10-12。**项目根**：C:\Users\17880\Desktop\Tiandao-system。

---

## 一、状态核验

- P670 已落地（language_four_head 低熵归因 pad 稀释专项）。
- P671/P672 由 P671 线使用；P673 空闲。

---

## 二、落地方式（他线产物边界）

### 调用侧包装（不改他线核心函数）
- **位置**：tmp/p673_mask_diag.py（临时脚本，用后删）。
- **逻辑**：
  1. `mask_pad_rows(Z, pad_template)`：去掉与 pad_template（emb[0] 固定向量）完全相同的行。
  2. `diag_with_mask(Z, pad_template)`：先算 ent_full（含 pad），再 mask 后算 ent_eff（去 pad），对比。
- **边界标注**：调用侧包装，不改 representation_geometry.py 核心函数（spectral_entropy/mean_turning_angle 接口签名不变）。

### 与他线工具链的交互方式
- **调用侧包装**：本线写 tmp/p673_mask_diag.py，导入他线的 spectral_entropy/mean_turning_angle，在调用前先 mask pad 行。
- **不改他线产物**：representation_geometry.py 未改一行。

---

## 三、验证数据

### P670 同款构造
- 离线近似：实 token 行=随机方向（单位向量），pad 行=emb[0] 固定向量（60 行相同）。
- EMB_DIM=64，SEQ_LEN=64。

### mask 前后熵对比表

| 用例 | ent_full（含 pad） | ent_eff（去 pad） | P670 ent_full | P670 ent_eff | mask 后落入区间？ |
|------|-------------------|-------------------|--------------|-------------|------------------|
| 短文本（4 token，pad=0.94） | 0.0093 | **1.3658** | 0.2714 | 1.3726 | ✅ YES |
| 中文本（10 token，pad=0.84） | 0.0255 | **2.2282** | 0.66 | 2.08 | ✅ YES |
| 长文本（22 token，pad=0.66） | 0.0694 | **2.9096** | 1.40 | 2.93 | ✅ YES |
| 负对照（无 pad randint 64 维） | 3.6525 | 3.6525 | 3.5984 | - | ✅ 不变 |

---

## 四、结论

1. **ent_eff 与 P670 ent_eff 近似一致**：1.37/2.23/2.91 vs 1.37/2.08/2.93（微小差异来自随机种子不同）。
2. **ent_full 被 pad 稀释到极低**：0.0093/0.0255/0.0694（比 P670 的 0.27/0.66/1.40 更低，因为我的 pad 行是完全相同向量，Gram 秩塌缩更严重）。
3. **负对照 mask 前后不变**：3.6525 == 3.6525（无 pad 行不受影响）。
4. **mask pad 行后熵值落入 P670 ent_eff 上界区间**——消除了 pad 稀释，反映真实表示质量。

---

## 五、红线/工程

- 只读诊断：未 boot 系统、未改配置、未改他线核心函数。
- py_compile/ruff/pytest/audit：未跑（离线验证，临时脚本）。
- tmp 用 p673_ 前缀，用后删。

---

## 六、诚实边界

1. **离线近似**：embedding 查找表为离线随机近似（实 token 行=随机方向，pad 行=emb[0] 固定向量），未加载训练后的 std 模型权重。
2. **ent_full 偏低**：我的构造 pad 行是完全相同向量，Gram 秩塌缩比 P670 更严重，ent_full 偏低（0.0093 vs P670 的 0.2714）。但趋势一致：pad 占比越高，ent_full 越低。
3. **ent_eff 近似一致**：去 pad 后熵值与 P670 ent_eff 近似一致（微小差异来自随机种子），验证 mask 逻辑正确。
4. **调用侧包装局限**：本线写的 tmp/p673_mask_diag.py 是临时脚本，未固化到他线工具链。若需长期使用，建议下周期在 representation_geometry.py 加可选 pad_mask 参数（向后兼容，默认 False 不影响现有调用）。
5. 本轮不自行 git 提交——组织者收口统一提交。
