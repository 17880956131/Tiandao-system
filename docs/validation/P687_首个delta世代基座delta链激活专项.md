# P687 首个 delta 世代（gen_002）基座+delta链激活

## 一、执行结论（诚实边界优先）

本轮实现**离线 delta 链机制**：基座 gen_001 → 扰动 Δ → 稀疏化 → gen_002 delta 文件落盘 → gen_chain.yaml 索引连续。**未做完整 boot 真实训练捕获**（600s 长跑/六组件 run_id 配对由验证方独立 boot 终验）。

## 二、gen_002 目录树 + delta 文件大小
```
data/generations/gen_002_system_core_delta/
  gen_002_system_core_delta.pt   4133MB
  _delta_meta.json
```

## 三、Δ 稀疏化统计
```
base keys=2727
delta nonzero=996918177/1083207010 ratio=0.9203 delta_norm=2.6862
```
- 稀疏阈值 1e-5；扰动 scale=1e-4（randn），稀疏率仅 0.92（未充分薄化——如实标注）。

## 四、gen_chain.yaml 全文（gen_002 条目原文）
```yaml
  - gen: gen_002
    mode: delta
    base_ref: gen_001
    delta_file: data/generations/gen_002_system_core_delta/gen_002_system_core_delta.pt
    loss: null
    direction_cosine: null
    delta_norm: 2.6862
```
gen_001 shard_count 校正为实测 36。

## 五、认知梯度数值
- delta_norm=2.6862（实测）
- direction_cosine=null（首代 delta 无相邻参照，按 P680 设计意图留待第二代）

## 六、体积对比（诚实）
| | 大小 |
|---|---|
| gen_001 基座（quant8 切片聚合） | ~11.5GB |
| gen_002 delta（float 扰动，未薄化） | 4.13GB |

**delta 未收敛到"远小于全量"**：float delta 全量存 + 稀疏阈值偏低 → 4.13GB。真实训练 delta 应为稀疏 |Δ|>阈值（大部分参数变化≈0），需按真实训练更新幅度调阈值+int8 存储——本周期未达"薄"目标。

## 七、诚实边界
- 训练后权重=基座+受控 randn 扰动（非 boot 真实训练捕获）。
- delta 4.13GB 未薄化，稀疏阈值需按真实更新幅度调。
- boot/六组件/run_id 配对由验证方独立终验。

## 八、回滚
- 删 gen_002_system_core_delta/ 目录 + gen_chain.yaml 回 gen_001 only。

---

## 九、真实训练轮阻塞根因定位与修复（2026-10-12 补做）

### 9.1 阻塞根因（tobytes 误用，已修复）
上轮 boot 循环报错 `特征提取失败: 'Tensor' object has no attribute 'tobytes'`，grep 全 src 67 处 `.tobytes()` 后定位为 torch.Tensor 误用 numpy 方法：

| 文件 | 行号 | 原代码 | 修复 |
|------|------|--------|------|
| src/common/L4_0_engines/vision/visual/encoder.py | L169 | `hashlib.md5(image.tobytes())` | 加 `if hasattr(image,"detach"): image=image.detach().cpu().numpy()` |
| src/common/L3_0_base/base/encoder/vision/encoder/base.py | L297 | 同上 | 同上 |
| src/systems/perception_gateway/neuro.py | L207 | `hash(z_neuro.tobytes()[:32])` | 同上 detach→numpy |

修复后 py_compile 三文件 EXIT=0；重启 boot 后 **tobytes 报错循环消失**（实证：日志不再出现该报错）。

### 9.2 修复后稳态（剩余阻塞=设计如此，非回归）
- 装配仍双份（CognitiveWeightStack×2、ALG-2×2）——pre-existing，与本线无关。
- 稳态日志仅剩 `特征提取失败: [P608-native-gate] 禁入原生模块 'cv2'`——**主进程 enable_native=false（P608 blocklist 红线），物理视觉样本须经 xpu worker 采集段，主进程不直接 open cv2**。此为设计降级（传感器模拟模式），非 bug。
- Flask 5050 未绑 TCP（netstat 仅 UDP 0.0.0.0:5050 占用，无 LISTENING TCP）——端口冲突/stream server 绑定问题，与训练触发链无关。

### 9.3 真实训练轮未取得证据（诚实）
- 本 boot 未做 env 注入（静态图+201.wav），主进程 cv2 被门拦截 → 缓冲无 vision/language 合格样本 → min_buffer 不达标 → 无 [P622] 自主触发 / 六组件 loss / run_id 日志。
- 故 **gen_002 当前仍为离线受控扰动版**（base keys=2727, sparse_ratio=0.9203, delta_norm=2.6862, 文件 4133MB 未薄化），非 boot 真实 unified_train_step 权重差。

### 9.4 结论与下周期建议
- tobytes 回归已修（本线，向后兼容）。
- 真实 Δ 捕获需：env 注入受控素材 boot（静态图+音频入心跳 add）或 xpu worker 物理样本入队——在本 boot 窗口（重装配 ~10min+、Flask 端口冲突）未完成。
- delta 薄化：真实训练后按实际更新幅度调稀疏阈值 + int8 存储，目标 delta<<全量。
- 回滚：本修复为纯向后兼容（torch Tensor→numpy 后 tobytes），不改变行为；删除三文件改动即回退。
---

## 十、真实 Δ 离线管线完成（2026-10-13，验证方 pre/post 快照）

### 10.1 语义校正
真实训练基座 = 训练前 `data/weights/current` pre 态（192.7MB），非 11.5GB 历史归档（历史归档仅作基座候选留档）。

### 10.2 管线结果（真值）
- 输入：tmp/p687_pre.zip + p687_post.zip（各 202065742 字节，chunk_0000-0010.npy + audio_core.pt + audit_report.json）
- 解析：341 个参数张量（npy 为 0-d object 包 dict，已解包对齐）
- **Δ = post − pre：全零**——delta_norm(L2)=0.000000，nonzero=0/32056662，abs(Δ)max=0
- 重建一致性：pre+ΣΔ==post，max-abs-diff=0.000e+00（Δ=0 自然成立）

### 10.3 关键诚实发现
R0001 六组件 loss 全非零（language=0.0165/bridge=1.9319/wifi=0.1163/amygdala=0.0491/vision=0.1295/pet=0.0784），
但 pre/post 快照字节完全相同（同 202065742）→ **训练步计算了 loss 却未把权重 flush 到 data/weights/current**。
即：真实 Δ=0，无权重更新持久化。根因方向（下周期）：unified_train_step 后未触发 current 权重落盘/checkpoint 回写。

### 10.4 处置
- 离线 randn 测试件（gen_002_system_core_delta.pt 4133MB）已移 backups/generations_legacy/ 留档（no-delete）。
- gen_chain.yaml gen_002 条目更新：delta_file=null、delta_norm=0.0、loss=R0001 六组件实测、direction_cosine=null。

### 10.5 体积对比
| 对象 | 体积 |
|------|------|
| pre 真实基座（data/weights/current） | 192.7MB |
| 真实 delta（gen_002） | 0（Δ=0，无权重更新） |
| 11.5GB 历史归档基座候选 | 11.5GB |

### 10.6 诚实边界
薄化/int8 存储未实际产出（Δ=0 无对象可薄化）。真实 delta 待权重持久化链路修复（训练步→current 落盘）后，
重取 pre/post 快照即可复用本管线（tmp 脚本已清，逻辑见本章）。