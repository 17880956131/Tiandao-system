# P761 管线重叠优化 C：打通后台采集→训练 batch 数据通路（消除重复截屏）

> **日期**：2026-10-17
> **作者**：AI 代理（seedream_5.0）
> **配置门控**：`p761_precook_enabled`（CameraEye 内部默认 True，可经 `self._p761_enabled = False` 关闭）
> **编号冲突记录**：P761 经索引实查未占用（最高 P759），按 P 编号分配闸门采用。

---

## 一、背景（等待空档实查）

全脑训练管线等待空档实查报告关键发现：**采集做了两遍**——

- **CameraEye 后台线程**（2s 间隔，常驻 daemon）：订阅 `camera/rgb` → VisionEncoder.extract_features → **256 维特征** → 只进意识矩阵（`orch._consciousness.update`），不进训练 batch。
- **训练步**（每 10 步同步）：`capture_screen()` 桌面截图 → PIL resize 64×64 → `UnifiedMultimodalEncoder.encode_vision` → **128 维特征** → `batch["images"]` + `batch["visual_features"]` + `batch["cognitive_input"]`。
- **AutonomousPerceptionLoop**（5s 可配置）：`capture_screen()` 桌面截图 → YOLO → 256 维概念热编码 → CognitiveMatrixCore + RTD，也不产 64×64 帧或 128 维特征。

**优化点 C** = 打通后台采集→训练 batch 数据通路——训练步不再重复截屏编码——读预编码槽。

---

## 二、现状实查（一致判定——证据）

### 2.1 CameraEye 后台产出

| 项 | 值 |
|---|---|
| 数据源 | `camera/rgb` sensor pool（非桌面截图） |
| 帧形状 | 320×240×3 uint8 |
| 编码器 | `VisionEncoder.extract_features` |
| 输出维度 | 256 维（padded） |
| 去向 | 意识矩阵 + Hilbert bridge + demand engine |
| **是否进训练 batch** | **否** |

### 2.2 训练步需求（training_step_mixin.py:365-453）

| 项 | 值 |
|---|---|
| 数据源 | `capture_screen()`（mss 桌面截图） |
| 帧预处理 | PIL resize 64×64 → /255 → (1,3,64,64) float32 |
| 编码器 | `UnifiedMultimodalEncoder(latent_dim=128).encode_vision` |
| 输出维度 | 128 维 → `batch["visual_features"]` (1,128) |
| 附加 batch 键 | `batch["images"]`=(1,3,64,64), `batch["cognitive_input"]`=(1,128) |

### 2.3 一致性判定：**不一致（编码器不同、维度不同、数据源不同）**

- CameraEye 用 VisionEncoder（256 维），训练需 UnifiedMultimodalEncoder（128 维）——**不同编码器**。
- CameraEye 帧来自 `camera/rgb` sensor pool，训练需 `capture_screen()` 桌面截图——**不同数据源**。
- 但 `capture_screen()` 确实被调了两遍：AutonomousPerceptionLoop（5s 后台）+ 训练步（每 10 步同步）。

**结论**：不能直接复用 CameraEye 已有的 256 维特征。设计为在 CameraEye 常驻线程 `_tick()` 末尾**新增**预编码步骤（用与训练步完全相同的 capture_screen + PIL resize + UnifiedMultimodalEncoder.encode_vision），产出训练步可直接消费的预编码槽。

---

## 三、实施

### 3.1 通路设计

```
CameraEye 后台线程（2s 间隔 daemon）
  ├─ 原有：camera/rgb 帧 → VisionEncoder 256维 → 意识矩阵
  └─ [P761 新增] capture_screen() → 64×64 归一化 → UnifiedMultimodalEncoder.encode_vision(128维)
       → 写入 _p761_precook 槽（threading.Lock 保护）
       → dict: {images(1,3,64,64)float32, feat(1,128)tensor, ts, source}

训练步（每 10 步，P726 块）
  ├─ 1) 离屏 Hub 检查（P733 原路径，不变）
  ├─ 2) [P761 新增] 读 CAMERA_EYE.get_p761_precook(max_age_s=5.0)
  │     ├─ 槽就绪（<5s）→ 直接用槽的 images+feat，跳过 capture_screen+PIL+encode_vision
  │     └─ 槽未就绪（None/过期）→ 降级回原路径 capture_screen+PIL+encode_vision
  └─ 3) 后续 P743/P746 注入（不变）
```

### 3.2 修改文件

| 文件 | 改动 |
|---|---|
| `src/common/L4_0_engines/vision/sources/camera_eye.py` | 新增 `_p761_precook` 槽 + `_p761_precook_training_frame()` + `get_p761_precook()`；`_tick()` 两个分支末尾调用预编码 |
| `src/common/L5_1_system/training_step_mixin.py` | P726 块内插入预编码槽读取（L383-398）；编码步骤复用预编码特征跳过同步 encode_vision（L451-458） |

### 3.3 失败安全降级

- 槽未就绪（None / 超过 5s）→ 训练步自动降级回原路径 `capture_screen()+PIL resize+encode_vision`，**不崩**。
- 预编码异常（编码器初始化失败、截图失败）→ `_p761_precook_training_frame()` 内部 try/except 吞掉，槽保持上一次值或 None。
- 首次启动空窗期（CameraEye 线程未 tick）→ 槽为 None → 降级回原路径截屏编码。

### 3.4 与 P515 感知降频正交

- P515 降频的是 CameraEye `_perceive_interval_scale()`（后台采集间隔放大）。
- P761 预编码槽读取不受 P515 影响——训练步读槽是独立的锁保护读取，不依赖后台 tick 频率。
- 两者可叠加：P515 降频 × P761 重叠时间维度，互不冲突。

### 3.5 P145 合规

- 未创建独立模块/训练器/验证脚本。
- 扩展既有 CameraEye 线程的产出端 + 既有训练步的读端。
- 预编码在后台线程做，训练步只读槽——无独立优化器/独立 backward。

---

## 四、实证（E1-E4）

### E1 消除重复（代码路径证据）

**训练步读预编码槽（不再同步 capture_screen+encode_vision）：**

```
training_step_mixin.py:388  _precook = CAMERA_EYE.get_p761_precook(max_age_s=5.0)
training_step_mixin.py:389  if _precook is not None:
training_step_mixin.py:390      _batch_img = _precook["images"]
training_step_mixin.py:392      _p761_feat = _precook["feat"]
training_step_mixin.py:453  if _p761_feat is not None:
training_step_mixin.py:454      batch["visual_features"] = _p761_feat  # 跳过 encode_vision
training_step_mixin.py:455      batch["cognitive_input"] = _p761_feat
```

**CameraEye 后台预编码槽写入：**

```
camera_eye.py:391   self._p761_precook_training_frame()  # 无摄像头帧分支
camera_eye.py:414   self._p761_precook_training_frame()  # 正常帧分支
camera_eye.py:889   self._p761_precook = {images, feat, ts, source}
```

### E2 帧步耗时下降（实测）

探针 `tmp/p761_probe.py` 实测（本机 Intel Arc 130T / CPU 路径）：

| 路径 | 平均耗时 | min | max |
|---|---|---|---|
| 改造前（同步 capture_screen+PIL resize+encode_vision） | **210.1 ms** | 189.8 ms | 230.7 ms |
| 改造后（读预编码槽） | **0.01 ms** | 0.00 ms | 0.02 ms |
| **节省** | **210.1 ms** | — | — |

预期 40-160ms，实测 210ms（高于预期——本机 encode_vision backbone 加载后推理仍较重）。

### E3 数据一致（形状/来源验证）

| batch 键 | 改造前形状 | 改造后形状 | 一致 |
|---|---|---|---|
| `batch["images"]` | (1,3,64,64) float32 | (1,3,64,64) float32 | ✅ |
| `batch["visual_features"]` | (1,128) tensor | (1,128) tensor | ✅ |
| `batch["cognitive_input"]` | (1,128) tensor | (1,128) tensor | ✅ |
| 编码器 | UnifiedMultimodalEncoder(latent_dim=128) | 同左（后台同实例预编码） | ✅ |

feat_norm 差异（0.3384 vs 0.2808）因采集时刻不同（不同屏幕帧），非编码器差异。

### E4 不回归

- `py_compile` 两个文件均通过。
- 架构审查：ERROR 3（全他线既有 adb/xpu/whole_brain_ae 基线），WARNING 5（全 CODE-LEN 存量），**零新增**。
- 降级路径保留：槽未就绪→回原路径，行为等价。

### 达标判定：**E1-E4 全过 → 启用**

---

## 五、不回归与诚实边界

- **诚实边界**：预编码槽的特征来自后台 2s 间隔的 capture_screen，与训练步同步截屏存在最多 ~2s 的时间差（槽 max_age_s=5.0s 容忍窗口）。对训练而言这是可接受的（视觉帧不需要逐帧实时同步），但严格意义上不是"同一帧"。
- **诚实边界**：CameraEye 后台线程额外做了一次 capture_screen + encode_vision（2s 间隔），CPU 开销从训练步临界路径转移到后台线程，总 CPU 开销略增（后台多做一次编码），但训练步帧步耗时大幅下降。
- **未验证**：生产环境全脑训练长时运行稳定性（探针仅单次实测）；P515 降频与 P761 叠加的极端场景。
- **配置门控**：`self._p761_enabled = True` 默认开；关闭设 `False` 即完全退回原路径。

---

## 六、关联文件

- 修改：`src/common/L4_0_engines/vision/sources/camera_eye.py`
- 修改：`src/common/L5_1_system/training_step_mixin.py`
- 探针（已清理）：`tmp/p761_probe.py`
