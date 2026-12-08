# 传感器接入与数据闭环专项方案：从采集到学习的完整感知-认知闭环

> **文档版本**：v1.0
> **创建日期**：2026-07-17
> **优先级**：P1（系统从"纯文本"走向"多模态感知"的关键一步）
> **配套文档**：
> - [SENSOR_PREPROCESSING_PIPELINE_STANDARDIZATION.md](./SENSOR_PREPROCESSING_PIPELINE_STANDARDIZATION.md) — 预处理管道标准化
> - [CONFIG_DATA_DIRECTORY_GOVERNANCE_PLAN.md](./CONFIG_DATA_DIRECTORY_GOVERNANCE_PLAN.md) — 数据文件夹治理

---

## 前置结论：传感器系统现状

### 当前传感器架构

```
L4_0_engines/hardware/sensors/
├── sensor/                          ← 传感器采集层
│   ├── base.py                      ← 传感器基类
│   ├── rgb_camera.py                ← RGB 摄像头
│   ├── microphone.py                ← 麦克风
│   ├── touch_sensor.py              ← 触觉传感器
│   ├── imu_sensor.py                ← IMU 运动传感器
│   └── pool/
│       ├── orchestrator.py          ← 统一传感器池（核心）
│       ├── ring_buffer.py           ← 环形缓冲区
│       └── preprocessor.py          ← 预处理器
├── virtual/                         ← 虚拟传感器
│   ├── virtual_screen.py            ← 虚拟屏幕（代码/文档感知）
│   └── virtual_keyboard.py          ← 虚拟键盘输入
└── README.md
```

### 已实现能力

| 能力 | 状态 | 说明 |
|------|:----:|------|
| RGB 摄像头采集 | ✅ 骨架实现 | 需真实硬件或 mock 数据 |
| 麦克风音频采集 | ✅ 骨架实现 | 需真实硬件或 mock 数据 |
| 触觉传感器 | ✅ 骨架实现 | 需真实硬件或 mock 数据 |
| IMU 运动传感器 | ✅ 骨架实现 | 需真实硬件或 mock 数据 |
| 统一传感器池 | ✅ 已实现 | Ring buffer + pub-sub + 时间戳 |
| 预处理管道 | ⚠️ 部分实现 | 有 global_preprocessor，但未接入管道 |
| 数据闭环（采集→学习） | ❌ 缺失 | 传感器数据未进入训练循环 |
| 虚拟屏幕感知 | ⚠️ 骨架 | 有 TODO，未完成 |

### 核心问题

1. **采集到学习的链路断裂**：传感器数据在池子里，但没有进入训练循环
2. **预处理不完整**：`GlobalPreprocessor` 存在，但未与传感器池集成
3. **多模态时间对齐缺失**：不同传感器数据采样率不同，缺少对齐机制
4. **数据质量监控缺失**：不知道传感器数据是否有效、质量如何
5. **回放系统缺失**：没有录制/回放能力，调试困难

---

## 一、传感器接入整体架构

### 五层感知-认知闭环

```
L5 认知学习层（训练循环）
    ↑ 特征流 / 损失信号
L4 预处理层（标准化 + 特征提取）
    ↑ 原始数据 / 时间戳
L3 传感器池层（缓冲 + 对齐 + 分发）
    ↑ 数据流
L2 传感器抽象层（统一接口 + 设备管理）
    ↑ 硬件 I/O
L1 硬件层（摄像头/麦克风/IMU/虚拟传感器）
```

### 完整数据流

```
物理世界
   ↓
传感器硬件（RGB/Mic/IMU/Touch）
   ↓ 原始数据 + 硬件时间戳
传感器驱动层（采样率控制 + 异常检测）
   ↓ 标准化帧
统一传感器池（环形缓冲 + 时间对齐 + 订阅分发）
   ↓ 对齐后的多模态数据
预处理管道层（降噪 + 归一化 + 特征提取）
   ↓ 标准化特征张量
认知矩阵 / 全脑模型
   ↓ 预测误差 / 注意力权重
反馈调节层（传感器调度 + 增益控制）
   ↓ 控制信号
传感器硬件（调节参数）→ 闭环
```

---

## 二、传感器池层深化设计

### 2.1 统一传感器池架构

**核心组件**：

```python
class UnifiedSensorPool:
    """统一传感器池 — 所有传感器数据的入口和分发中心"""

    def __init__(self, config):
        # 传感器注册表
        self.sensors = {}

        # 环形缓冲区（每个传感器一个）
        self.buffers = {
            'rgb': RingBuffer(capacity=300, dtype=np.uint8),     # 10秒 @ 30fps
            'audio': RingBuffer(capacity=16000*10, dtype=np.float32),  # 10秒 @ 16kHz
            'imu': RingBuffer(capacity=1000, dtype=np.float32),  # 10秒 @ 100Hz
            'touch': RingBuffer(capacity=100, dtype=np.float32),
        }

        # 订阅者列表
        self.subscribers = defaultdict(list)

        # 时间同步管理器
        self.time_syncer = TimeSynchronizer()

        # 预处理管道
        self.preprocessing_pipeline = PreprocessingPipeline()

    def subscribe(self, sensor_types, callback, mode='realtime'):
        """订阅传感器数据
        mode: 'realtime'（实时回调）| 'polling'（主动拉取）| 'aligned'（时间对齐后）
        """
        for st in sensor_types:
            self.subscribers[st].append((callback, mode))
```

### 2.2 时间对齐机制

**问题**：不同传感器采样率不同（RGB 30fps, Audio 16kHz, IMU 100Hz）。

**方案**：时间窗口对齐 + 插值重采样。

```python
class TimeSynchronizer:
    """多传感器时间同步器"""

    def get_aligned_snapshot(self, target_time, sensors, window_ms=50):
        """获取指定时间点附近对齐的多模态数据"""
        result = {}
        for sensor_type in sensors:
            # 从环形缓冲区中找到时间窗口内的数据
            window_data = self.buffers[sensor_type].get_time_window(
                target_time - window_ms/2,
                target_time + window_ms/2
            )
            # 插值/重采样到目标时间点
            result[sensor_type] = self._interpolate(window_data, target_time)
        return result

    def _interpolate(self, data_points, target_time):
        """线性插值到目标时间点"""
        # 对于图像：取最近帧
        # 对于音频：重采样
        # 对于 IMU：线性插值
        ...
```

**对齐策略**：

| 传感器对 | 对齐方式 | 精度要求 |
|----------|----------|:--------:|
| RGB ↔ Audio | 最近帧 + 插值 | ±20ms |
| RGB ↔ IMU | 时间戳匹配 | ±10ms |
| Audio ↔ IMU | 重采样 | ±5ms |
| 全部 | 主时钟同步 | 参考系统时钟 |

---

## 三、预处理管道层

### 3.1 管道架构

```
预处理管道 = 传感器特定预处理 → 公共预处理 → 特征提取 → 质量评估
```

```python
class PreprocessingPipeline:
    """多模态预处理管道"""

    def __init__(self, config):
        self.rgb_pipeline = [
            Resize(target_size=(64, 64)),
            ChannelNormalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensor(),
        ]
        self.audio_pipeline = [
            Resample(target_rate=16000),
            MFCC(n_mfcc=13),
            ToTensor(),
        ]
        self.imu_pipeline = [
            Normalize(),
            ToTensor(),
        ]

    def process(self, sensor_data: dict) -> dict:
        """处理原始传感器数据，返回标准化特征"""
        result = {}
        for sensor_type, data in sensor_data.items():
            pipeline = getattr(self, f'{sensor_type}_pipeline')
            for step in pipeline:
                data = step(data)
            result[sensor_type] = data
        return result
```

### 3.2 特征缓存机制

避免重复计算相同输入的特征：

```python
class FeatureCache:
    """特征缓存 — LRU + TTL"""

    def __init__(self, max_size=1000, ttl=5.0):
        self.cache = OrderedDict()
        self.max_size = max_size
        self.ttl = ttl  # 秒

    def get(self, key):
        if key in self.cache:
            value, timestamp = self.cache[key]
            if time.time() - timestamp < self.ttl:
                self.cache.move_to_end(key)
                return value
            else:
                del self.cache[key]
        return None

    def put(self, key, value):
        if len(self.cache) >= self.max_size:
            self.cache.popitem(last=False)
        self.cache[key] = (value, time.time())
```

---

## 四、数据闭环：从感知到学习

### 4.1 闭环架构

```
传感器采集 → 预处理 → 特征池 → 模型推理
    ↑                                    ↓
    │ 误差信号/注意力信号                  ↓ 预测结果
    │                                    ↓
    └──── 反馈调节 ← 损失计算 ← 学习更新 ←┘
```

### 4.2 训练数据注入

**方案**：传感器数据通过 `SensoryDataProvider` 注入训练循环。

```python
class SensoryDataProvider:
    """传感器数据提供者 — 桥接传感器池和训练系统"""

    def __init__(self, sensor_pool, config):
        self.sensor_pool = sensor_pool
        self.config = config
        self.mode = 'realtime'  # 'realtime' | 'replay' | 'synthetic'

    def get_training_batch(self, batch_size=8):
        """获取一批训练数据（对齐的多模态样本）"""
        if self.mode == 'realtime':
            return self._get_realtime_batch(batch_size)
        elif self.mode == 'replay':
            return self._get_replay_batch(batch_size)
        else:
            return self._get_synthetic_batch(batch_size)

    def _get_realtime_batch(self, batch_size):
        """从实时传感器获取批量数据"""
        samples = []
        for _ in range(batch_size):
            # 从传感器池获取一个时间对齐的快照
            snapshot = self.sensor_pool.get_aligned_snapshot(
                target_time=time.time(),
                sensors=['rgb', 'audio', 'imu'],
                window_ms=50
            )
            # 预处理
            processed = self.sensor_pool.preprocessing_pipeline.process(snapshot)
            samples.append(processed)
            # 小延迟，模拟时间序列
            time.sleep(0.033)  # ~30fps
        return self._collate(samples)
```

### 4.3 多模态学习目标

传感器数据驱动的学习信号：

| 学习信号 | 来源 | 目标 |
|----------|------|------|
| 视觉预测误差 | 下一帧预测 vs 实际帧 | 学习视觉世界模型 |
| 音频预测误差 | 下一时刻音频预测 | 学习听觉世界模型 |
| 多模态一致性 | 视觉特征 vs 音频特征对齐 | 学习跨模态关联 |
| 新奇性检测 | 传感器输入的意外程度 | 驱动注意力和探索 |
| 预测误差最小化 | 所有模态的综合预测误差 | 通用学习信号 |

---

## 五、传感器质量监控与健康度

### 5.1 质量指标体系

```python
class SensorQualityMonitor:
    """传感器质量监控"""

    def compute_quality_metrics(self, sensor_type, data):
        """计算数据质量指标"""
        if sensor_type == 'rgb':
            return {
                'brightness': np.mean(data),
                'contrast': np.std(data),
                'blur': self._compute_blur_score(data),
                'overall': self._overall_score(...)
            }
        elif sensor_type == 'audio':
            return {
                'snr': self._compute_snr(data),
                'clipping': self._detect_clipping(data),
                'overall': ...
            }
        # ...
```

### 5.2 异常检测

| 异常类型 | 检测方法 | 应对策略 |
|----------|----------|----------|
| 传感器掉线 | 心跳检测 + 超时 | 标记为不可用，使用默认值/上一帧 |
| 数据异常（全黑/全白） | 均值/方差阈值 | 丢弃，使用历史数据填充 |
| 运动模糊 | 拉普拉斯方差 | 标记低质量，降低权重 |
| 音频削波 | 峰值检测 | 标记失真，降低权重 |
| 传感器漂移 | 与历史基线比较 | 校准 + 补偿 |

---

## 六、回放与数据录制系统

### 6.1 数据录制

```python
class SensorRecorder:
    """传感器数据录制器"""

    def __init__(self, output_dir, sensors_to_record):
        self.output_dir = output_dir
        self.sensors = sensors_to_record
        self.recording = False
        self.writers = {}

    def start_recording(self):
        self.recording = True
        for sensor in self.sensors:
            self.writers[sensor] = self._create_writer(sensor)
        # 订阅所有传感器
        for sensor in self.sensors:
            self.sensor_pool.subscribe([sensor], self._on_data)

    def _on_data(self, sensor_type, data, timestamp):
        if self.recording:
            self.writers[sensor_type].write(data, timestamp)
```

### 6.2 数据回放

```python
class SensorReplay:
    """传感器数据回放器"""

    def __init__(self, recording_path, speed=1.0):
        self.recording = self._load_recording(recording_path)
        self.speed = speed
        self.current_time = 0.0

    def get_next_frame(self):
        """按时间顺序回放下一帧"""
        # 根据回放速度推进时间
        # 找到所有当前时间点的传感器数据
        # 返回对齐的数据
        ...

    def seek(self, time_seconds):
        """跳转到指定时间点"""
        self.current_time = time_seconds
```

### 6.3 录制数据格式

```
recordings/
└── 2026-07-17_15-30-00/
    ├── metadata.json          ← 录制元数据（时长、传感器列表、采样率等）
    ├── rgb.mp4                ← RGB 视频（H.264）
    ├── audio.wav              ← 音频（PCM 16-bit）
    ├── imu.csv                ← IMU 数据（CSV）
    ├── touch.npy              ← 触觉数据（numpy）
    └── timestamps/
        ├── rgb_timestamps.npy ← RGB 帧时间戳
        ├── audio_timestamps.npy
        └── ...
```

---

## 七、虚拟传感器系统

### 7.1 虚拟屏幕感知

**功能**：感知系统自身的代码、文档、运行状态，实现"自感知"。

```python
class VirtualScreenSensor:
    """虚拟屏幕传感器 — 感知系统自身的代码和状态"""

    def __init__(self, config):
        self.monitored_paths = config['monitored_paths']
        self.file_watcher = FileWatcher()

    def capture(self) -> VirtualScreenFrame:
        """捕获当前系统状态"""
        return {
            'open_files': self._get_open_files(),
            'code_diffs': self._get_recent_changes(),
            'runtime_state': self._get_runtime_state(),
            'error_logs': self._get_recent_errors(),
            'timestamp': time.time(),
        }
```

### 7.2 虚拟输入传感器

- 虚拟键盘：感知用户输入
- 虚拟鼠标：感知交互行为
- 系统状态传感器：内存、CPU、网络等

---

## 八、实施路线图

### 第一阶段：基础闭环（P0，1-2天）

| 任务 | 预估时间 | 验收标准 |
|------|:--------:|----------|
| 传感器池与预处理管道集成 | 0.5d | 传感器数据经过预处理后可订阅 |
| 时间对齐机制实现 | 0.3d | RGB + Audio + IMU 可时间对齐 |
| SensoryDataProvider 实现 | 0.5d | 训练循环可以从传感器获取数据 |
| 合成数据模式（mock） | 0.3d | 无硬件时也能跑通闭环 |

**阶段目标**：打通 **传感器采集 → 预处理 → 训练学习** 的完整链路

### 第二阶段：质量与工具（P1，2-3天）

| 任务 | 预估时间 | 验收标准 |
|------|:--------:|----------|
| 传感器质量监控 | 0.5d | 能检测并标记异常数据 |
| 数据录制系统 | 0.5d | 可录制多模态传感器数据到文件 |
| 数据回放系统 | 0.5d | 可回放录制数据，支持调试 |
| 特征缓存优化 | 0.3d | 重复数据跳过预处理，命中缓存 |

**阶段目标**：建立完善的工具链，支持调试和质量保证

### 第三阶段：闭环深化（P2，3-5天）

| 任务 | 预估时间 | 验收标准 |
|------|:--------:|----------|
| 虚拟屏幕传感器 | 1.0d | 系统能"看到"自己的代码和状态 |
| 预测误差反馈 | 1.0d | 预测误差可以调节传感器注意力 |
| 多模态一致性学习 | 1.0d | 跨模态关联学习生效 |
| 传感器调度优化 | 0.5d | 动态调整采样率，节省资源 |

**阶段目标**：实现真正的感知-认知闭环，系统从经验中学习

---

## 九、风险与应对

| 风险 | 概率 | 影响 | 应对措施 |
|------|:----:|:----:|----------|
| 硬件延迟不稳定 | 高 | 中 | 引入缓冲 + 时间戳补偿 |
| 传感器数据质量差 | 中 | 高 | 质量监控 + 异常检测 + 降级 |
| 实时性能不足 | 中 | 中 | 预处理异步化 + 特征缓存 |
| 多模态对齐困难 | 中 | 中 | 时间窗口插值 + 主时钟同步 |
| 数据存储爆炸 | 高 | 低 | 循环录制 + 自动过期 + 压缩 |

---

## 十、测试与验证

### 10.1 传感器单元测试

```python
class TestSensorPool:
    """传感器池测试"""

    def test_ring_buffer_basic(self):
        """环形缓冲区基本功能"""

    def test_time_alignment(self):
        """多传感器时间对齐"""

    def test_subscribe_callback(self):
        """订阅回调机制"""

    def test_quality_monitoring(self):
        """数据质量监控"""
```

### 10.2 端到端闭环测试

```python
class TestPerceptionCognitionLoop:
    """感知-认知闭环测试"""

    def test_sensor_to_training(self):
        """传感器数据进入训练循环"""

    def test_replay_mode(self):
        """回放模式正常工作"""

    def test_quality_degradation(self):
        """低质量数据被正确处理"""
```

---

> **下一步行动**：先完成第一阶段（基础闭环），用合成数据跑通传感器→预处理→训练的完整链路，再逐步接入真实硬件。
