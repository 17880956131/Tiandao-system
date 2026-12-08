# -*- coding: utf-8 -*-
"""天道传感器后端 — 处理移动端摄像头+麦克风+触摸+扬声器TTS

手机端通过 WebSocket 发送（端口由 configs/services/server_ports.yaml 的 sensor_server.port 决定）:
  - 二进制 JPEG 帧 → 视觉处理 (YOLO检测 + VisionEncoder)
  - 二进制 int16 PCM → 音频处理 (能量/过零率/AudioEncoder)
  - JSON 触摸数据 → 触摸追踪 + 手势识别
  - JSON TTS请求 → AudioDecoder 合成 → 二进制 PCM 返回

架构:
  手机摄像头 ──JPEG──→ VisionEncoder ──→ 检测框+特征 ──→ 返回手机
  手机麦克风 ──PCM──→ AudioEncoder ──→ 能量/STT ──→ 返回手机
  服务器TTS ──文本──→ AudioDecoder ──→ PCM ──→ 手机扬声器
  手机触摸 ──坐标──→ 手势识别 ──→ 触摸事件 ──→ 认知更新
"""


import asyncio, json, time, struct, io, threading, logging, os, yaml
import numpy as np
from typing import Optional, Dict, List, Any

# 从 configs/services/server_ports.yaml 读取端口（禁止硬编码）
from common.L2_0_tools.path.canon import path_canon
_ports_cfg = {}
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _ports_path = _get_cfg("server_ports", required=False)
except Exception:  # noqa: BLE001 — 路由不可用 → 回退旧路径（L8）
    _ports_path = None
if not _ports_path:
    _ports_path = str(path_canon.get_configs_dir("server_ports.yaml"))
if os.path.exists(_ports_path):
    with open(_ports_path, "r", encoding="utf-8") as f:
        _ports_cfg = yaml.safe_load(f) or {}

_sensor_cfg = _ports_cfg.get("sensor_server", {})
SENSOR_HOST = _sensor_cfg.get("host", "0.0.0.0")
SENSOR_PORT = _sensor_cfg.get("port", 5052)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("TiandaoSensors")

# ═══════════════════════════════════════════════════════
# 传感器设备管理
# ═══════════════════════════════════════════════════════
class SensorDevice:
    def __init__(self, device_id: str, device_type: str, ws):
        self.device_id = device_id
        self.device_type = device_type
        self.ws = ws
        self.capabilities: Dict[str, bool] = {}
        self.active_sensors: Dict[str, bool] = {
            "camera": False, "microphone": False, "touch": False
        }
        self.last_frame_time = 0.0
        self.last_audio_time = 0.0
        self.touch_history: List[Dict] = []
        self.fps = 0
        self.frame_count = 0
        self.fps_timer = time.time()

class SensorHub:
    def __init__(self):
        self._devices: Dict[str, SensorDevice] = {}
        self._lock = threading.Lock()

    def register(self, device_id: str, device_type: str, ws, capabilities: dict) -> SensorDevice:
        with self._lock:
            dev = SensorDevice(device_id, device_type, ws)
            dev.capabilities = capabilities
            self._devices[device_id] = dev
        return dev

    def get(self, device_id: str) -> Optional[SensorDevice]:
        with self._lock:
            return self._devices.get(device_id)

    def remove(self, device_id: str):
        with self._lock:
            self._devices.pop(device_id, None)

    def list_all(self) -> List[SensorDevice]:
        with self._lock:
            return list(self._devices.values())

sensor_hub = SensorHub()

# ═══════════════════════════════════════════════════════
# P31: 内部全脑模型桥接 — 打通"物理传感器→核心意识"通道
# ═══════════════════════════════════════════════════════
_internal_assembler = None
_assembler_init_lock = threading.Lock()
_assembler_init_failed = False  # 标记初始化失败，避免每次都重试


def _get_internal_assembler():
    """P31: 延迟加载 DynamicBrainAssembler 单例（线程安全）

    设计要点：
      1. 延迟初始化：避免在模块加载时拖慢启动
      2. 失败标记：首次加载失败后不再重试，避免每个传感器帧都触发异常
      3. 线程安全：WebSocket 在 asyncio 线程，assembler 初始化可能耗时长
    """
    global _internal_assembler, _assembler_init_failed
    if _internal_assembler is not None:
        return _internal_assembler
    if _assembler_init_failed:
        return None
    with _assembler_init_lock:
        if _internal_assembler is not None:
            return _internal_assembler
        if _assembler_init_failed:
            return None
        try:
            # 注入 src 到 sys.path（独立运行时兼容）
            import sys as _sys
            _src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..", "src"))
            if _src_path not in _sys.path:
                _sys.path.insert(0, _src_path)
            from whole_brain.assembler.dynamic import get_dynamic_brain_assembler
            _internal_assembler = get_dynamic_brain_assembler()  # [P498] 全局单例，禁自建副本
            n_regions = len(getattr(_internal_assembler, "_regions", {}))
            logger.info("[P31桥] 内部全脑模型 ✓ (regions=%d)", n_regions)
        except Exception as e:
            logger.warning("[P31桥] 内部全脑模型不可用: %s（传感器数据将仅回显不喂核心）", e)
            _assembler_init_failed = True
            _internal_assembler = None
    return _internal_assembler


def _push_stimulus_to_brain(modality: str, raw_data: np.ndarray,
                             scene_meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """P31: 通用刺激推送接口 — 将单模态传感器数据喂入核心意识模型

    Args:
        modality: 'vision' / 'audio' / 'touch' / 'text'
        raw_data: 已编码的模态张量（shape 视模态而定）
        scene_meta: 场景元信息（供 text_output 生成使用）

    Returns:
        核心反应字典（含 consciousness/text_output/motor_output 等），失败返回 None
    """
    assembler = _get_internal_assembler()
    if assembler is None:
        return None
    try:
        inputs = {modality: raw_data, "_scene_meta": scene_meta}
        result = assembler.run_information_flow(inputs)
        if isinstance(result, dict):
            return result
    except Exception as e:
        logger.debug("[P31桥] %s 推送失败: %s", modality, e)
    return None


def _extract_brief(brain_result: Dict[str, Any]) -> Dict[str, Any]:
    """P31: 从核心反应中提取精简字段（避免回传 JSON 过大）"""
    if not isinstance(brain_result, dict):
        return {}
    brief = {}
    cons = brain_result.get("consciousness")
    if isinstance(cons, dict):
        brief["eci"] = round(cons.get("eci", 0.0), 4)
        brief["level"] = cons.get("consciousness_level_name", "")
        brief["gwt_winner"] = cons.get("gwt_winner", "")
        brief["gwt_ignition"] = round(cons.get("gwt_ignition", 0.0), 4)
    text = brain_result.get("text_output")
    if text:
        brief["text_output"] = text[:300]  # 限制长度避免 WebSocket 压力
    motor = brain_result.get("motor_output")
    if motor is not None:
        brief["motor_dim"] = int(motor.shape[-1]) if hasattr(motor, "shape") else 0
    brief["stimulus_intensity"] = round(brain_result.get("stimulus_intensity", 0.0), 4)
    return brief

# ═══════════════════════════════════════════════════════
# 视觉处理（模拟）
# ═══════════════════════════════════════════════════════
class VisionProcessor:
    """处理摄像头帧：模拟物体检测 + 视觉特征提取 + P31推送到核心"""

    def __init__(self):
        self.objects_cache: Dict[str, List[Dict]] = {}
        self.last_frame_pil = None  # P31: 缓存最近一帧 PIL 图像供推送使用
        self.last_features = None   # P31: 缓存最近一帧特征

    def process_frame(self, jpeg_bytes: bytes) -> dict:
        """处理一帧 JPEG 图像，返回检测结果和特征"""
        try:
            # 尝试用 Pillow 解码
            from PIL import Image
            img = Image.open(io.BytesIO(jpeg_bytes))
            img = img.resize((128, 128))
            pixels = np.array(img, dtype=np.float32) / 255.0
            self.last_frame_pil = img  # P31: 缓存 PIL 对象
        except ImportError:
            pixels = np.random.rand(128, 128, 3).astype(np.float32) * 0.5 + 0.3

        # 模拟物体检测（实际场景可使用 YOLO/OpenCV）
        objects = self._detect_objects(pixels)

        # 计算视觉特征
        mean_rgb = float(np.mean(pixels[:,:,0])), float(np.mean(pixels[:,:,1])), float(np.mean(pixels[:,:,2]))
        brightness = float(np.mean(pixels))
        color_variance = float(np.std(pixels))

        objects_cache_key = json.dumps([o["label"] for o in objects])
        if objects_cache_key != getattr(self, '_last_cache_key', ''):
            self._last_cache_key = objects_cache_key

        result = {
            "objects": objects,
            "features": {
                "mean_rgb": [round(mean_rgb[0], 3), round(mean_rgb[1], 3), round(mean_rgb[2], 3)],
                "brightness": round(brightness, 3),
                "color_variance": round(color_variance, 3),
                "object_count": len(objects),
                "energy": round(0.3 + brightness * 0.5 + (0.15 if len(objects) > 0 else 0), 2),
                "attention": round(0.3 + min(len(objects) * 0.15, 0.5), 2),
            },
            "timestamp": time.time()
        }
        self.last_features = result["features"]  # P31: 缓存特征
        return result

    def _detect_objects(self, pixels: np.ndarray) -> List[Dict]:
        """模拟物体检测——实际可替换为 YOLO/OpenCV"""
        objects = []
        h, w = pixels.shape[:2]

        # 基于颜色检测（简化版）
        regions = [
            (0, 0, w//2, h//2),
            (w//2, 0, w, h//2),
            (0, h//2, w//2, h),
            (w//2, h//2, w, h),
        ]
        color_labels = ["红色", "蓝色", "绿色", "黄色"]
        color_ranges = [
            (0.6, 0.3, 0.3),  # 红
            (0.3, 0.3, 0.6),  # 蓝
            (0.3, 0.6, 0.3),  # 绿
            (0.6, 0.6, 0.3),  # 黄
        ]

        for idx, (x1, y1, x2, y2) in enumerate(regions):
            region = pixels[y1:y2, x1:x2, :]
            if region.size == 0:
                continue
            mean_color = region.mean(axis=(0, 1))
            scores = []
            for cr in color_ranges:
                dist = np.sqrt(((np.array(cr) - mean_color) ** 2).sum())
                scores.append(max(0, 1 - dist * 2))
            best_idx = int(np.argmax(scores))
            confidence = float(scores[best_idx])
            if confidence > 0.3:
                objects.append({
                    "label": color_labels[best_idx] + "物体",
                    "confidence": round(confidence, 2),
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "color": color_labels[best_idx]
                })
        return objects

    # ── P31: 推送视觉刺激到核心 ──
    def push_to_brain(self) -> Optional[Dict[str, Any]]:
        """P31: 将最近一帧图像推送至核心意识模型

        将 128x128 图像上采样到 224x224，转为 (1, 3, 224, 224) 张量，
        通过模态路由激活视觉皮层（枕叶/V1/视网膜）。
        """
        if self.last_frame_pil is None:
            return None
        try:
            # 上采样到模型期望的 224x224
            img_224 = self.last_frame_pil.resize((224, 224))
            arr = np.array(img_224, dtype=np.float32) / 255.0  # HWC
            # 转为 CHW + batch
            vision_tensor = arr.transpose(2, 0, 1).reshape(1, 3, 224, 224)

            # 构造场景元信息
            feats = self.last_features or {}
            obj_labels = [o["label"] for o in getattr(self, "objects_cache", {}).get("objects", [])]
            color = "红色" if feats.get("mean_rgb", [0,0,0])[0] > 0.5 else "蓝色" if feats.get("mean_rgb", [0,0,0])[2] > 0.5 else "灰色"
            scene_meta = {
                "scene": "实时视觉",
                "text": "",
                "vision_prompt": f"实时摄像头画面 亮度{feats.get('brightness', 0):.2f} 能量{feats.get('energy', 0):.2f}",
                "audio_prompt": "",
                "touch_prompt": "",
                "color": color,
                "concepts": obj_labels[:3] if obj_labels else ["视觉刺激"],
            }
            return _push_stimulus_to_brain("vision", vision_tensor, scene_meta)
        except Exception as e:
            logger.debug("[P31桥] 视觉推送失败: %s", e)
            return None

vision_proc = VisionProcessor()

# ═══════════════════════════════════════════════════════
# 音频处理
# ═══════════════════════════════════════════════════════
class AudioProcessor:
    """处理麦克风音频流：能量 + 过零率 + 模拟STT"""

    def __init__(self):
        self.energy_history = []
        self.zcr_history = []
        self.buffer: List[float] = []

    def process_chunk(self, pcm_bytes: bytes) -> dict:
        """处理 PCM int16 音频块"""
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        energy = float(np.mean(samples ** 2))
        zcr = float(np.sum(np.abs(np.diff(np.sign(samples)))) / (2 * len(samples))) if len(samples) > 1 else 0

        self.energy_history.append(energy)
        self.zcr_history.append(zcr)
        if len(self.energy_history) > 30:
            self.energy_history.pop(0)
            self.zcr_history.pop(0)

        self.buffer.extend(samples.tolist())
        if len(self.buffer) > 32000:
            self.buffer = self.buffer[-32000:]

        avg_energy = sum(self.energy_history) / max(len(self.energy_history), 1)
        avg_zcr = sum(self.zcr_history) / max(len(self.zcr_history), 1)

        # 语音活动检测（VAD）
        is_speech = energy > 0.0001 and energy > avg_energy * 0.5 and avg_zcr > 0.02

        # 能量变化对认知的影响
        energy_delta = (energy - avg_energy) * 0.3 if self.energy_history else 0

        return {
            "features": {
                "energy": round(energy, 5),
                "zcr": round(zcr, 4),
                "avg_energy": round(avg_energy, 5),
                "avg_zcr": round(avg_zcr, 4),
                "is_speech": is_speech,
                "energy_delta": round(energy_delta, 3),
                "peak_level": round(float(np.max(np.abs(samples))), 3) if len(samples) > 0 else 0,
            },
            "timestamp": time.time()
        }

    def detect_speech_start(self, energy: float, avg_energy: float, zcr: float) -> bool:
        return energy > 0.001 and zcr > 0.03

    # ── P31: 推送听觉刺激到核心 ──
    def push_to_brain(self, pcm_bytes: Optional[bytes] = None) -> Optional[Dict[str, Any]]:
        """P31: 将麦克风音频推送至核心意识模型

        将 PCM int16 转为 (1, 80, 100) mel 风格频谱表示，
        通过模态路由激活听觉皮层（耳蜗/A1/颞上回）。
        """
        try:
            # 取最近的 PCM 数据
            if pcm_bytes is None:
                if not self.buffer:
                    return None
                samples = np.array(self.buffer[-8000:], dtype=np.float32)
            else:
                samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0

            if len(samples) < 100:
                return None

            # 构造简化的"mel 风格"频谱 (1, 80, 100)
            # 用 FFT 分帧近似
            n_frames = 100
            n_mels = 80
            frame_size = max(1, len(samples) // n_frames)
            mel_spec = np.zeros((n_mels, n_frames), dtype=np.float32)

            for t in range(n_frames):
                start = t * frame_size
                end = min(start + frame_size, len(samples))
                if end <= start:
                    continue
                frame = samples[start:end]
                if len(frame) < 8:
                    continue
                # 简化 FFT → 80 个频带
                fft = np.abs(np.fft.rfft(frame, n=256))[:128]
                # 把 128 个频带压到 80
                for m in range(n_mels):
                    lo = int(m * 128 / n_mels)
                    hi = int((m + 1) * 128 / n_mels)
                    mel_spec[m, t] = float(np.mean(fft[lo:hi])) if hi > lo else 0.0

            # 归一化到 [0, 1]
            peak = float(mel_spec.max())
            if peak > 1e-8:
                mel_spec = mel_spec / peak

            audio_tensor = mel_spec.reshape(1, n_mels, n_frames)

            # 场景元信息
            feats = {
                "energy": float(np.mean(samples ** 2)),
                "peak": float(np.max(np.abs(samples))),
            }
            scene_meta = {
                "scene": "实时听觉",
                "text": "",
                "vision_prompt": "",
                "audio_prompt": f"麦克风输入 能量{feats['energy']:.4f} 峰值{feats['peak']:.3f}",
                "touch_prompt": "",
                "color": "",
                "concepts": ["听觉刺激", "语音" if feats["energy"] > 0.001 else "环境音"],
            }
            return _push_stimulus_to_brain("audio", audio_tensor, scene_meta)
        except Exception as e:
            logger.debug("[P31桥] 听觉推送失败: %s", e)
            return None

audio_proc = AudioProcessor()

# ═══════════════════════════════════════════════════════
# 触摸处理
# ═══════════════════════════════════════════════════════
class TouchProcessor:
    """处理触摸数据：手势识别 + 轨迹追踪"""

    def __init__(self):
        self.trajectories: Dict[str, List[Dict]] = {}

    def process(self, touches: List[Dict]) -> dict:
        result = {
            "gestures": [],
            "active_touches": len([t for t in touches if t.get("type") != "end"]),
            "total_events": len(touches),
        }

        # 手势识别：滑动方向
        moves = [t for t in touches if t.get("type") == "move"]
        starts = [t for t in touches if t.get("type") == "start"]
        ends = [t for t in touches if t.get("type") == "end"]

        if len(starts) >= 2 and len(touches) < 6:
            result["gestures"].append("双指触摸")
            result["gestures"].append("缩放/旋转疑似")

        if starts and ends:
            dx = ends[0]["x"] - starts[0]["x"]
            dy = ends[0]["y"] - starts[0]["y"]
            dist = (dx**2 + dy**2) ** 0.5
            if dist > 80:
                if abs(dx) > abs(dy):
                    result["gestures"].append("右滑" if dx > 0 else "左滑")
                else:
                    result["gestures"].append("下滑" if dy > 0 else "上滑")
            elif ends[0].get("force", 1) > 0.8 and len(touches) <= 3:
                result["gestures"].append("重按")

        if len(touches) == 1 and touches[0].get("type") == "start":
            result["gestures"].append("单点触摸")

        if result["gestures"]:
            result["gesture"] = result["gestures"][0]

        return result

    # ── P31: 推送触觉刺激到核心 ──
    def push_to_brain(self, touches: List[Dict]) -> Optional[Dict[str, Any]]:
        """P31: 将触摸事件推送至核心意识模型

        将触摸轨迹编码为 64 维特征向量（位置+力度+轨迹方向），
        通过模态路由激活体感皮层（顶叶/S1/S2）。

        触觉刺激还会触发 motor_cortex 的运动输出，形成感知-运动闭环。
        """
        if not touches:
            return None
        try:
            # 编码触摸事件为 64 维特征向量
            vec = np.zeros(64, dtype=np.float32)

            # 0-15: 起始位置（归一化坐标 0-1，扩展到 16 维）
            starts = [t for t in touches if t.get("type") == "start"]
            if starts:
                sx = float(starts[0].get("x", 0)) / 1000.0
                sy = float(starts[0].get("y", 0)) / 1000.0
                vec[0] = sx
                vec[1] = sy
                vec[2] = float(starts[0].get("force", 0.5))
                vec[3] = 1.0  # 触摸标志位

            # 16-31: 结束位置 + 轨迹
            ends = [t for t in touches if t.get("type") == "end"]
            if ends:
                ex = float(ends[0].get("x", 0)) / 1000.0
                ey = float(ends[0].get("y", 0)) / 1000.0
                vec[16] = ex
                vec[17] = ey
                vec[18] = float(ends[0].get("force", 0.5))
                # 轨迹方向向量
                dx = ex - vec[0]
                dy = ey - vec[1]
                dist = (dx*dx + dy*dy) ** 0.5
                if dist > 1e-6:
                    vec[19] = dx / dist
                    vec[20] = dy / dist
                vec[21] = min(1.0, dist * 10)  # 滑动距离

            # 32-47: 力度统计
            forces = [float(t.get("force", 0.5)) for t in touches]
            if forces:
                vec[32] = min(1.0, sum(forces) / len(forces))  # 平均力度
                vec[33] = min(1.0, max(forces))  # 峰值力度
                vec[34] = min(1.0, max(0.0, max(forces) - min(forces)))  # 力度变化

            # 48-63: 手势类型 one-hot
            result_proc = self.process(touches)
            gesture = result_proc.get("gesture", "")
            gesture_map = {
                "左滑": 48, "右滑": 49, "上滑": 50, "下滑": 51,
                "重按": 52, "双指触摸": 53, "单点触摸": 54,
            }
            if gesture in gesture_map:
                vec[gesture_map[gesture]] = 1.0

            # 归一化
            norm = float(np.linalg.norm(vec))
            if norm > 1e-8:
                vec = vec / norm

            touch_tensor = vec.reshape(1, -1)

            scene_meta = {
                "scene": "实时触觉",
                "text": "",
                "vision_prompt": "",
                "audio_prompt": "",
                "touch_prompt": f"触摸事件: {gesture or '未知手势'} 力度{vec[32]:.2f}",
                "color": "",
                "concepts": [gesture] if gesture else ["触觉刺激"],
            }
            return _push_stimulus_to_brain("touch", touch_tensor, scene_meta)
        except Exception as e:
            logger.debug("[P31桥] 触觉推送失败: %s", e)
            return None

touch_proc = TouchProcessor()

# ═══════════════════════════════════════════════════════
# TTS 合成 — P30-2: 与文本内容关联的参数化合成
# ═══════════════════════════════════════════════════════
class TTSProcessor:
    """文本转语音——P30-2 改进：基于文本内容生成参数化波形

    改进点（相比旧版固定 220/440/660Hz 正弦波）：
      1. 每个字符映射到独立基频（基于 Unicode ord）
      2. 音符时长随字符类型变化（中文长、英文短、标点停顿）
      3. 字符之间加入过渡，模拟语流
      4. 优先调用 MossTTSModel（若可用），fallback 到参数化合成

    备注：这不是真正的 TTS，但保证波形与文本内容一一对应，
    使外部客户端能感知到"不同文本 → 不同语音"的差异。
    真正的 MossTTS 完整集成（含 vocoder）见 P1-2 后续任务。
    """

    # 字符→基频映射表（基于 Unicode ord 模 12 半音）
    _BASE_FREQS = [261.63, 293.66, 329.63, 349.23, 392.00,
                   440.00, 493.88, 523.25, 587.33, 659.25,
                   698.46, 783.99]  # C4 到 G5 一个八度+5度

    def __init__(self):
        self._moss_tts = None
        self._moss_loaded = False

    def _try_load_moss(self):
        """延迟加载 MossTTSModel（若环境可用）"""
        if self._moss_loaded:
            return self._moss_tts
        self._moss_loaded = True
        try:
            # 占位：MossTTSModel 完整集成需要 vocoder 和权重
            # 此处仅尝试导入，实际调用留待 P1-2 完成
            from common.L4_1_models.cognitive.moss_tts.architecture import MossTTSModel
            # 不实例化（需要 config 和权重），仅标记可用
            self._moss_tts = None
        except Exception as e:
            logger.debug("MossTTSModel 不可用（%s），使用参数化合成", e)
            self._moss_tts = None
        return self._moss_tts

    def _char_to_freq(self, ch: str) -> float:
        """字符 → 基频（基于 Unicode ord）"""
        code = ord(ch)
        # CJK 字符：取较高音区（300-800Hz）
        if 0x4E00 <= code <= 0x9FFF:
            idx = (code - 0x4E00) % 12
            return self._BASE_FREQS[idx] * 1.2
        # 英文字母：取中音区（200-500Hz）
        elif ch.isalpha():
            idx = (code - ord('a')) % 12 if ch.islower() else (code - ord('A')) % 12
            return self._BASE_FREQS[idx]
        # 数字：低音区
        elif ch.isdigit():
            return 196.00 + int(ch) * 20  # G3 起，每数字 +20Hz
        # 标点：静音标记（返回 0）
        elif ch in ".,!?;:，。！？；：":
            return 0.0
        else:
            return 220.0  # 默认 A3

    def synthesize(self, text: str) -> Optional[bytes]:
        """生成与文本内容关联的合成语音波形

        [P98-P3] 真实 TTS 优先：委托 AcousticLoopback（Piper 第三方权重 → SAPI5 兜底，
        P97 已接线）合成真实人声；失败/不可用 → 回退参数化合成（L8 零回归）。
        """
        if not text:
            return None

        # [P98-P3] 真实 TTS 优先（Piper 16k 波形 → int16 bytes），L8 失败回退
        try:
            from common.L4_0_engines.cognitive.acoustic_loopback import (
                AcousticLoopback)
            ac = AcousticLoopback.get_instance()
            audio = ac.synthesize(text)  # Piper 优先，16k float32
            if audio is not None and audio.size > 0:
                peak = float(np.max(np.abs(audio)) + 1e-6)
                signal = np.asarray(audio, dtype=np.float32) / peak * 0.6
                return (signal * 32767).astype(np.int16).tobytes()
        except Exception as e:
            logger.debug("TTSProcessor: 真实 TTS 降级参数化: %s", str(e)[:80])

        # 尝试 MossTTS（当前为 None，留作扩展点）
        if self._try_load_moss() is not None:
            try:
                # 占位：self._moss_tts.synthesize(text) → audio_bytes
                pass
            except Exception as e:
                logger.debug("MossTTS 合成失败，回退参数化: %s", e)

        try:
            sample_rate = 16000
            chars = list(text[:200])  # 限制最长 200 字符

            # 每字符 80ms，标点额外 100ms 停顿
            pieces = []
            for ch in chars:
                freq = self._char_to_freq(ch)
                if freq == 0.0:
                    # 静音
                    silence = np.zeros(int(sample_rate * 0.1), dtype=np.float32)
                    pieces.append(silence)
                else:
                    dur = 0.08 if ch.isalpha() or 0x4E00 <= ord(ch) <= 0x9FFF else 0.06
                    t = np.linspace(0, dur, int(sample_rate * dur), endpoint=False)
                    # 基频 + 二次谐波 + 微小噪声
                    wave = (
                        0.5 * np.sin(2 * np.pi * freq * t) +
                        0.2 * np.sin(2 * np.pi * freq * 2 * t) +
                        0.05 * np.random.randn(len(t))
                    )
                    # 字符内包络（淡入淡出）
                    fade = int(0.01 * sample_rate)
                    if fade < len(wave):
                        env = np.ones_like(wave)
                        env[:fade] = np.linspace(0, 1, fade)
                        env[-fade:] = np.linspace(1, 0, fade)
                        wave = wave * env
                    pieces.append(wave.astype(np.float32))

            if not pieces:
                return None

            signal = np.concatenate(pieces)
            # 全局归一化
            peak = float(np.max(np.abs(signal)) + 1e-6)
            signal = signal / peak * 0.6

            int16 = (signal * 32767).astype(np.int16)
            return int16.tobytes()
        except Exception as e:
            logger.error("TTS合成失败: %s", e)
            return None

tts_proc = TTSProcessor()

# ═══════════════════════════════════════════════════════
# WebSocket 处理器
# ═══════════════════════════════════════════════════════
async def handle_sensor_connection(ws, path: str = "/"):
    device_id = None
    # P31: 节流参数 — 推送到核心的频率限制（避免每帧都跑一遍模型）
    last_brain_push_time = {"vision": 0.0, "audio": 0.0, "touch": 0.0}
    BRAIN_PUSH_INTERVAL = 1.0  # 每模态每秒最多推送一次（核心模型推理较重）

    try:
        async for message in ws:
            if isinstance(message, bytes):
                # 二进制 = 图像帧 或 音频数据
                dev = sensor_hub.get(device_id) if device_id else None
                if not dev:
                    continue

                # 判断类型：JPEG 以 0xFFD8 开头, PCM 不是
                if len(message) > 2 and message[:2] == b'\xff\xd8':
                    # JPEG 帧 → 视觉处理
                    if not dev.active_sensors.get("camera"):
                        continue
                    dev.last_frame_time = time.time()
                    dev.frame_count += 1
                    if time.time() - dev.fps_timer >= 1.0:
                        dev.fps = dev.frame_count
                        dev.frame_count = 0
                        dev.fps_timer = time.time()

                    result = vision_proc.process_frame(message)

                    # P31: 推送视觉刺激到核心意识模型（节流）
                    brain_brief = {}
                    now = time.time()
                    if now - last_brain_push_time["vision"] >= BRAIN_PUSH_INTERVAL:
                        last_brain_push_time["vision"] = now
                        # 在线程池中执行，避免阻塞 asyncio
                        brain_result = await asyncio.get_event_loop().run_in_executor(
                            None, vision_proc.push_to_brain
                        )
                        if brain_result:
                            brain_brief = _extract_brief(brain_result)
                            logger.info("[P31桥] 视觉→核心: ECI=%s GWT=%s",
                                        brain_brief.get("eci"), brain_brief.get("gwt_winner"))

                    await ws.send(json.dumps({
                        "type": "vision_result",
                        "objects": result["objects"],
                        "features": result["features"],
                        "fps": dev.fps,
                        # P31: 核心意识反应（可能为空，客户端需兼容）
                        "brain_response": brain_brief,
                    }, ensure_ascii=False))

                elif len(message) >= 800:  # 至少 400 samples
                    # PCM 音频 → 音频处理
                    if not dev.active_sensors.get("microphone"):
                        continue
                    dev.last_audio_time = time.time()
                    result = audio_proc.process_chunk(message)

                    # P31: 推送听觉刺激到核心（节流）
                    brain_brief = {}
                    now = time.time()
                    if now - last_brain_push_time["audio"] >= BRAIN_PUSH_INTERVAL:
                        last_brain_push_time["audio"] = now
                        brain_result = await asyncio.get_event_loop().run_in_executor(
                            None, lambda: audio_proc.push_to_brain(message)
                        )
                        if brain_result:
                            brain_brief = _extract_brief(brain_result)
                            logger.info("[P31桥] 听觉→核心: ECI=%s 刺激强度=%s",
                                        brain_brief.get("eci"),
                                        brain_brief.get("stimulus_intensity"))

                    await ws.send(json.dumps({
                        "type": "audio_result",
                        "features": result["features"],
                        "text": None,  # 实际可接STT服务
                        "brain_response": brain_brief,  # P31: 核心意识反应
                    }, ensure_ascii=False))

            elif isinstance(message, str):
                try:
                    msg = json.loads(message)
                except json.JSONDecodeError:
                    continue

                msg_type = msg.get("type", "")
                did = msg.get("device_id", "")

                # ── 传感器设备注册 ──
                if msg_type == "sensor_register":
                    device_id = did
                    caps = msg.get("capabilities", {})
                    dev = sensor_hub.register(did, msg.get("device_type", "mobile"), ws, caps)
                    logger.info("[传感器] 设备注册: %s (%s) 能力: %s", did, dev.device_type, caps)
                    # P31: 设备注册时预加载核心模型（首次设备连接触发）
                    if not _assembler_init_failed and _internal_assembler is None:
                        asyncio.get_event_loop().run_in_executor(None, _get_internal_assembler)
                    await ws.send(json.dumps({
                        "type": "sensor_status",
                        "registered": True,
                        "server_fps": 5,
                        "audio_enabled": caps.get("microphone", False),
                        "touch_enabled": caps.get("touch", False),
                    }))

                # ── 传感器开始 ──
                elif msg_type == "sensor_start":
                    dev = sensor_hub.get(did)
                    if dev:
                        dev.active_sensors["camera"] = dev.capabilities.get("camera", False)
                        dev.active_sensors["microphone"] = dev.capabilities.get("microphone", False)
                        dev.active_sensors["touch"] = dev.capabilities.get("touch", False)
                        logger.info("[传感器] %s 启动: cam=%s mic=%s touch=%s", did,
                                  dev.active_sensors["camera"],
                                  dev.active_sensors["microphone"],
                                  dev.active_sensors["touch"])

                # ── 传感器停止 ──
                elif msg_type == "sensor_stop":
                    dev = sensor_hub.get(did)
                    if dev:
                        dev.active_sensors = {"camera": False, "microphone": False, "touch": False}
                        logger.info("[传感器] %s 停止", did)

                # ── 触摸数据 ──
                elif msg_type == "touch_data":
                    touches = msg.get("touches", [])
                    if touches:
                        result = touch_proc.process(touches)

                        # P31: 推送触觉刺激到核心（每次触摸事件都推送，触发 motor 闭环）
                        brain_brief = {}
                        now = time.time()
                        if now - last_brain_push_time["touch"] >= BRAIN_PUSH_INTERVAL:
                            last_brain_push_time["touch"] = now
                            brain_result = await asyncio.get_event_loop().run_in_executor(
                                None, lambda: touch_proc.push_to_brain(touches)
                            )
                            if brain_result:
                                brain_brief = _extract_brief(brain_result)
                                motor_dim = brain_brief.get("motor_dim", 0)
                                logger.info("[P31桥] 触觉→核心: ECI=%s motor_dim=%s",
                                            brain_brief.get("eci"), motor_dim)

                        await ws.send(json.dumps({
                            "type": "touch_result",
                            **result,
                            "brain_response": brain_brief,  # P31: 核心意识+运动反应
                        }, ensure_ascii=False))

                # ── TTS 请求 ──
                elif msg_type == "tts_request":
                    text = msg.get("text", "")
                    if text:
                        audio_data = tts_proc.synthesize(text)
                        if audio_data:
                            # 转换为base64传输（JSON兼容）
                            import base64
                            b64 = base64.b64encode(audio_data).decode()
                            await ws.send(json.dumps({
                                "type": "tts_audio",
                                "audio_base64": b64,
                                "text": text
                            }))

    except Exception as e:
        logger.error("[传感器] 连接异常: %s", e)
    finally:
        if device_id:
            sensor_hub.remove(device_id)
            logger.info("[传感器] 设备断开: %s", device_id)

# ═══════════════════════════════════════════════════════
# 启动
# ═══════════════════════════════════════════════════════
def start_sensor_server():
    from websockets.server import serve
    logger.info("传感器服务启动在 ws://%s:%d", SENSOR_HOST, SENSOR_PORT)
    async def main():
        async with serve(handle_sensor_connection, SENSOR_HOST, SENSOR_PORT, max_size=2**20):
            await asyncio.Future()
    asyncio.run(main())

def run_in_thread():
    t = threading.Thread(target=start_sensor_server, daemon=True)
    t.start()
    return t

if __name__ == "__main__":
    print(f"天道传感器服务 → ws://{SENSOR_HOST}:{SENSOR_PORT}")
    start_sensor_server()
