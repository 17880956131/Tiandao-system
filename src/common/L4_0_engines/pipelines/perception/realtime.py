# -*- coding: utf-8 -*-
"""
realtime_perception_pipeline - RealtimePerceptionPipeline
"""

from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.pipelines.perception.mode import PerceptionMode
import logging
logger = logging.getLogger(__name__)

#!/usr/bin/env python
# -*- coding: utf-8 -*-


class RealtimePerceptionPipeline(BaseModule):
    """
    实时物理环境感知管道
    
    整合：
    - CameraEye: 物理环境摄像头捕获
    - UnifiedSensorPool: 传感器数据池
    - ContinuousVideoUnderstanding: 视频理解管道
    - HilbertConsciousnessSpace: 意识空间排列
    """
    
    _instance: Optional['RealtimePerceptionPipeline'] = None
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, mode: PerceptionMode = PerceptionMode.FULL_PIPELINE):
        if self._initialized:
            return
        
        self._mode = mode
        self._running = False
        self._camera = None
        self._sensor_pool = None
        self._video_understanding = None
        self._consciousness_space = None
        
        # 统计数据
        self._stats = PerceptionStats()
        
        # 帧缓冲
        self._frame_buffer = deque(maxlen=30)
        self._screen_buffer = deque(maxlen=30)
        self._perception_timeline = deque(maxlen=100)
        
        # 处理线程
        self._threads: List[threading.Thread] = []
        
        # 回调
        self._on_frame: Optional[Callable] = None
        self._on_feature: Optional[Callable] = None
        self._on_consciousness: Optional[Callable] = None
        
        # 初始化组件
        self._initialize_components()
        
        self._initialized = True
        logger.info(f"🧠 RealtimePerceptionPipeline 已初始化 (模式={mode.value})")
    
    def _initialize_components(self):
        """初始化所有感知组件"""
        # 1. 初始化摄像头
        if self._mode in [PerceptionMode.CAMERA_ONLY, PerceptionMode.FULL_PIPELINE, PerceptionMode.MULTI_SENSOR]:
            self._init_camera()
        
        # 2. 初始化屏幕捕获
        if self._mode in [PerceptionMode.SCREEN_ONLY, PerceptionMode.FULL_PIPELINE, PerceptionMode.MULTI_SENSOR]:
            self._init_screen()
        
        # 3. 初始化传感器池
        if self._mode in [PerceptionMode.MULTI_SENSOR, PerceptionMode.FULL_PIPELINE]:
            self._init_sensor_pool()
        
        # 4. 初始化视频理解
        self._init_video_understanding()
        
        # 5. 初始化意识空间
        self._init_consciousness_space()
        
        logger.info(f"✅ 感知组件初始化完成: 摄像头={self._camera is not None}, "
                   f"传感器池={self._sensor_pool is not None}")
    
    def _init_camera(self):
        """初始化摄像头组件"""
        try:
            from common.L4_0_engines.vision.sources.camera_eye import CameraEye
            
            self._camera = CameraEye(width=640, height=480)
            logger.info("✅ CameraEye 已初始化")
        except ImportError as e:
            logger.warning(f"⚠️ CameraEye 不可用: {e}")
            self._camera = None
    
    def _init_screen(self):
        """初始化屏幕捕获"""
        try:
            # 使用现有的屏幕捕获组件
            import mss
            self._screen_capture = mss.mss()
            self._screen_monitor = self._screen_capture.monitors[0]
            logger.info("✅ 屏幕捕获已初始化")
        except Exception as e:
            logger.warning(f"⚠️ 屏幕捕获不可用: {e}")
            self._screen_capture = None
    
    def _init_sensor_pool(self):
        """初始化传感器池"""
        try:
            from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import UnifiedSensorPool
            
            self._sensor_pool = UnifiedSensorPool.get_instance()
            logger.info("✅ UnifiedSensorPool 已连接")
        except ImportError as e:
            logger.warning(f"⚠️ 传感器池不可用: {e}")
            self._sensor_pool = None
    
    def _init_video_understanding(self):
        """初始化视频理解管道"""
        try:
            from common.L4_0_engines.vision.core_modules.continuous_video_understanding import (
                ContinuousVideoUnderstanding, VideoUnderstandingConfig
            )
            
            config = VideoUnderstandingConfig(
                frame_skip=1,
                target_fps=30,
                cnn_model="mobilenet_v2",
                use_optical_flow=True,
                temporal_model="lstm",
                consciousness_dim=256,
            )
            
            self._video_understanding = ContinuousVideoUnderstanding(config)
            
            # 设置回调
            self._video_understanding.set_callback(
                on_feature_update=self._on_video_feature,
                on_consciousness_update=self._on_video_consciousness,
            )
            
            logger.info("✅ 视频理解管道已初始化")
            
        except ImportError as e:
            logger.warning(f"⚠️ 视频理解不可用: {e}")
            self._video_understanding = None
    
    def _init_consciousness_space(self):
        """初始化意识空间（全局统一）"""
        try:
            from common.L4_1_models.hilbert.registry import ConsciousnessRegistry

            reg = ConsciousnessRegistry.get_instance()
            if reg is not None and reg.ok:
                # 全局意识空间统一：投影空间（统一概念表 + full 同步）
                self._consciousness_space = reg.create_projected_space(
                    "perception_realtime", 256, "full", None)
            else:
                # L8 降级：注册中心不可用，退回独立空间
                from common.L4_1_models.hilbert.consciousness_space import HilbertConsciousnessSpace
                self._consciousness_space = HilbertConsciousnessSpace(dim=256)
            self._concept_count = len(self._consciousness_space._basis) if self._consciousness_space else 0

            logger.info(f"✅ 意识空间已初始化 (全局统一 256维)")

        except Exception as e:
            logger.warning(f"⚠️ 意识空间初始化失败: {e}")
            self._consciousness_space = None
            self._concept_count = 0
    
    # ═══════════════════════════════════════════════════════════
    # 回调处理
    # ═══════════════════════════════════════════════════════════
    
    def _on_video_feature(self, features: np.ndarray):
        """视频特征更新回调"""
        if self._on_feature:
            self._on_feature(features)
    
    def _on_video_consciousness(self, state: Dict[str, Any]):
        """意识状态更新回调"""
        if state:
            self._stats.coherence_level = state.get('coherence', 0.0)
            self._stats.entropy_level = state.get('entropy', 0.0)
            self._stats.concepts_detected = self._concept_count
        
        if self._on_consciousness:
            self._on_consciousness(state)
    
    # ═══════════════════════════════════════════════════════════
    # 帧捕获
    # ═══════════════════════════════════════════════════════════
    
    def _capture_camera_loop(self):
        """摄像头帧捕获循环"""
        logger.info("📹 启动摄像头捕获循环")
        
        if not self._camera:
            logger.warning("⚠️ 摄像头不可用，跳过")
            return
        
        # 启动摄像头
        self._camera.start(interval_s=0.033)  # ~30fps
        
        while self._running:
            try:
                frame = None
                if self._camera._last_frame is not None:
                    frame = self._camera._last_frame.copy()
                
                if frame is not None:
                    self._frame_buffer.append(frame)
                    self._stats.frames_processed += 1
                    
                    if self._on_frame:
                        self._on_frame(frame, source='camera')
                
                time.sleep(0.033)  # ~30fps
                
            except Exception as e:
                logger.debug(f"摄像头捕获异常: {e}")
                time.sleep(0.1)
    
    def _capture_screen_loop(self):
        """屏幕帧捕获循环"""
        logger.info("🖥️ 启动屏幕捕获循环")
        
        if not self._screen_capture:
            logger.warning("⚠️ 屏幕捕获不可用，跳过")
            return
        
        while self._running:
            try:
                import cv2
                
                # 捕获屏幕
                sct_img = self._screen_capture.grab(self._screen_monitor)
                frame = np.array(sct_img)
                frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
                
                self._screen_buffer.append(frame)
                
                if self._on_frame:
                    self._on_frame(frame, source='screen')
                
                time.sleep(0.033)  # ~30fps
                
            except Exception as e:
                logger.debug(f"屏幕捕获异常: {e}")
                time.sleep(0.1)
    
    # ═══════════════════════════════════════════════════════════
    # 帧处理
    # ═══════════════════════════════════════════════════════════
    
    def _process_frame_loop(self):
        """帧处理循环"""
        logger.info("⚙️ 启动帧处理循环")
        
        if not self._video_understanding:
            logger.warning("⚠️ 视频理解不可用，跳过处理")
            return
        
        while self._running:
            try:
                frame = None
                
                # 优先处理摄像头帧
                if self._frame_buffer:
                    frame = self._frame_buffer.popleft()
                    source = 'camera'
                elif self._screen_buffer:
                    frame = self._screen_buffer.popleft()
                    source = 'screen'
                
                if frame is not None:
                    start = time.time()
                    
                    # 处理帧
                    result = self._video_understanding.process_frame(frame)
                    
                    # 更新时间线
                    if result:
                        self._stats.motion_intensity = result.get('flow_magnitude', 0.0)
                        self._perception_timeline.append({
                            'timestamp': time.time(),
                            'source': source,
                            'result': result,
                        })
                    
                    latency = (time.time() - start) * 1000
                    self._stats.last_latency_ms = latency
                    
                    if self._stats.frames_processed > 0:
                        self._stats.avg_latency_ms = (
                            self._stats.avg_latency_ms * 0.9 + latency * 0.1
                        )
                
                time.sleep(0.01)
                
            except Exception as e:
                logger.debug(f"帧处理异常: {e}")
                time.sleep(0.1)
    
    # ═══════════════════════════════════════════════════════════
    # 传感器数据推送
    # ═══════════════════════════════════════════════════════════
    
    def _push_to_sensor_pool(self, frame: np.ndarray, source: str = 'camera'):
        """推送帧到传感器池"""
        if not self._sensor_pool:
            return
        
        try:
            from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import SensorType
            
            sensor_type = SensorType.CAMERA_RGB if source == 'camera' else SensorType.SCREEN_CAPTURE
            
            self._sensor_pool.push(
                sensor_type.value,
                frame,
                source=f"{source}_0",
            )
            
        except Exception as e:
            logger.debug(f"传感器池推送异常: {e}")
    
    # ═══════════════════════════════════════════════════════════
    # 公共接口
    # ═══════════════════════════════════════════════════════════
    
    def start(self):
        """启动感知管道"""
        if self._running:
            logger.info("⚠️ 感知管道已在运行")
            return
        
        self._running = True
        
        # 启动摄像头线程
        if self._mode in [PerceptionMode.CAMERA_ONLY, PerceptionMode.FULL_PIPELINE, PerceptionMode.MULTI_SENSOR]:
            thread = threading.Thread(target=self._capture_camera_loop, daemon=True)
            thread.start()
            self._threads.append(thread)
        
        # 启动屏幕捕获线程
        if self._mode in [PerceptionMode.SCREEN_ONLY, PerceptionMode.FULL_PIPELINE, PerceptionMode.MULTI_SENSOR]:
            thread = threading.Thread(target=self._capture_screen_loop, daemon=True)
            thread.start()
            self._threads.append(thread)
        
        # 启动处理线程
        thread = threading.Thread(target=self._process_frame_loop, daemon=True)
        thread.start()
        self._threads.append(thread)
        
        logger.info("▶️ 实时感知管道已启动")
    
    def stop(self):
        """停止感知管道"""
        self._running = False
        
        for thread in self._threads:
            thread.join(timeout=2.0)
        
        self._threads.clear()
        
        if self._camera:
            try:
                self._camera.stop()
            except Exception as e:
                logger.warning("stop 执行失败: %s", e)
        
        if self._video_understanding:
            try:
                self._video_understanding.stop()
            except Exception as e:
                logger.warning("stop 执行失败: %s", e)
        
        logger.info("⏹️ 实时感知管道已停止")
    
    def set_callback(self, on_frame=None, on_feature=None, on_consciousness=None):
        """设置回调"""
        self._on_frame = on_frame
        self._on_feature = on_feature
        self._on_consciousness = on_consciousness
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            'mode': self._mode.value,
            'running': self._running,
            'frames_processed': self._stats.frames_processed,
            'avg_latency_ms': round(self._stats.avg_latency_ms, 2),
            'last_latency_ms': round(self._stats.last_latency_ms, 2),
            'coherence': round(self._stats.coherence_level, 4),
            'entropy': round(self._stats.entropy_level, 4),
            'motion_intensity': round(self._stats.motion_intensity, 2),
            'concepts_detected': self._stats.concepts_detected,
            'frame_buffer_size': len(self._frame_buffer),
            'screen_buffer_size': len(self._screen_buffer),
            'timeline_length': len(self._perception_timeline),
        }
    
    def get_latest_perception(self) -> Optional[Dict[str, Any]]:
        """获取最新感知结果"""
        if not self._perception_timeline:
            return None
        return self._perception_timeline[-1]
    
    def get_perception_timeline(self, n: int = 10) -> List[Dict[str, Any]]:
        """获取最近N个感知时间点"""
        return list(self._perception_timeline)[-n:]
    
    # ═══════════════════════════════════════════════════════════
    # 便捷方法
    # ═══════════════════════════════════════════════════════════
    
    def analyze_environment(self, sample_frames: int = 10) -> Dict[str, Any]:
        """快速分析当前物理环境"""
        if not self._running:
            self.start()
            time.sleep(2)  # 等待启动
        
        # 收集样本
        time.sleep(sample_frames * 0.1)
        
        # 获取统计
        timeline = self.get_perception_timeline(sample_frames)
        
        result = {
            'summary': self.get_stats(),
            'timeline': timeline,
            'coherence_trend': [],
        }
        
        # 计算趋势
        for item in timeline:
            result['coherence_trend'].append(
                item.get('result', {}).get('consciousness', {}).get('coherence', 0.0)
            )
        
        return result


# ═══════════════════════════════════════════════════════════
# 全局单例访问
# ═══════════════════════════════════════════════════════════

_global_pipeline: Optional[RealtimePerceptionPipeline] = None


def get_perception_pipeline(mode: PerceptionMode = PerceptionMode.FULL_PIPELINE) -> RealtimePerceptionPipeline:
    """获取全局感知管道"""
    global _global_pipeline
    if _global_pipeline is None:
        _global_pipeline = RealtimePerceptionPipeline(mode)
    return _global_pipeline


def close_perception_pipeline():
    """关闭全局感知管道"""
    global _global_pipeline
    if _global_pipeline:
        _global_pipeline.stop()
        _global_pipeline = None


# ═══════════════════════════════════════════════════════════
# 使用示例
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("    天道系统 - 实时物理环境感知演示")
    print("=" * 60)
    print()
    
    # 1. 创建感知管道
    pipeline = RealtimePerceptionPipeline(mode=PerceptionMode.MULTI_SENSOR)
    
    # 2. 设置回调
    def on_frame(frame, source):
        pass  # 帧捕获不需要回调
    
    def on_feature(features):
        pass  # 特征更新不需要回调
    
    def on_consciousness(state):
        if state:
            coherence = state.get('coherence', 0.0)
            entropy = state.get('entropy', 0.0)
            print(f"\r🧠 意识状态 - 相干性: {coherence:.4f}, 熵: {entropy:.4f}", end="")
    
    pipeline.set_callback(on_frame=on_frame, on_feature=on_feature, on_consciousness=on_consciousness)
    
    # 3. 启动
    print("▶️ 启动实时感知管道...")
    pipeline.start()
    
    # 4. 运行5秒
    print("\n⏱️ 感知运行中（5秒）...\n")
    time.sleep(5)
    
    # 5. 获取统计
    stats = pipeline.get_stats()
    print(f"\n\n📊 感知统计:")
    for key, value in stats.items():
        print(f"   {key}: {value}")
    
    # 6. 停止
    pipeline.stop()
    
    print("\n✅ 演示完成")

