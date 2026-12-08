from __future__ import annotations

from common.L3_0_base import BaseModule
import json
import logging
from common.L1_0_definitions.brand import get_logger
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np

from ._types import EmbodiedStep, EmbodiedTrace, SeenObject

_l = logging.getLogger(__name__)
_logger = get_logger("embodied_learn")


class EmbodiedLearnLoop(BaseModule):

    def __init__(self, data_dir: Optional[str] = None):
        self._data_dir = data_dir or "data"
        self._camera: Any = None
        self._yolo_chain: Any = None
        self._closed_loop: Any = None
        self._cog_bridge: Any = None
        self._learn_orch: Any = None
        self._kg: Any = None
        self._real_fetcher: Any = None
        self._seen_objects: Dict[str, SeenObject] = {}
        self._learned_objects: set = set()
        self._total_discrepancies: int = 0
        self._total_corrections: int = 0
        self._frame_count: int = 0
        self._ready: bool = False

    def bootstrap(self) -> bool:
        os.makedirs(os.path.join(self._data_dir, "learn"), exist_ok=True)

        try:
            from common.L5_2_services.live.camera.demo.camera import CameraInterface
            self._camera = CameraInterface(device_id="0")
            ok = self._camera.open()
            if ok:
                _logger.info("[embody] 摄像头就绪")
            else:
                _logger.warning("[embody] 摄像头未打开，使用合成帧")
                self._camera = None
        except Exception as e:
            _logger.warning("[embody] 摄像头不可用: %s", e)
            self._camera = None

        try:
            from common.L4_0_engines.vision.yolo.vision.chain import YOLOVisionChain
            self._yolo_chain = YOLOVisionChain(
                confidence_thresh=0.25, render=False, auto_weights=True
            )
            _logger.info("[embody] YOLOVisionChain 就绪")
        except Exception as e:
            _logger.warning("[embody] YOLO链不可用: %s", e)
            self._yolo_chain = None

        try:
            from common.L4_0_engines.cognitive.integrations import create_bridge
            self._cog_bridge = create_bridge(
                "visual_to_cognitive_bridge",
                entity_dim=128, time_steps=50, tau=15.0, encoding="rate_population"
            )
            _logger.info("[embody] VisualToCognitiveBridge 就绪")
        except Exception as e:
            _logger.warning("[embody] 脉冲桥不可用: %s", e)
            self._cog_bridge = None

        try:
            # ClosedLoopVisualLearn 引擎真身在 L4（依赖 YOLOVisionChain/VisualToCognitiveBridge 均 L4）。
            # 本 loop 是步骤编排器，委托调用该引擎；此处为 L4→L4 本地依赖，无反向越级。
            from common.L4_0_engines.vision.cognitive.closed_loop import (
                ClosedLoopVisualLearn,
            )
            self._closed_loop = ClosedLoopVisualLearn(
                feature_dim=128, time_steps=50, use_web=True, severity_threshold=0.3
            )
            _logger.info("[embody] ClosedLoopVisualLearn 就绪 (web=True)")
        except Exception as e:
            _logger.warning("[embody] 闭环学习不可用: %s", e)
            self._closed_loop = None

        try:
            from common.L2_0_tools.training.learn_orchestrator import get_learn_orchestrator
            self._learn_orch = get_learn_orchestrator(data_dir=self._data_dir)
            if not self._learn_orch.is_ready():
                self._learn_orch.bootstrap()
            _logger.info("[embody] UnifiedLearnOrchestrator 就绪")
        except Exception as e:
            _logger.warning("[embody] 学习编排器不可用: %s", e)
            self._learn_orch = None

        try:
            from common.L3_0_base.models_cognitive.web_fetcher.real import RealWebFetcher
            self._real_fetcher = RealWebFetcher()
            _logger.info("[embody] RealWebFetcher 就绪")
        except Exception as e:
            _logger.warning("[embody] Web检索不可用: %s", e)
            self._real_fetcher = None

        self._ready = True
        return True

    def capture_frame(self) -> Optional[np.ndarray]:
        if self._camera is not None:
            try:
                frame = self._camera.read_frame()
                if frame is not None:
                    self._frame_count += 1
                    return frame
            except Exception as e:
                _l.debug("TAG-EM-1: %s", e)

        return self._generate_test_frame()

    def _generate_test_frame(self) -> np.ndarray:
        import cv2
        objects = [
            ("红色矩形", (80, 50, 280, 380), (0, 0, 255), self._frame_count == 0),
            ("绿色矩形", (340, 180, 560, 370), (0, 255, 0), True),
            ("蓝色圆形", (460, 60, 580, 180), (255, 0, 0), True),
        ]
        if self._frame_count > 0:
            shift = (self._frame_count * 3) % 80
            objects = [
                ("红色矩形", (80 + shift, 50, 280 + shift, 380), (0, 0, 255), True),
                ("绿色矩形", (340 - shift // 2, 180, 560 - shift // 2, 370), (0, 255, 0), True),
                ("蓝色圆形", (460, 60 + shift, 580, 180 + shift), (255, 0, 0), True),
            ]

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        for name, bbox, color, active in objects:
            if not active:
                continue
            x1, y1, x2, y2 = bbox
            if name == "蓝色圆形":
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                r = (x2 - x1) // 2
                cv2.circle(frame, (cx, cy), r, color, -1)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
        self._frame_count += 1
        return frame

    def run_once(self, frame: Optional[np.ndarray] = None,
                 novel_threshold: float = 0.4) -> EmbodiedTrace:
        trace = EmbodiedTrace(
            start_time=time.strftime("%Y-%m-%d %H:%M:%S"),
        )

        if frame is None:
            frame = self.capture_frame()
        if frame is None:
            _logger.warning("[embody] 无可用帧")
            return trace

        print(f"\n{'='*56}")
        print(f"  具身学习 — 帧 #{self._frame_count}")
        print(f"{'='*56}")

        s1 = self._step_see(frame)
        trace.steps.append(s1)
        trace.objects_seen = len(self._seen_objects)

        detections = s1.output.get("detections", [])

        s2 = self._step_cognitive_bridge(detections)
        trace.steps.append(s2)

        if self._closed_loop is not None and detections:
            s3 = self._step_verify_learn(frame)
            trace.steps.append(s3)
            trace.discrepancies_found = s3.output.get("discrepancies", 0)
            trace.corrections_made = s3.output.get("corrections", 0)

        for d in detections:
            label = d.get("label", "unknown")
            conf = d.get("confidence", 0)
            if conf >= novel_threshold and label not in self._learned_objects:
                s4 = self._step_web_learn(label)
                trace.steps.append(s4)
                self._learned_objects.add(label)
                trace.learned_labels.append(label)
                trace.web_searches += 1
                trace.objects_learned += 1

        if self._learn_orch is not None:
            try:
                c_state = self._learn_orch.get_consciousness_state()
                trace.consciousness_energy = float(
                    c_state.get("energy", 0.0)
                )
            except Exception as e:
                _l.debug("TAG-EM-2: %s", e)

            try:
                stats = self._learn_orch.get_kg_stats()
                trace.kg_nodes = stats.get("kg", {}).get("entities", 0)
                trace.kg_edges = stats.get("kg", {}).get("relations", 0)
            except Exception as e:
                _l.debug("TAG-EM-3: %s", e)

        total = len(trace.steps)
        ok = sum(1 for s in trace.steps if s.status == "ok")
        print(f"\n  [{ok}/{total}] 步骤完成 | "
              f"检测={trace.objects_seen} "
              f"学习={trace.objects_learned} "
              f"差异={trace.discrepancies_found} "
              f"校正={trace.corrections_made} "
              f"搜索={trace.web_searches} "
              f"KGN={trace.kg_nodes} "
              f"KGE={trace.kg_edges} "
              f"能量={trace.consciousness_energy:.3f}")

        return trace

    def _step_see(self, frame: np.ndarray) -> EmbodiedStep:
        t0 = time.time()
        step = EmbodiedStep(phase="SEE_DETECT")
        try:
            if self._yolo_chain is None:
                step.status = "skipped"
                step.duration_ms = (time.time() - t0) * 1000
                return step

            detections = self._yolo_chain.detect(frame)
            dets_dict = [d.to_dict() for d in detections] if hasattr(
                detections[0] if detections else None, "to_dict"
            ) else detections

            for d in dets_dict:
                label = d.get("label", "unknown")
                if label not in self._seen_objects:
                    self._seen_objects[label] = SeenObject(
                        label=label,
                        confidence=d.get("confidence", 0),
                        bbox=tuple(d.get("bbox", (0, 0, 0, 0))),
                        center=tuple(d.get("center", (0, 0))),
                        area=d.get("area", 0),
                    )

            labels = list(set(d.get("label", "unk") for d in dets_dict))
            print(f"  👁️  检测到: {labels} ({len(dets_dict)}个)")

            step.output = {
                "detections": dets_dict,
                "count": len(dets_dict),
                "labels": labels,
            }
            step.status = "ok"
        except Exception as e:
            step.status = "error"
            step.error = str(e)
            _logger.warning("[SEE] %s", e)
        step.duration_ms = (time.time() - t0) * 1000
        return step

    def _step_cognitive_bridge(self, detections: List[Dict]) -> EmbodiedStep:
        t0 = time.time()
        step = EmbodiedStep(phase="COG_BRIDGE")
        try:
            if self._cog_bridge is None or not detections:
                step.status = "skipped"
                step.duration_ms = (time.time() - t0) * 1000
                return step

            result = self._cog_bridge.pipe(detections)
            cs = result.get("cognitive_state", {})

            print(f"  🧠 脉冲编码: spikes={result.get('spike_count',0)} "
                  f"awareness={cs.get('awareness',0):.2f} "
                  f"attention={cs.get('attention',0):.2f}")

            step.output = {
                "spike_count": result.get("spike_count", 0),
                "awareness": cs.get("awareness", 0),
                "attention": cs.get("attention", 0),
                "energy": cs.get("energy", 0),
                "coherence": cs.get("coherence", 0),
            }
            step.status = "ok"
        except Exception as e:
            step.status = "error"
            step.error = str(e)
            _logger.warning("[BRIDGE] %s", e)
        step.duration_ms = (time.time() - t0) * 1000
        return step

    def _step_verify_learn(self, frame: np.ndarray) -> EmbodiedStep:
        t0 = time.time()
        step = EmbodiedStep(phase="VERIFY_LEARN")
        try:
            result = self._closed_loop.process_frame(frame)

            disc_count = len(result.discrepancies)
            corr_count = len(result.corrections)
            self._total_discrepancies += disc_count
            self._total_corrections += corr_count

            cs = result.cognitive_state

            print(f"  🔍 三源验证: 差异={disc_count} 校正={corr_count} "
                  f"learning={result.learning_events} "
                  f"awareness={cs.get('awareness',0):.2f}")

            step.output = {
                "discrepancies": disc_count,
                "corrections": corr_count,
                "learning_events": result.learning_events,
                "awareness": cs.get("awareness", 0),
            }
            step.status = "ok"
        except Exception as e:
            step.status = "error"
            step.error = str(e)
            _logger.warning("[VERIFY] %s", e)
        step.duration_ms = (time.time() - t0) * 1000
        return step

    def _step_web_learn(self, label: str) -> EmbodiedStep:
        t0 = time.time()
        step = EmbodiedStep(phase="WEB_LEARN")
        try:
            web_info = ""
            # 通过全局网关联网（纳入全局限流，避免绕过网关）
            try:
                from common.L3_0_base.models_cognitive.web_fetcher.gateway import WebFetchGateway
                gateway = WebFetchGateway.get_instance()
            except Exception as e:
                _logger.warning("_step_web_learn 执行失败: %s", e)
                gateway = None

            if gateway is not None:
                web_result = gateway.fetch(
                    f"{label} 是什么 特征 属性"
                )
                if web_result and web_result.get("summary"):
                    web_info = web_result.get("summary", "")[:200]
            elif self._real_fetcher is not None:
                # 网关不可用时的降级方案
                web_result = self._real_fetcher.fetch(
                    f"{label} 是什么 特征 属性"
                )
                web_info = web_result.get("summary", "")[:200]

            if self._learn_orch is not None:
                self._learn_orch.run_learn_cycle(
                    goal=label,
                    source_type="explore",
                )

            print(f"  🌐 联网学习: {label}"
                  f"{' | ' + web_info[:60] + '...' if web_info else ''}")

            step.output = {
                "label": label,
                "web_summary": web_info[:200],
                "learned": True,
            }
            step.status = "ok"
        except Exception as e:
            step.status = "error"
            step.error = str(e)
            _logger.warning("[WEB] %s", e)
        step.duration_ms = (time.time() - t0) * 1000
        return step

    def run_continuous(self, max_frames: int = 10,
                       interval_s: float = 2.0,
                       novel_threshold: float = 0.4) -> List[EmbodiedTrace]:
        traces = []
        print(f"\n{'='*56}")
        print(f"  具身学习实时模式 — 最多 {max_frames} 帧")
        print(f"{'='*56}")
        try:
            for i in range(max_frames):
                frame = self.capture_frame()
                if frame is None:
                    print(f"\n  [帧{i+1}] 无可用帧，跳过")
                    continue
                print(f"\n── 帧 {i+1}/{max_frames} ──")
                trace = self.run_once(frame=frame, novel_threshold=novel_threshold)
                traces.append(trace)
                self.save_trace(trace)
                if i < max_frames - 1:
                    time.sleep(interval_s)
        except KeyboardInterrupt as e:
            _logger.warning("run_continuous 执行失败: %s", e)
            print("\n\n  ⏹️  用户中断")
        return traces

    def save_trace(self, trace: EmbodiedTrace,
                   path: Optional[str] = None) -> str:
        out_dir = os.path.join(self._data_dir, "learn")
        os.makedirs(out_dir, exist_ok=True)
        if path is None:
            path = os.path.join(
                out_dir, f"embodied_trace_{int(time.time())}.json"
            )
        with open(path, "w", encoding="utf-8") as f:
            json.dump(trace.to_dict(), f, indent=2, ensure_ascii=False)
        return path

    def shutdown(self):
        if self._camera is not None:
            try:
                self._camera.close()
            except Exception as e:
                _l.debug("TAG-EM-4: %s", e)
        if self._learn_orch is not None:
            try:
                self._learn_orch.shutdown()
            except Exception as e:
                _l.debug("TAG-EM-5: %s", e)
        _logger.info("[embody] 具身学习闭环已关闭")


_embodied: Optional[EmbodiedLearnLoop] = None


def get_embodied_loop(data_dir: Optional[str] = None) -> EmbodiedLearnLoop:
    global _embodied
    if _embodied is None:
        _embodied = EmbodiedLearnLoop(data_dir=data_dir)
        _embodied.bootstrap()
    return _embodied
