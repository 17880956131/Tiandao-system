from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from common.L4_0_engines.desktop.services.duix.api.client import (
        DuixAIAPIClient,
        DuixAPIResponse,
        DuixTaskStatus
    )
except ImportError:
    DuixAIAPIClient = None  # type: ignore
    DuixAPIResponse = None  # type: ignore
    DuixTaskStatus = None  # type: ignore
from common.L2_0_tools.tools_core.tool_base import ToolBase

logger = logging.getLogger(__name__)


@dataclass
class DuixPresentationTask:
    task_id: str = ""
    intent: str = ""
    text_content: str = ""
    voice_id: str = "default"
    emotion: str = "neutral"
    model_id: str = ""
    resolution: str = "1080p"
    background: str = "default"
    video_path_for_training: str = ""
    state: str = "created"
    state_history: List[Tuple[str, float]] = field(default_factory=list)
    audio_url: str = ""
    video_url: str = ""
    error_message: str = ""
    created_at: float = 0.0
    completed_at: float = 0.0
    on_complete: Optional[Callable] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def elapsed_ms(self) -> float:
        if self.completed_at > 0:
            return self.completed_at - self.created_at
        return time.time() * 1000 - self.created_at


class TaskBuilderDuixPlugin(ToolBase):

    STATE_MACHINE = {
        "created": {
            "next": "audio_synthesis",
            "skip_condition": lambda t: bool(t.video_path_for_training),
        },
        "model_training": {
            "next": "audio_synthesis",
            "skip_condition": lambda t: False,
        },
        "audio_synthesis": {
            "next": "video_synthesis",
            "skip_condition": lambda t: False,
        },
        "video_synthesis": {
            "next": "cleanup",
            "skip_condition": lambda t: False,
        },
        "cleanup": {
            "next": "completed",
            "skip_condition": lambda t: False,
        },
        "completed": {"next": "completed", "skip_condition": None},
        "failed": {"next": "failed", "skip_condition": None},
    }

    def __init__(self, api_client: DuixAIAPIClient = None,
                   lip_sync_mapper: Any = None,
                   presentation_adapter: Any = None):
        super().__init__(name="tiangong_duix_plugin")
        self._api = api_client or DuixAIAPIClient(mock=True)
        self._lip_sync = lip_sync_mapper
        self._presentation = presentation_adapter

        self._task_queue: List[DuixPresentationTask] = []
        self._completed_tasks: List[DuixPresentationTask] = []
        self._current_task: Optional[DuixPresentationTask] = None
        self._plugin_enabled = True
        self._total_tasks_processed = 0
        self._total_failures = 0

        if self._lip_sync is None:
            try:
                from common.L4_1_models.cognitive.digital.human.lip.sync.mapper \
                    import DigitalHumanLipSyncMapper
                self._lip_sync = DigitalHumanLipSyncMapper()
            except ImportError as e:
                logger.debug("__init__ 操作失败: %s", e)

        if self._presentation is None:
            try:
                from common.L4_1_models.cognitive.digital.human.presentation.adapter \
                    import DigitalHumanPresentationAdapter
                self._presentation = DigitalHumanPresentationAdapter(
                    duix_compatible=True,
                )
            except ImportError as e:
                logger.debug("__init__ 操作失败: %s", e)

    def create_task(self, text: str, intent: str = "reply",
                      voice_id: str = "default", emotion: str = "neutral",
                      model_id: str = "",
                      video_path: str = "",
                      on_complete: Callable = None,
                      metadata: Dict = None) -> DuixPresentationTask:
        task = DuixPresentationTask(
            task_id=f"duix_{self._total_tasks_processed}_{int(time.time() * 1000) % 100000}",
            intent=intent, text_content=text,
            voice_id=voice_id, emotion=emotion,
            model_id=model_id,
            video_path_for_training=video_path,
            state="created", created_at=time.time() * 1000,
            on_complete=on_complete,
            metadata=metadata or {},
        )

        if self._presentation:
            task.emotion = self._presentation._last_tts_params.get(
                "emotion", "neutral",
            )

        self._task_queue.append(task)
        logger.info("TiangongDuix: 任务 %s 创建 (意图=%s, 文本=%d字)",
                      task.task_id, intent, len(text))
        return task

    def auto_create_task(self, text: str,
                            system=None) -> DuixPresentationTask:
        intent = "reply"
        emotion = "neutral"

        if self._presentation:
            self._presentation.read_and_derive(system)
            if self._presentation._emotion_mod:
                ep = self._presentation._emotion_mod.derive_emotion(
                    system=system,
                )
                if ep:
                    emotion = ep.emotion.value

        if "alert" in text.lower() or "warning" in text.lower() or "报警" in text:
            intent = "alert_broadcast"
        elif "report" in text.lower() or "报告" in text or "summary" in text.lower():
            intent = "report_presentation"
        elif "knowledge" in text.lower() or "知识" in text:
            intent = "knowledge_video"

        return self.create_task(
            text=text, intent=intent, emotion=emotion,
        )

    def process_next(self) -> DuixAPIResponse:
        if not self._task_queue or not self._plugin_enabled:
            return DuixAPIResponse(ok=False, message="无待处理任务")

        self._current_task = self._task_queue.pop(0)
        task = self._current_task

        while task.state not in ("completed", "failed"):
            response = self._advance_state(task)
            if not response.ok:
                task.state = "failed"
                task.error_message = response.message
                self._total_failures += 1
                break

            if response.extras.get("next_state") == "completed":
                task.state = "completed"
                task.completed_at = time.time() * 1000

        task.state_history.append((task.state, task.elapsed_ms()))

        final_response = DuixAPIResponse(
            ok=(task.state == "completed"),
            status=(
                DuixTaskStatus.COMPLETED if task.state == "completed"
                else DuixTaskStatus.FAILED
            ),
            task_id=task.task_id,
            message=f"状态: {task.state}",
            audio_url=task.audio_url,
            video_url=task.video_url,
            elapsed_ms=task.elapsed_ms(),
        )

        if task.state == "completed":
            self._completed_tasks.append(task)
            if task.on_complete:
                try:
                    task.on_complete(task)
                except Exception as e:
                    logger.warning("TiangongDuix: on_complete 回调失败: %s", e)

        self._total_tasks_processed += 1
        return final_response

    def _advance_state(self, task: DuixPresentationTask) -> DuixAPIResponse:
        state = task.state
        state_config = self.STATE_MACHINE.get(state)
        if not state_config:
            return DuixAPIResponse(
                ok=False, task_id=task.task_id,
                message=f"未知状态: {state}",
            )

        if state_config.get("skip_condition") and state_config["skip_condition"](task):
            task.state = state_config["next"]
            task.state_history.append((task.state, task.elapsed_ms()))
            return DuixAPIResponse(
                ok=True, task_id=task.task_id,
                message=f"跳过 {state}",
                extras={"next_state": task.state},
            )

        if state == "created" and task.video_path_for_training:
            task.state = "model_training"
            task.state_history.append(("model_training", task.elapsed_ms()))
            resp = self._api.train_model(
                video_path=task.video_path_for_training,
                model_name=task.model_id or f"model_{task.task_id}",
            )
            if resp.ok and resp.model_id:
                task.model_id = resp.model_id
            task.state = state_config["next"]
            return DuixAPIResponse(
                ok=resp.ok, task_id=task.task_id,
                message=resp.message,
                extras={"next_state": task.state},
            )

        if state == "audio_synthesis":
            task.state = state
            task.state_history.append((state, task.elapsed_ms()))

            tts_params = self._presentation._last_tts_params if self._presentation else {
                "pitch": 1.0, "speed": 1.0, "volume": 1.0, "vibrato": 0.0,
            }

            resp = self._api.synthesize_audio(
                text=task.text_content,
                voice_id=task.voice_id,
                emotion=task.emotion,
                speed=tts_params.get("speed", 1.0),
                pitch=tts_params.get("pitch", 1.0),
            )
            if resp.ok and resp.audio_url:
                task.audio_url = resp.audio_url

            task.state = state_config["next"]
            return DuixAPIResponse(
                ok=resp.ok, task_id=task.task_id,
                message=resp.message,
                extras={"next_state": task.state},
            )

        if state == "video_synthesis":
            task.state = state
            task.state_history.append((state, task.elapsed_ms()))

            resp = self._api.synthesize_video(
                model_id=task.model_id or "default",
                audio_url=task.audio_url,
                background=task.background,
                resolution=task.resolution,
            )
            if resp.ok and resp.video_url:
                task.video_url = resp.video_url

            task.state = state_config["next"]
            return DuixAPIResponse(
                ok=resp.ok, task_id=task.task_id,
                message=resp.message,
                extras={"next_state": task.state},
            )

        if state == "cleanup":
            task.state = state
            task.state_history.append((state, task.elapsed_ms()))

            resp = self._api.cleanup(
                task_ids=[task.task_id],
            )
            task.state = "completed"
            return DuixAPIResponse(
                ok=resp.ok, task_id=task.task_id,
                message=resp.message,
                extras={"next_state": "completed"},
            )

        task.state = state_config["next"]
        return DuixAPIResponse(
            ok=True, task_id=task.task_id,
            extras={"next_state": task.state},
        )

    def run_full_pipeline(self, text: str,
                            system=None) -> DuixAPIResponse:
        task = self.auto_create_task(text, system)
        return self.process_next()

    def batch_process(self, texts: List[str],
                        system=None) -> Dict[str, Any]:
        results: List[Dict] = []
        total_ok = 0
        total_fail = 0

        for text in texts:
            resp = self.run_full_pipeline(text, system)
            results.append(resp.to_dict())
            if resp.ok:
                total_ok += 1
            else:
                total_fail += 1

        return {
            "total": len(texts),
            "ok": total_ok, "fail": total_fail,
            "results": results[:10],
            "total_completed": len(self._completed_tasks),
            "queue_remaining": len(self._task_queue),
        }

    def get_queue_statistics(self) -> Dict[str, Any]:
        intents: Dict[str, int] = {}
        for t in self._task_queue:
            intents[t.intent] = intents.get(t.intent, 0) + 1
        for t in self._completed_tasks[-100:]:
            intents[t.intent] = intents.get(t.intent, 0) + 1

        return {
            "queue_size": len(self._task_queue),
            "completed_size": len(self._completed_tasks),
            "total_processed": self._total_tasks_processed,
            "total_failures": self._total_failures,
            "plugin_enabled": self._plugin_enabled,
            "intent_distribution": intents,
            "api_stats": self._api.get_statistics(),
        }

    def get_statistics(self) -> Dict[str, Any]:
        return {
            **self.get_queue_statistics(),
            "has_lip_sync": self._lip_sync is not None,
            "has_presentation": self._presentation is not None,
        }


__all__ = [
    "TaskBuilderDuixPlugin", "DuixPresentationTask",
]

TiangongDuixPlugin = TaskBuilderDuixPlugin  # [品牌兼容] 旧名别名指向同一类（新代码请用 TaskBuilderDuixPlugin）
