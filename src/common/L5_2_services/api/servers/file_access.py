# -*- coding: utf-8 -*-
"""文件接入与分层处理服务（专项 2026-08-21：手机端文件上传/分析/处理/输出）

- analyze：类型白名单分流分析（text/code/image/audio/video/archive/doc）
  - 能力注入式（L8）：各分析器探测可用才调用，缺失如实降级为仅元数据
  - 只存分析结果（摘要级），原始文件不落盘（脱敏 L12）
- export_result：分析结果 → md/txt/json（id 白名单仅 uuid 防穿越）
- generate_document：外部模型/route_nl → 文档 md 落盘
- export_dataset：精炼数据包 uploaded/<kind>.jsonl → zip（kind 白名单）
硬约束：L8 / 配置驱动 file_access.yaml / 白名单 / 零新依赖（L12）
"""

import io
import json
import logging
import os
import re
import shutil
import uuid
import zipfile
from typing import Any, Dict, List, Optional, Tuple

from common.L2_0_tools.path.canon import path_canon

log = logging.getLogger(__name__)

_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_DATASET_KINDS = ("triple", "session", "perception", "matrix", "refined")


def _load_config() -> Dict[str, Any]:
    """加载 file_access.yaml（失败 → 默认配置，L8）"""
    default = {
        "enabled": True,
        "upload_max_mb": 50,
        "storage_dir": "data/file_access",
        "type_whitelist": {
            "text": ["txt", "md", "json", "csv", "yaml", "log"],
            "code": ["py", "js", "ts", "java", "cpp", "h", "sh"],
            "image": ["jpg", "jpeg", "png", "webp", "bmp"],
            "audio": ["wav", "mp3", "m4a", "flac", "ogg"],
            "video": ["mp4"],
            "archive": ["zip"],
            "doc": ["pdf", "docx", "xlsx", "pptx"],
        },
        "summary": {"max_chars": 2000, "head_lines": 30},
    }
    try:
        p = None
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            p = _get_cfg("file_access", required=False)
        except Exception:  # noqa: BLE001 — 路由不可用 → 回退旧路径（L8）
            p = None
        if not p:
            p = path_canon.get_configs_dir("file_access.yaml")
        if p and os.path.isfile(p):
            import yaml
            with open(p, "r", encoding="utf-8") as f:
                cfg = (yaml.safe_load(f) or {}).get("file_access", {})
            if cfg:
                default.update(cfg)
    except Exception as e:  # noqa: BLE001 — L8
        log.warning("file_access 配置加载失败，用默认: %s", str(e)[:120])
    return default


class FileAccessService:
    """文件接入服务单例（能力注入式，L8 降级）"""

    _instance: Optional["FileAccessService"] = None

    def __init__(self):
        self._cfg = _load_config()
        root = path_canon.project_root
        base = str(root / self._cfg["storage_dir"])
        self._analyses_dir = os.path.join(base, "analyses")
        self._generated_dir = os.path.join(base, "generated")
        self._dataset_dir = os.path.join(base, "dataset")
        for d in (self._analyses_dir, self._generated_dir, self._dataset_dir):
            os.makedirs(d, exist_ok=True)
        self._ext2cat = {}
        for cat, exts in self._cfg["type_whitelist"].items():
            for e in exts:
                self._ext2cat[e.lower()] = cat

    @classmethod
    def get_instance(cls) -> "FileAccessService":
        if cls._instance is None:
            cls._instance = FileAccessService()
        return cls._instance

    # ── 工具 ─────────────────────────────────────────────
    def _category(self, filename: str) -> Optional[str]:
        ext = (os.path.splitext(filename or "")[1] or "").lstrip(".").lower()
        return self._ext2cat.get(ext)

    def _storage_ok(self, size: int) -> bool:
        return size <= self._cfg["upload_max_mb"] * 1024 * 1024

    def _sha256(self, data: bytes) -> str:
        import hashlib
        return hashlib.sha256(data).hexdigest()

    def _fallback_meta(self, filename: str, data: bytes, category: str) -> Dict[str, Any]:
        return {
            "name": os.path.basename(filename or "unnamed"),
            "path": (filename or "").replace("\\", "/"),  # [P571续] 保留文件夹相对路径（webkitdirectory/zip 原始名）
            "category": category,
            "size_bytes": len(data),
            "sha256": self._sha256(data),
            "analysis": {"status": "meta_only", "note": "深度分析能力不可用，仅基础元数据（L8 如实）"},
        }

    # ── 分流分析 ────────────────────────────────────────
    def analyze(self, filename: str, data: bytes) -> Dict[str, Any]:
        """文件分析：类型白名单分流 → 各分析器 try/except L8 降级"""
        if not data:
            raise ValueError("empty file")
        if not self._storage_ok(len(data)):
            raise ValueError(f"file too large (>{self._cfg['upload_max_mb']}MB)")
        cat = self._category(filename)
        if cat is None:
            raise ValueError("type not allowed")

        result = self._fallback_meta(filename, data, cat)
        try:
            if cat in ("text", "code"):
                result["analysis"] = self._analyze_text(data, cat)
            elif cat == "image":
                result["analysis"] = self._analyze_image(data)
            elif cat == "audio":
                result["analysis"] = self._analyze_audio(data)
            elif cat == "video":
                result["analysis"] = self._analyze_video(data)
            elif cat == "archive":
                result["analysis"] = self._analyze_archive(data)
            elif cat == "doc":
                result["analysis"] = {
                    "status": "meta_only",
                    "note": "doc 解析未接入（依赖解析库与 L12 冲突），仅元数据（如实标注）",
                }
        except Exception as e:  # noqa: BLE001 — L8
            log.warning("file_access 分析 %s 失败，降级仅元数据: %s", cat, str(e)[:120])
            result["analysis"] = {
                "status": "meta_only",
                "note": f"分析失败降级仅元数据: {str(e)[:100]}",
            }
        return result

    # ── 批量/文件夹分流分析（P571 多模态文件夹上传）────────────
    def batch_analyze(self, files: List[Tuple[str, bytes]]) -> Dict[str, Any]:
        """多文件批量分析：逐个走白名单分流，单文件失败降级不拖垮整批（L8）

        [P571 2026-10-09] 多模态文件夹上传的核心聚合：
          - 每文件独立 analyze（text/code→摘要、audio→STT 转写、image→图像分析…）
          - 按类别分组计数，提供 files 明细（含 sha256/size/摘要）
          - 单文件异常记录到 errors，整批仍返回 ok=True（L8 如实降级）

        Returns:
            {ok, total, ok_count, categories: {cat: n}, files: [result...], errors: [...]}
        """
        if not files:
            return {"ok": False, "total": 0, "ok_count": 0, "categories": {},
                    "files": [], "errors": [{"name": "(none)", "error": "empty batch"}]}
        results: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = []
        categories: Dict[str, int] = {}
        for name, data in files:
            try:
                r = self.analyze(name, data)
                results.append(r)
                cat = r.get("category", "unknown")
                categories[cat] = categories.get(cat, 0) + 1
            except Exception as e:  # noqa: BLE001 — 单文件失败降级
                errors.append({"name": name, "error": str(e)[:120]})
                results.append(self._fallback_meta(name, data, "unknown"))
        return {
            "ok": True,
            "total": len(files),
            "ok_count": len(files) - len(errors),
            "categories": categories,
            "files": results,
            "errors": errors,
        }

    def _analyze_text(self, data: bytes, cat: str) -> Dict[str, Any]:
        raw = data.decode("utf-8", errors="replace")
        lines = [ln for ln in raw.splitlines() if ln.strip()]
        head_lines = self._cfg["summary"]["head_lines"]
        head = "\n".join(lines[:head_lines])
        summary = {
            "status": "ok",
            "category": cat,
            "line_count": len(lines),
            "char_count": len(raw),
            "head": head[: self._cfg["summary"]["max_chars"]],
        }
        # 可选外部模型摘要（能力探测可用才调）
        try:
            from common.L4_0_engines.cognitive.model_access import ModelEndpointRegistry
            reg = ModelEndpointRegistry.get_instance()
            ep_name = reg.get_default_name() if hasattr(reg, "get_default_name") else None
            ep = reg.resolve_endpoint(ep_name) if ep_name else None
            if ep and ep.get("type") == "openai_compatible":
                snippet = head[:800]
                summary_text = reg.chat(
                    ep_name,
                    f"请用 3 句话以内概括下面内容的核心要点：\n{snippet}",
                    system_prompt="你是文件分析助手，只输出概括本身，不加前缀。",
                )
                if summary_text:
                    summary["model_summary"] = summary_text[:500]
        except Exception as e:  # noqa: BLE001 — L8
            log.warning("file_access 外部模型摘要不可用: %s", str(e)[:100])
        return summary

    def _analyze_image(self, data: bytes) -> Dict[str, Any]:
        out: Dict[str, Any] = {"status": "ok", "category": "image"}
        try:
            from PIL import Image
            with Image.open(io.BytesIO(data)) as im:
                out["size"] = f"{im.width}x{im.height}"
                out["mode"] = im.mode
                out["format"] = im.format
        except Exception as e:  # noqa: BLE001 — L8
            log.warning("file_access 图片读取失败: %s", str(e)[:100])
            return {"status": "meta_only", "note": "图片读取失败，仅元数据"}
        # YOLO 检测（能力可用才调）
        try:
            from common.L4_0_engines.vision.yolo.weight.manager import detect_with_best_yolo
            from PIL import Image
            import numpy as np
            with Image.open(io.BytesIO(data)) as im:
                arr = np.array(im.convert("RGB"))
            dets, model_name = detect_with_best_yolo(arr, conf=0.35)
            if dets:
                out["yolo_model"] = model_name
                out["objects"] = [
                    {"label": d["label"], "confidence": round(d["confidence"], 3)}
                    for d in dets[:20]
                ]
            else:
                out["yolo_model"] = model_name
                out["objects"] = []
        except Exception as e:  # noqa: BLE001 — L8
            log.warning("file_access YOLO 不可用: %s", str(e)[:100])
        return out

    def _analyze_audio(self, data: bytes) -> Dict[str, Any]:
        out: Dict[str, Any] = {"status": "ok", "category": "audio"}
        arr = None
        sr = 16000
        try:  # wav 直读
            import wave
            import numpy as np
            with wave.open(io.BytesIO(data)) as wf:
                sr = wf.getframerate()
                frames = wf.readframes(wf.getnframes())
                arr = (np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0)
                out["duration_s"] = round(wf.getnframes() / float(sr or 1), 2)
        except Exception:  # 非 wav（mp3/m4a...）——无解码库，如实标注
            out["note"] = "非 wav 格式转写未接入（无音频解码库，L12），仅时长不可得"
            return out
        # 转写（能力可用才调）
        try:
            from common.L4_0_engines.cognitive.local_stt_bridge import local_stt_transcribe
            text = local_stt_transcribe(arr, sample_rate=sr)
            out["transcript"] = (text or "")[:1000]
            if not text:
                out["note"] = "转写能力不可用（whisper 未装），无转写文本（L8 如实）"
        except Exception as e:  # noqa: BLE001 — L8
            log.warning("file_access 转写不可用: %s", str(e)[:100])
            out["note"] = "转写能力异常，无转写文本"
        return out

    def _analyze_video(self, data: bytes) -> Dict[str, Any]:
        # 无 ffprobe/解码依赖：仅元数据（L12 零新依赖），帧时序分析属 P103 感知管道
        return {"status": "meta_only", "note": "视频仅元数据（无解码依赖，帧/时序分析属 P103 感知管道）"}

    def _analyze_archive(self, data: bytes) -> Dict[str, Any]:
        out: Dict[str, Any] = {"status": "ok", "category": "archive"}
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                infos = zf.infolist()
                out["entry_count"] = len(infos)
                out["total_uncompressed"] = sum(i.file_size for i in infos)
                out["entries"] = [i.filename for i in infos[:50]]
        except Exception as e:  # noqa: BLE001 — L8
            log.warning("file_access zip 解析失败: %s", str(e)[:100])
            return {"status": "meta_only", "note": "zip 解析失败，仅元数据"}
        return out

    # ── 持久化 ──────────────────────────────────────────
    def save_analysis(self, analysis: Dict[str, Any]) -> str:
        aid = str(uuid.uuid4())
        with open(os.path.join(self._analyses_dir, f"{aid}.json"), "w", encoding="utf-8") as f:
            json.dump(analysis, f, ensure_ascii=False, indent=2)
        return aid

    def load_analysis(self, analysis_id: str) -> Optional[Dict[str, Any]]:
        if not _UUID_RE.match(analysis_id or ""):
            return None
        p = os.path.join(self._analyses_dir, f"{analysis_id}.json")
        if not os.path.isfile(p):
            return None
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:  # noqa: BLE001 — L8
            log.warning("file_access 读取分析 %s 失败: %s", analysis_id, str(e)[:100])
            return None

    def export_result(self, analysis_id: str, fmt: str) -> Optional[Tuple[str, bytes]]:
        """分析结果 → (mimetype后缀, 文本bytes)；fmt ∈ md/txt/json"""
        a = self.load_analysis(analysis_id)
        if a is None:
            return None
        name = a.get("name", "analysis")
        ana = a.get("analysis", {})
        if fmt == "json":
            body = json.dumps(a, ensure_ascii=False, indent=2).encode("utf-8")
            return "json", body
        if fmt == "txt":
            lines = [f"文件: {name}", f"类别: {a.get('category')}",
                     f"大小: {a.get('size_bytes')}B", ""]
            if "head" in ana:
                lines += ["── 内容预览 ──", ana["head"], ""]
            if "transcript" in ana:
                lines += ["── 转写文本 ──", ana["transcript"], ""]
            if "objects" in ana:
                lines += ["── 检测目标 ──"] + [f"- {o['label']} ({o['confidence']})"
                                               for o in ana["objects"]]
            if "note" in ana:
                lines += ["── 说明 ──", ana["note"]]
            return "txt", "\n".join(lines).encode("utf-8")
        # md 默认
        lines = [f"# {name}", "",
                 f"- 类别：{a.get('category')}",
                 f"- 大小：{a.get('size_bytes')} 字节",
                 f"- SHA256：`{a.get('sha256')}`", ""]
        if "head" in ana:
            lines += ["## 内容预览", "", "```", ana["head"], "```", ""]
        if "transcript" in ana:
            lines += ["## 转写文本", "", ana["transcript"], ""]
        if "objects" in ana:
            lines += ["## 检测目标", ""] + [f"- {o['label']}（{o['confidence']}）"
                                            for o in ana["objects"]] + [""]
        if "model_summary" in ana:
            lines += ["## 模型摘要", "", ana["model_summary"], ""]
        if "note" in ana:
            lines += ["## 说明", "", ana["note"], ""]
        return "md", "\n".join(lines).encode("utf-8")

    # ── 生成文档 ────────────────────────────────────────
    def generate_document(self, topic: str, context: str = "") -> Optional[Tuple[str, int]]:
        """外部模型/route_nl 生成文档 → 落盘 generated/<uuid>.md → (doc_id, size)"""
        prompt = f"请写一篇关于《{topic}》的文档。" if topic else "请写一篇说明文档。"
        if context:
            prompt += f"\n参考内容：\n{context[:2000]}"
        text = ""
        try:
            from common.L4_0_engines.cognitive.model_access import ModelEndpointRegistry
            reg = ModelEndpointRegistry.get_instance()
            ep_name = reg.get_default_name() if hasattr(reg, "get_default_name") else None
            ep = reg.resolve_endpoint(ep_name) if ep_name else None
            if ep and ep.get("type") == "openai_compatible":
                text = reg.chat(ep_name, prompt, system_prompt="你是天道系统的文档写作助手，输出结构化中文文档。")
        except Exception as e:  # noqa: BLE001 — L8
            log.warning("file_access 生成文档模型不可用: %s", str(e)[:100])
        if not text:
            return None
        did = str(uuid.uuid4())
        p = os.path.join(self._generated_dir, f"{did}.md")
        with open(p, "w", encoding="utf-8") as f:
            f.write(f"# {topic}\n\n{text}")
        return did, os.path.getsize(p)

    # ── 数据包导出 ──────────────────────────────────────
    def export_dataset(self, kind: str) -> Optional[Tuple[str, bytes]]:
        """精炼数据包 uploaded/<kind>.jsonl → (filename, zip bytes)；kind 白名单"""
        if kind not in _DATASET_KINDS:
            return None
        src = str(path_canon.project_root / "data" / "training_cache" / "uploaded" / f"{kind}.jsonl")
        if not os.path.isfile(src):
            return None
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(src, arcname=f"{kind}.jsonl")
        return f"{kind}.jsonl.zip", buf.getvalue()
