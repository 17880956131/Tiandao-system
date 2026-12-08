# -*- coding: utf-8 -*-
"""
天道聊天后端 — 文件路由 Blueprint
================================================
file_routes: 文件处理相关 API 路由

提取自 chat.py（P168 长文件拆分，2026-09-19）
"""
import logging
from flask import Blueprint, request, jsonify

_logger = logging.getLogger(__name__)

file_bp = Blueprint("file", __name__)

@file_bp.route("/api/file/analyze", methods=["POST"])
def api_file_analyze():
    """通用文件上传分析：multipart file → 类型白名单分流 → 摘要级分析结果"""
    try:
        from common.L5_2_services.api.servers.file_access import FileAccessService
        svc = FileAccessService.get_instance()
        if not svc._cfg.get("enabled", True):
            return jsonify({"ok": False, "error": "file_access disabled"}), 503
        f = request.files.get("file")
        if f is None:
            return jsonify({"ok": False, "error": "file required"}), 400
        data = f.read()
        if not data:
            return jsonify({"ok": False, "error": "empty file"}), 400
        try:
            result = svc.analyze(f.filename or "unnamed", data)
        except ValueError as ve:
            return jsonify({"ok": False, "error": str(ve)}), 400
        aid = svc.save_analysis(result)
        return jsonify({
            "ok": True,
            "analysis_id": aid,
            "name": result.get("name"),
            "category": result.get("category"),
            "size_bytes": result.get("size_bytes"),
            "sha256": result.get("sha256"),
            "analysis": result.get("analysis"),
        })
    except Exception as e:  # noqa: BLE001 — L8
        logging.getLogger(__name__).warning("api/file/analyze 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "analyze failed", "detail": str(e)[:120]}), 500


# ── P571 多模态文件夹/批量上传 ──────────────────────────────
def _assemble_multimodal_input(batch: dict) -> dict:
    """批量分析结果 → run_information_flow 多模态输入包

    [P571 2026-10-09] 引擎组装点：把多文件分析结果（转写/摘要/图像分析）汇聚成
    全脑模型输入——主 text（各文件内容拼接）+ _scene_meta.file_manifest（清单）。
    模型零改动（run_information_flow 输入端声明齐全，见 information_flow_mixin）。
    """
    import numpy as np
    from common.L5_2_services.language.tokenizer import TiandaoTokenizer
    texts = []
    manifest = []
    for r in batch.get("files", []):
        name = r.get("name", "?")
        cat = r.get("category", "unknown")
        ana = r.get("analysis", {})
        if isinstance(ana, dict) and ana.get("status") == "ok":
            body = ""
            if "transcript" in ana:
                body = ana["transcript"]
            elif "summary" in ana:
                body = ana.get("summary", "")
            elif "head" in ana:
                body = ana.get("head", "")
            elif "text" in ana:
                body = ana["text"]
            if body:
                texts.append(f"[{name}]({cat}) {body[:600]}")
        manifest.append({"name": name, "path": r.get("path", name), "category": cat,
                         "note": (ana.get("note", "") if isinstance(ana, dict) else "")})
    main_text = "\n".join(texts)[:1500] or "（批量文件分析：无可读文本内容）"
    # 文本 → 768 维编码（对齐 chat_helpers 模式）
    tok = TiandaoTokenizer()
    ids = tok.encode(main_text, max_len=64)
    vec = np.zeros(768, dtype=np.float32)
    for i, tid in enumerate(ids[:64]):
        vec[i * 12 % 768] = (tid % 1000) / 1000.0
    norm = np.linalg.norm(vec)
    if norm > 1e-8:
        vec = vec / norm
    return {
        "text": vec.reshape(1, -1),
        "_scene_meta": {
            "scene": "多模态文件夹上传",
            "text": main_text,
            "file_manifest": manifest,
            "categories": batch.get("categories", {}),
            "total_files": batch.get("total", 0),
            "vision_prompt": "",
            "audio_prompt": "",
            "touch_prompt": "",
            "color": "",
            "concepts": [main_text[:8]],
        },
    }


def _run_brain_on_batch(batch: dict) -> dict:
    """批量分析结果 → 全脑推理 → 返回（text_output, ok）"""
    try:
        from whole_brain.assembler.dynamic import get_dynamic_brain_assembler
        asm = get_dynamic_brain_assembler()
        if asm is None:
            return "", False
        result = asm.run_information_flow(_assemble_multimodal_input(batch))
        if isinstance(result, dict):
            return result.get("text_output") or "", True
    except Exception as e:  # noqa: BLE001 — L8 模型不可用不影响文件分析回显
        logging.getLogger(__name__).warning("batch 全脑推理失败: %s", str(e)[:120])
    return "", False


@file_bp.route("/api/file/batch", methods=["POST"])
def api_file_batch():
    """多模态文件夹/多文件上传：multipart 多 file → 白名单分流 → 全脑理解 → 回显

    [P571 2026-10-09] 前端 `<input type="file" webkitdirectory multiple>` 选整个
    文件夹即可多文件提交。单文件失败降级（L8），不拖垮整批。
    """
    try:
        from common.L5_2_services.api.servers.file_access import FileAccessService
        svc = FileAccessService.get_instance()
        if not svc._cfg.get("enabled", True):
            return jsonify({"ok": False, "error": "file_access disabled"}), 503
        files = []
        for key in request.files.keys():
            f = request.files[key]
            if f is None or not f.filename:
                continue
            data = f.read()
            if data:
                files.append((f.filename, data))
        if not files:
            return jsonify({"ok": False, "error": "no files"}), 400
        batch = svc.batch_analyze(files)
        model_text, model_ok = _run_brain_on_batch(batch)
        return jsonify({
            "ok": True,
            "total": batch.get("total"),
            "ok_count": batch.get("ok_count"),
            "categories": batch.get("categories"),
            "files": [{"name": r.get("name"), "path": r.get("path", r.get("name", "")),
                       "category": r.get("category"),
                       "size_bytes": r.get("size_bytes"), "analysis": r.get("analysis")}
                      for r in batch.get("files", [])],
            "errors": batch.get("errors"),
            "model_output": model_text,
            "model_ok": model_ok,
        })
    except Exception as e:  # noqa: BLE001 — L8
        logging.getLogger(__name__).warning("api/file/batch 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "batch failed", "detail": str(e)[:120]}), 500


@file_bp.route("/api/file/folder", methods=["POST"])
def api_file_folder():
    """文件夹 zip 上传：解压递归收集 → 白名单分流 → 全脑理解 → 回显

    [P571 2026-10-09] 不支持多文件选择的客户端可用 zip 打包整文件夹上传。
    解压路径穿越防护：所有条目强制落在临时目录内（zip slip 防护）。
    """
    import io as _io
    import tempfile as _tf
    import zipfile as _zf
    import os as _os
    try:
        from common.L5_2_services.api.servers.file_access import FileAccessService
        svc = FileAccessService.get_instance()
        if not svc._cfg.get("enabled", True):
            return jsonify({"ok": False, "error": "file_access disabled"}), 503
        f = request.files.get("folder_zip") or request.files.get("file")
        if f is None:
            return jsonify({"ok": False, "error": "zip required"}), 400
        zdata = f.read()
        if not zdata:
            return jsonify({"ok": False, "error": "empty zip"}), 400
        tmp_dir = _tf.mkdtemp(prefix="folder_upload_")
        try:
            with _zf.ZipFile(_io.BytesIO(zdata)) as z:
                collected = []
                for info in z.infolist():
                    if info.is_dir() or not info.filename:
                        continue
                    name = info.filename.replace("\\", "/")
                    if name.startswith("/") or ".." in name.split("/"):
                        continue  # zip slip 防护
                    if len(name) > 1024:
                        continue
                    raw = z.read(info)
                    if not raw:
                        continue
                    collected.append((name, raw))
                if not collected:
                    return jsonify({"ok": False, "error": "zip empty"}), 400
                batch = svc.batch_analyze(collected)
                model_text, model_ok = _run_brain_on_batch(batch)
                return jsonify({
                    "ok": True,
                    "total": batch.get("total"),
                    "ok_count": batch.get("ok_count"),
                    "categories": batch.get("categories"),
                    "files": [{"name": r.get("name"), "path": r.get("path", r.get("name", "")),
                               "category": r.get("category"),
                               "size_bytes": r.get("size_bytes"), "analysis": r.get("analysis")}
                              for r in batch.get("files", [])],
                    "errors": batch.get("errors"),
                    "model_output": model_text,
                    "model_ok": model_ok,
                })
        finally:
            import shutil as _sh
            _sh.rmtree(tmp_dir, ignore_errors=True)
    except Exception as e:  # noqa: BLE001 — L8
        logging.getLogger(__name__).warning("api/file/folder 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "folder failed", "detail": str(e)[:120]}), 500


@file_bp.route("/api/file/export", methods=["GET"])
def api_file_export():
    """分析结果导出：?analysis_id=<uuid>&fmt=md|txt|json"""
    try:
        from common.L5_2_services.api.servers.file_access import FileAccessService
        svc = FileAccessService.get_instance()
        aid = request.args.get("analysis_id", "")
        fmt = (request.args.get("fmt", "md") or "md").lower()
        if fmt not in ("md", "txt", "json"):
            return jsonify({"ok": False, "error": "bad fmt"}), 400
        out = svc.export_result(aid, fmt)
        if out is None:
            return jsonify({"ok": False, "error": "analysis not found"}), 404
        suffix, body = out
        mime = {"md": "text/markdown", "txt": "text/plain", "json": "application/json"}[suffix]
        return Response(body, mimetype=mime)
    except Exception as e:  # noqa: BLE001 — L8
        logging.getLogger(__name__).warning("api/file/export 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "export failed", "detail": str(e)[:120]}), 500


@file_bp.route("/api/file/generate", methods=["POST"])
def api_file_generate():
    """生成文档：JSON {topic, context} → 外部模型 → md 落盘 → {doc_id, size}"""
    try:
        from common.L5_2_services.api.servers.file_access import FileAccessService
        svc = FileAccessService.get_instance()
        data = request.get_json() or {}
        topic = str(data.get("topic", "")).strip()
        context = str(data.get("context", "")).strip()
        if not topic:
            return jsonify({"ok": False, "error": "topic required"}), 400
        out = svc.generate_document(topic, context)
        if out is None:
            return jsonify({"ok": False, "error": "generation unavailable"}), 503
        did, size = out
        return jsonify({"ok": True, "doc_id": did, "size": size})
    except Exception as e:  # noqa: BLE001 — L8
        logging.getLogger(__name__).warning("api/file/generate 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "generate failed", "detail": str(e)[:120]}), 500


@file_bp.route("/api/file/generated", methods=["GET"])
def api_file_generated():
    """生成文档下载：?doc_id=<uuid> → md 内容（doc_id 白名单防穿越）"""
    try:
        from common.L5_2_services.api.servers.file_access import FileAccessService
        svc = FileAccessService.get_instance()
        import re as _re
        doc_id = request.args.get("doc_id", "")
        if not _re.match(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
                         doc_id or ""):
            return jsonify({"ok": False, "error": "bad doc_id"}), 404
        p = os.path.join(svc._generated_dir, f"{doc_id}.md")
        if not os.path.isfile(p):
            return jsonify({"ok": False, "error": "doc not found"}), 404
        with open(p, "r", encoding="utf-8") as f:
            return Response(f.read(), mimetype="text/markdown")
    except Exception as e:  # noqa: BLE001 — L8
        logging.getLogger(__name__).warning("api/file/generated 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "generated failed", "detail": str(e)[:120]}), 500


@file_bp.route("/api/file/dataset", methods=["GET"])
def api_file_dataset():
    """数据包导出：?kind=triple|session|perception|matrix|refined → zip 下载"""
    try:
        from common.L5_2_services.api.servers.file_access import FileAccessService
        svc = FileAccessService.get_instance()
        kind = request.args.get("kind", "")
        out = svc.export_dataset(kind)
        if out is None:
            return jsonify({"ok": False, "error": "dataset not found"}), 404
        fname, body = out
        return Response(body, mimetype="application/zip",
                        headers={"Content-Disposition": f"attachment; filename={fname}"})
    except Exception as e:  # noqa: BLE001 — L8
        logging.getLogger(__name__).warning("api/file/dataset 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "dataset failed", "detail": str(e)[:120]}), 500

# ═══════════════════════════════════════════
# 全脑模型双端对齐与权重包转移（专项 2026-08-21）
#   GET  /api/wholebrain/status  → 对齐状态：电脑侧版本+全脑包清单+（带算力时）匹配决策
#   POST /api/wholebrain/publish → 最新 checkpoint 打包注册进 model_repo（无产物 404 如实）
# 方向：算力大者承载——训练/承载在电脑侧，实际使用在手机侧；手机 ready 时可下载本地。
# 复用：模型仓库下载（/api/models/<id>/download）+ ModelMatching 匹配规则（python 镜像）
# ═══════════════════════════════════════════
