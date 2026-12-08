"""
天道系统 - 真人数字人 API 服务 (5051端口)
Wav2Lip + PyTorch 推理，支持 Intel Arc / CPU
"""
import os
import sys
import tempfile
import uuid
import time
from flask import Flask, request, jsonify, send_file
from gevent import pywsgi

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..", "services", "avatar"))
from wav2lip_infer import Wav2LipInferencer

app = Flask(__name__)
_inferencer = None
_output_dir = os.path.join(os.path.dirname(__file__), "..", "..", "..", "services", "avatar", "output")

# [P515] 自动分配标签：数字人生成请求自动打标为任务（任务存在 → 活动层降频让资源）
try:
    from common.L4_0_engines.infra.activity_task_scheduler import install_user_task_scope
    install_user_task_scope(app)
except Exception as e:
    _logger.debug("模块操作失败: %s", e)

# 模型权重路径（从 ModelScope 下载）
_CHECKPOINT = os.path.join(os.path.dirname(__file__), "..", "..", "..", "tmp", "modelscope_test", "wav2lip.pth")
_FACE = os.path.join(os.path.dirname(__file__), "..", "..", "..", "services", "avatar", "models", "face.png")


import logging
_logger = logging.getLogger(__name__)
def get_inferencer():
    global _inferencer
    os.makedirs(_output_dir, exist_ok=True)
    if _inferencer is None:
        _inferencer = Wav2LipInferencer(_CHECKPOINT, _FACE, device="cpu")
    return _inferencer


@app.route("/api/avatar/health", methods=["GET"])
def health():
    try:
        inf = get_inferencer()
        return jsonify({"status": "ok", "engine": "wav2lip-pytorch", "device": "cpu"})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route("/api/avatar/generate", methods=["POST"])
def generate():
    """生成嘴部同步视频
    输入: multipart/form-data, 字段 audio (wav文件)
    输出: mp4 视频文件
    """
    if "audio" not in request.files:
        return jsonify({"error": "缺少 audio 字段"}), 400

    audio_file = request.files["audio"]
    tmp_audio = tempfile.mktemp(suffix=".wav")
    audio_file.save(tmp_audio)

    output_name = f"avatar_{uuid.uuid4().hex[:8]}.mp4"
    output_path = os.path.join(_output_dir, output_name)

    try:
        t0 = time.time()
        inf = get_inferencer()
        inf.generate(tmp_audio, output_path)
        elapsed = time.time() - t0
        print(f"[Avatar] generated in {elapsed:.2f}s -> {output_name}")
        return send_file(output_path, mimetype="video/mp4", as_attachment=True, download_name=output_name)
    except Exception as e:
        print(f"[Avatar] error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(tmp_audio):
            os.unlink(tmp_audio)


@app.route("/api/avatar/video/<filename>", methods=["GET"])
def get_video(filename):
    filepath = os.path.join(_output_dir, filename)
    if not os.path.exists(filepath):
        return jsonify({"error": "视频不存在"}), 404
    return send_file(filepath, mimetype="video/mp4")


if __name__ == "__main__":
    port = int(os.environ.get("AVATAR_PORT", 5051))
    print(f"[Avatar] starting on port {port}...")
    # 按 launch_gate 配置接线命中计数 + url_map 快照（启动空计数，退出刷新）；未配置即 no-op
    try:
        from common.L5_2_services.api.servers.chat_helpers import (
            wire_gate_url_map_evidence)
        wire_gate_url_map_evidence(app, "avatar_app")
    except Exception as _e:  # noqa: BLE001 — L8: 快照失败不影响主服务
        _logger.debug("url_map 快照生成跳过(L8 不阻断服务): %s", _e)
    server = pywsgi.WSGIServer(("0.0.0.0", port), app)
    server.serve_forever()
