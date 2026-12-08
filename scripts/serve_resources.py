# -*- coding: utf-8 -*-
"""P74 资源监控页 — 正式服务脚本

访问：
  http://127.0.0.1:5060/resources        监控页
  http://127.0.0.1:5060/api/resources    数据源 JSON

说明：
  - 只注册 Flask 路由，不做系统重初始化（避免 chat.py 全量启动开销）
  - L8 优雅降级：brain 路由整体注册失败时，仅注册资源监控两条路由
  - 端口可用环境变量 TIANDAO_RESOURCES_PORT 覆盖（默认 5060）

【日志行为说明（2026-10-04 缺陷排查结论）】
  resources_monitor.log 是 Flask 开发服务器的请求/启动日志，不是周期指标日志：
  - 它只记录三类内容：启动信息、每条 HTTP 请求（Werkzeug access log）、异常错误。
  - ResourceMeter 本身是被动按需计量（无后台线程/定时器/心跳循环），
    资源数据只在 /api/resources 被访问时才计算并落盘到
    data/cache/resources_usage.jsonl（账本 JSONL），不写本日志。
  - 因此"启动段之后无持续记录"是设计行为：没有浏览器访问 5060 端口、没有
    异常时，日志自然没有新行；进程退出（关机/杀进程）后日志停在最后一条
    启动记录也属正常。判断资源监控是否在工作，应查
    data/cache/resources_usage.jsonl 的 LastWriteTime，而非本日志的增长。

自动启动：由计划任务 Tiandao-P74-ResourcesMonitor 在登录时拉起（ONLOGON）
联动文档：docs/design/P74_资源消耗计量反馈与限额告警专项方案.md
"""
import os
import sys
import logging

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
for _p in (_ROOT, os.path.join(_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from flask import Flask, jsonify  # noqa: E402

# pythonw.exe 无窗口模式下 stdout/stderr 为 None：重定向到文件，避免任何 print 崩溃
_HEADLESS = sys.stdout is None or sys.stderr is None
if _HEADLESS:
    _log_dir = os.path.join(_ROOT, "logs")
    os.makedirs(_log_dir, exist_ok=True)
    sys.stdout = open(os.path.join(_log_dir, "resources_monitor_stdout.log"),
                      "a", encoding="utf-8")
    sys.stderr = open(os.path.join(_log_dir, "resources_monitor_stderr.log"),
                      "a", encoding="utf-8")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(
            os.path.join(_log_dir, "resources_monitor.log"), encoding="utf-8")],
    )
else:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
logger = logging.getLogger("serve_resources")

PORT = int(os.environ.get("TIANDAO_RESOURCES_PORT", "5060"))
HOST = os.environ.get("TIANDAO_RESOURCES_HOST", "127.0.0.1")


def _register_resource_routes(app):
    """仅资源监控两条路由（brain 整体注册失败时的降级路径，L8）"""
    from common.L4_0_engines.cognitive.resource_meter import ResourceMeter  # noqa: E402

    @app.route("/api/resources", methods=["GET"])
    def handle_resources():
        try:
            m = ResourceMeter.get_instance()
            if m is None or not getattr(m, "ok", False):
                return jsonify({"ok": False, "degraded": True,
                                "reason": getattr(m, "failed_reason", "计量不可用")}), 200
            return jsonify(m.summary())
        except Exception as e:  # noqa: BLE001 — 监控页降级不阻断
            logger.error("/api/resources 异常: %s", e, exc_info=True)
            return jsonify({"ok": False, "degraded": True,
                            "error": f"资源计量不可用: {e}"}), 200

    @app.route("/resources")
    def handle_resources_page():
        from flask import send_from_directory  # noqa: E402
        web_dir = os.path.join(_ROOT, "client", "web")
        return send_from_directory(web_dir, "resources.html")


def main():
    app = Flask(__name__)
    try:
        from common.L5_2_services.api.servers.brain import register_brain_routes  # noqa: E402
        register_brain_routes(app)
        logger.info("已注册完整 brain 路由（think/models/brand/resources）")
    except Exception as e:  # noqa: BLE001 — L8 降级，日志不中断
        logger.warning("brain 路由注册失败(%s)，降级为仅资源监控路由", e)
        _register_resource_routes(app)

    logger.info("P74 资源监控页: http://%s:%s/resources", HOST, PORT)
    logger.info("数据源 JSON:   http://%s:%s/api/resources", HOST, PORT)
    app.run(host=HOST, port=PORT, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
