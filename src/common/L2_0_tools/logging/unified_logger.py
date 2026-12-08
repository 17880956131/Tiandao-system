"""天道系统统一日志模块 — 日志树（总日志 + 分日志 + PID 隔离 + 轮转压缩）

替代 100 个文件中各自 logging.basicConfig() 的混乱局面。

日志树结构:
    logs/
      tiandao.log                    # 总日志：汇总全部模块/全部进程
      modules/                       # 分日志：按功能模块段独立文件（细节）
        <模块段>.log                 #   如 common_L4_0_engines.log
      *.log.<N>.gz                   # 轮转压缩备份（backupCount 内 gzip）

多进程隔离:
    - 每条记录带 PID 列（区分同一日志文件中不同进程的写入）
    - 轮转失败退避（SafeRotatingFileHandler，Windows WinError 32 不刷屏）

使用方式:
    from common.L2_0_tools.logging.unified_logger import get_logger
    _logger = get_logger(__name__)
"""

import gzip
import logging
import os
import shutil
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path


def _find_project_root() -> Path:
    """从当前文件向上查找项目根目录"""
    p = Path(__file__).resolve()
    for _ in range(10):
        p = p.parent
        if (p / "scripts" / "start.py").exists() or (p / "setup.py").exists() or (p / "pyproject.toml").exists():
            return p
    # 回退：从路径推算
    return Path(__file__).resolve().parents[5]


_PROJECT_ROOT = _find_project_root()
_LOG_DIR = _PROJECT_ROOT / "logs"
_MODULE_LOG_DIR = _LOG_DIR / "modules"
_IS_CONFIGURED = False
_TREE_CONFIG: dict = {}
# 分日志 handler 缓存：logger 名段 → handler（复用同一文件句柄，避免重复打开）
_MODULE_HANDLERS: dict = {}
# 每个 logger 是否已挂分日志 handler（避免重复挂载）
_LOGGER_WITH_MODULE_HANDLER: set = set()


def _load_tree_config() -> dict:
    """读取日志树配置（configs/systems/logging_tree.yaml，P514）。

    启动早期直接读取（L2 基础工具不依赖 L3 config_router，避免循环依赖）；
    配置缺失/损坏时全部走代码默认值。
    """
    global _TREE_CONFIG
    if _TREE_CONFIG:
        return _TREE_CONFIG
    cfg = {
        "total_log": "logs/tiandao.log",
        "total_max_bytes": 10 * 1024 * 1024,
        "total_backup_count": 5,
        "module_dir": "logs/modules",
        "module_max_bytes": 10 * 1024 * 1024,
        "module_backup_count": 3,
        "compress": True,
        "total_level": "INFO",
        "module_level": "DEBUG",
    }
    try:
        import yaml
        path = _PROJECT_ROOT / "configs" / "systems" / "logging_tree.yaml"
        if path.exists():
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            tree = data.get("logging_tree", {})
            cfg.update({k: v for k, v in tree.items() if v is not None})
    except Exception as e:
        _logger.debug("_load_tree_config 操作失败: %s", e)
    _TREE_CONFIG = cfg
    return cfg


def _module_segment(name: str) -> str:
    """从 logger 名提取模块段（前两段），作为分日志文件名。

    common.L4_0_engines.cognitive.xxx → common_L4_0_engines
    systems.whole_brain_system.xxx     → systems_whole_brain_system
    """
    parts = name.split(".")
    if len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}"
    return name.replace(".", "_") or "root"


def get_logger(name: str) -> logging.Logger:
    """获取统一配置的 logger（日志树：总日志 + 分日志 + 控制台）"""
    global _IS_CONFIGURED

    logger = logging.getLogger(name)

    if not _IS_CONFIGURED:
        _configure_root()

    if not logger.handlers:
        logger.addHandler(_get_file_handler())
        logger.addHandler(_get_console_handler())
        logger.setLevel(logging.DEBUG)

    # 分日志：每个 logger 额外挂模块独立文件（细节——只挂一次）
    if name not in _LOGGER_WITH_MODULE_HANDLER:
        _LOGGER_WITH_MODULE_HANDLER.add(name)
        # _TreeLogger 构造可能已挂分日志（install_log_tree 后）——不重复挂
        if not any(h in _MODULE_HANDLERS.values() for h in logger.handlers):
            module_handler = _get_module_handler(name)
            if module_handler is not None:
                logger.addHandler(module_handler)

    return logger


_configured_root = False


def _configure_root():
    global _configured_root
    if _configured_root:
        return
    _configured_root = True

    _LOG_DIR.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    # 清除已有的默认handler
    root.handlers.clear()
    root.addHandler(_get_file_handler())


def _get_file_handler():
    """总日志 handler：logs/tiandao.log（汇总全部模块+进程，带 PID 列）"""
    cfg = _load_tree_config()
    total_name = cfg["total_log"].replace("logs/", "").replace("\\", "")
    fh = SafeRotatingFileHandler(
        str(_LOG_DIR / total_name),
        maxBytes=int(cfg["total_max_bytes"]),
        backupCount=int(cfg["total_backup_count"]),
        encoding="utf-8",
    )
    fh.setLevel(getattr(logging, str(cfg["total_level"]).upper(), logging.INFO))
    fh.setFormatter(_formatter())
    return fh


def _get_module_handler(name: str):
    """分日志 handler：logs/modules/<模块段>_<pid>.log（每模块段×每进程独立文件）。

    [P561·日志树] 多进程共享 <segment>.log 会跨进程写竞争（覆盖/截断），
    文件名追加当前 PID——总日志 tiandao.log 仍按 PID 列汇总全部进程。
    """
    global _MODULE_HANDLERS
    cfg = _load_tree_config()
    segment = _module_segment(name)
    if segment in _MODULE_HANDLERS:
        return _MODULE_HANDLERS[segment]
    try:
        _MODULE_LOG_DIR.mkdir(parents=True, exist_ok=True)
        mh = SafeRotatingFileHandler(
            str(_MODULE_LOG_DIR / f"{segment}_{os.getpid()}.log"),
            maxBytes=int(cfg["module_max_bytes"]),
            backupCount=int(cfg["module_backup_count"]),
            encoding="utf-8",
        )
        mh.setLevel(getattr(logging, str(cfg["module_level"]).upper(), logging.DEBUG))
        mh.setFormatter(_formatter())
        _MODULE_HANDLERS[segment] = mh
        return mh
    except OSError as exc:
        logging.getLogger(__name__).warning("分日志创建失败 %s: %s", segment, exc)
        return None


def _formatter() -> logging.Formatter:
    """列式格式：时间 | 级别 | PID（进程区分）| 模块 | 消息"""
    return logging.Formatter(
        # [P1035 §17] 追加毫秒：原 datefmt 只到秒，同一秒内的两次执行无法区分
        # （awakening 9 组同秒双执行因此无法定性）。asctime 由 datefmt 生成（秒级），
        # 毫秒由 %(msecs)03d 补齐，不动 datefmt 以保持「日期时间 + 3 位毫秒」结构。
        "%(asctime)s.%(msecs)03d [%(levelname)s] [PID:%(process)d] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _parent_has_same_segment_handler(name: str, segment: str) -> bool:
    """父链中是否有同段分日志 handler（防止 propagate 同文件双写）"""
    parts = name.split(".")
    for i in range(len(parts) - 1, 0, -1):
        parent = logging.getLogger(".".join(parts[:i]))
        for h in parent.handlers:
            if h in _MODULE_HANDLERS.values():
                try:
                    if Path(h.baseFilename).stem == segment:
                        return True
                except Exception:
                    continue
    return False


class _TreeLogger(logging.Logger):
    """日志树 Logger：logging.getLogger() 自动挂分日志 handler（模块文件 + PID 列）。

    仅挂一次；父链已有同段 handler 时跳过（record 经 propagate 到父写一次，避免双写）。
    """

    def __init__(self, name, level=logging.NOTSET):
        super().__init__(name, level)
        try:
            if name and name != "root":
                segment = _module_segment(name)
                if not _parent_has_same_segment_handler(name, segment):
                    mh = _get_module_handler(name)
                    if mh is not None:
                        self.addHandler(mh)
        except Exception as e:
            _logger.debug("__init__ 操作失败: %s", e)


def cleanup_empty_logs() -> int:
    """清理分日志目录中的 0KB 空文件（delay 前遗留/异常残留）。

    幂等：文件被占用（Windows WinError 32）自动跳过，下轮再清。
    与 delay=True 配合：正常路径不再产生空文件，本函数兜底存量/异常。
    """
    cleaned = 0
    try:
        if not _MODULE_LOG_DIR.exists():
            return 0
        for f in _MODULE_LOG_DIR.glob("*.log"):
            try:
                if f.stat().st_size == 0:
                    f.unlink()
                    cleaned += 1
            except OSError:
                continue
    except OSError as e:
        _logger.debug("cleanup_empty_logs 操作失败: %s", e)
    return cleaned


def _start_empty_cleanup_scheduler() -> None:
    """后台守护线程：周期清理空日志文件（幂等，多进程重复无害）。"""
    import threading

    interval = 1800  # 30 分钟

    def _loop():
        while True:
            time.sleep(interval)
            try:
                cleanup_empty_logs()
            except Exception as e:
                _logger.debug("_loop 操作失败: %s", e)

    t = threading.Thread(target=_loop, name="log-empty-cleanup", daemon=True)
    t.start()


def _start_stats_report() -> None:
    """后台线程：启动后生成一次日志活性健康报告（不阻塞启动）。"""
    import threading

    def _run():
        try:
            from common.L2_0_tools.logging.log_stats import generate_report
            generate_report()
        except Exception as e:
            _logger.debug("_run 操作失败: %s", e)

    t = threading.Thread(target=_run, name="log-stats-report", daemon=True)
    t.start()


def install_log_tree() -> None:
    """启动链入口调用：让系统内所有 logging.getLogger() 自动获得日志树能力。

    必须在任何 logging.getLogger() 之前调用（main.py 启动第一行）。

    - setLoggerClass：之后所有 logger 构造时自动挂分日志（logs/modules/<模块段>.log）
    - root 统一列式格式（时间/级别/PID/模块），避免被各处 basicConfig 散装格式覆盖
    - 启动时：建模提取上周期信息（语义压缩）→ 清理旧日志 → 新周期从零；
      周期守护线程兜底空文件清理
    """
    global _IS_CONFIGURED
    logging.setLoggerClass(_TreeLogger)
    _configure_root()
    root = logging.getLogger()
    for h in root.handlers:
        h.setFormatter(_formatter())
    _IS_CONFIGURED = True
    # [P561] 拆分 try：prepare_new_cycle 失败不得连带跳过空日志清理调度器
    # （此前合并 try——建模异常 → 调度器不启动 → 0KB 空文件长期堆积，实测 297 个）
    try:
        from common.L2_0_tools.logging.log_stats import prepare_new_cycle
        prepare_new_cycle()
    except Exception as e:
        _logger.debug("install_log_tree 操作失败: %s", e)
    try:
        _start_empty_cleanup_scheduler()
    except Exception as e:
        _logger.debug("install_log_tree 操作失败: %s", e)


class SafeRotatingFileHandler(RotatingFileHandler):
    """Windows 安全轮转处理器（日志轮转降级 + 备份压缩，L8）。

    Windows 不允许 rename 一个正被其它进程/句柄打开的文件；当并发实例共享同一
    日志文件时，``doRollover`` 抛 ``PermissionError``（WinError 32），标准实现
    会由 logging 在每个 emit 上反复打印 ``--- Logging error ---``（实测单次启动
    刷屏 2216 次，日志文件卡在 10MB 阈值不再轮转）。

    本子类捕获该异常：保持追加写入并进入退避窗口，既不刷屏也不中断日志；
    轮转成功后把旧备份 gzip 压缩（空间节省，日志树保留层）。
    """

    _BACKOFF_SECONDS = 300.0

    def __init__(self, *args, **kwargs):
        # delay=True：构造不创建文件，首次 emit 才 _open（P514 粒度优化，消除 0KB 空日志）
        kwargs.setdefault("delay", True)
        super().__init__(*args, **kwargs)
        self._rollover_backoff_until = 0.0

    def shouldRollover(self, record):
        if time.time() < self._rollover_backoff_until:
            return False
        return super().shouldRollover(record)

    def doRollover(self):
        try:
            super().doRollover()
            self._compress_backups()
        except OSError as exc:  # PermissionError(WinError 32) 等文件占用
            self._rollover_backoff_until = time.time() + self._BACKOFF_SECONDS
            if self.stream:
                try:
                    self.stream.close()
                except OSError as e:
                    _logger.debug("doRollover 操作失败: %s", e)
                self.stream = None
            try:
                self.stream = self._open()
            except OSError as e:
                _logger.debug("doRollover 操作失败: %s", e)
            logging.getLogger(__name__).warning(
                "日志轮转跳过（目标文件被占用，Windows WinError 32），"
                "%.0f 秒后重试；日志继续追加: %s",
                self._BACKOFF_SECONDS, exc,
            )

    def _compress_backups(self):
        """把轮转产生的旧备份 .1/.2/... 压缩为 .gz（尽力而为，失败不中断）"""
        import glob

        try:
            base = self.baseFilename
            for old in glob.glob(f"{base}.*"):
                if old.endswith(".gz"):
                    continue
                try:
                    with open(old, "rb") as src, gzip.open(old + ".gz", "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    os.remove(old)
                except OSError:
                    continue
        except Exception as e:
            _logger.debug("_compress_backups 操作失败: %s", e)


def _get_console_handler():
    # [P-log-encoding] Windows cp936 控制台写中文/emoji 抛 UnicodeEncodeError，
    # logging.raiseExceptions 再抛 → 只剩 "--- Logging error ---" 无头无尾。
    # 重配 stderr 为 utf-8/replace，让真 traceback 能落到 stderr。
    stream = sys.stderr
    if hasattr(stream, "reconfigure"):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception as e:
            _logger.debug("_get_console_handler 操作失败: %s", e)
    ch = logging.StreamHandler(stream)
    ch.setLevel(logging.WARNING)
    ch.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    return ch


def get_log_dir() -> str:
    """获取统一日志目录"""
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    return str(_LOG_DIR)
