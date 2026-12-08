# -*- coding: utf-8 -*-
"""服务发现：UDP 广播监听（手机端自动发现服务器地址 — 地址发现层）

手机端首次启动无网段信息时，向局域网广播 TIANDAO_DISCOVER 魔数；
本监听收到后回包 JSON（服务名 / HTTP 端口 / 局域网 IP / WS 路径），
手机端据此构造 http://<local_ip>:<port>，换 Wi-Fi / 网段 / 公网均无需重打包。

硬约束落地：
  - 配置驱动 + 动态激活（L8）：enabled=false 或端口被占 → 仅日志告警，不崩溃
  - 禁止硬编码：监听端口 / 魔数读 configs/services/thoughts.yaml discovery 段
  - 纯 stdlib（socket），不引入额外依赖；daemon 线程随进程退出
"""
from __future__ import annotations

import json
import logging
import os
import socket
import threading

import yaml

from common.L2_0_tools.path.canon import path_canon

try:
    from common.L4_0_engines.api.core_modules.stream_server_core import _server_logger
    _logger = _server_logger
except Exception:  # noqa: BLE001 — 日志器不可用时回退 stdlib
    _logger = logging.getLogger("tiandao.discovery")

_CONFIG_PATH = path_canon.get_configs_dir("thoughts.yaml")

_DEFAULTS = {
    "enabled": False,
    "udp_port": 7861,
    "magic": "TIANDAO_DISCOVER",
}


def _load_config() -> dict:
    """读取 configs/services/thoughts.yaml 的 discovery 段，异常降级为默认（L8）"""
    cfg = dict(_DEFAULTS)
    try:
        if _CONFIG_PATH.exists():
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            cfg.update(data.get("discovery", {}) or {})
    except Exception as e:  # noqa: BLE001
        _logger.debug("discovery 配置读取失败，使用默认: %s", e)
    return cfg


def _detect_local_ip() -> str:
    """探测本机局域网 IPv4。

    优先 UDP connect 技巧（不发包，仅借路由表取出口 IP，离线也可用）；
    失败则遍历本机 IPv4 接口兜底；最终回退 127.0.0.1。
    """
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
        finally:
            s.close()
    except Exception as e:
        _logger.debug("_detect_local_ip 操作失败: %s", e)
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127."):
                return ip
    except Exception as e:
        _logger.debug("_detect_local_ip 操作失败: %s", e)
    return "127.0.0.1"


_stop = threading.Event()


def _same_subnet(a: str, b: str) -> bool:
    """前 24 位（前 3 段）一致即视为同网段 — 多网卡下据此选可达 IP"""
    try:
        return a.split(".")[:3] == b.split(".")[:3]
    except Exception:  # noqa: BLE001
        return False


def _local_ipv4s() -> list[str]:
    """枚举本机所有 IPv4 接口地址（去重、排除回环）。

    修复：getaddrinfo(gethostname()) 在 Windows 多网卡下只返回部分 IP
    （如只有虚拟网卡 172.17.48.1），导致回包地址手机不可达；
    与 gethostbyname_ex 组合取并集，确保 WLAN/以太网等物理接口不遗漏。
    """
    seen: list[str] = []
    try:
        _host, _aliases, addrs = socket.gethostbyname_ex(socket.gethostname())
        for ip in addrs:
            if ip and not ip.startswith("127.") and ip not in seen:
                seen.append(ip)
    except Exception as e:
        _logger.debug("_local_ipv4s 操作失败: %s", e)
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127.") and ip not in seen:
                seen.append(ip)
    except Exception as e:
        _logger.debug("_local_ipv4s 操作失败: %s", e)
    return seen


def _pick_local_ip_for(peer_ip: str, peer_port: int) -> str:
    """针对探测者 IP/端口，选择本机可达的 IPv4（回包必经的真实源地址）。

    优先级：
      ① UDP connect 到探测者（connect 不发包，仅借路由表定向取出口 IP）—
         回包就是要发给该 peer，此地址必然对手机可达，多网卡下最准；
      ② 遍历本机所有 IPv4 接口，优先与探测者同网段者（WLAN 对 WLAN）；
      ③ 兜底回退 _detect_local_ip()。
    """
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect((peer_ip, peer_port))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
        finally:
            s.close()
    except Exception as e:
        _logger.debug("_pick_local_ip_for 操作失败: %s", e)
    candidates = _local_ipv4s()
    for ip in candidates:
        if _same_subnet(ip, peer_ip):
            return ip
    if candidates:
        return candidates[0]
    return _detect_local_ip()


def _listen(port: int, http_port: int, magic: str) -> None:
    """UDP 监听主循环：收到魔数广播 → 按探测者 IP 选可达地址并回包。绑定失败仅告警。"""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("0.0.0.0", port))
    except OSError as e:
        _logger.warning("服务发现 UDP 监听失败(端口 %s 被占?): %s — 跳过，手机端可用手动地址", port, e)
        return

    _logger.info("服务发现监听中: UDP %s:%s (http_port=%s)", "0.0.0.0", port, http_port)
    sock.settimeout(1.0)
    try:
        while not _stop.is_set():
            try:
                data, addr = sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break
            # 收到任何数据即打印（链路验证用；debug 级别避免生产噪音）
            _logger.debug("服务发现收到 UDP 包 from %s: %r", addr, data[:64])
            if data.strip() == magic.encode("utf-8"):
                # 按探测者 IP/端口动态选择可达地址（多网卡修复），每次回包单独构造
                ip = _pick_local_ip_for(addr[0], addr[1])
                payload = json.dumps({
                    "ok": True,
                    "service": "tiandao",
                    "protocol": 1,
                    "http_port": http_port,
                    "ws_path": "/ws/realtime",
                    "local_ip": ip,
                    "server_id": f"{socket.gethostname()}-{os.getpid()}",
                }, ensure_ascii=False).encode("utf-8")
                try:
                    sock.sendto(payload, addr)
                except OSError as e:
                    _logger.debug("_listen 操作失败: %s", e)
    finally:
        try:
            sock.close()
        except OSError as e:
            _logger.debug("_listen 操作失败: %s", e)


def start_discovery(http_port: int = 7860) -> None:
    """启动 UDP 广播监听（配置驱动，L8 动态激活：失败仅告警不崩溃）"""
    cfg = _load_config()
    if not cfg.get("enabled", False):
        _logger.info("服务发现已关闭（configs/services/thoughts.yaml discovery.enabled=false）")
        return
    port = int(cfg.get("udp_port", 7861))
    magic = str(cfg.get("magic", "TIANDAO_DISCOVER"))
    try:
        thread = threading.Thread(
            target=_listen,
            args=(port, http_port, magic),
            daemon=True,
            name="tiandao-discovery",
        )
        thread.start()
    except Exception as e:  # noqa: BLE001 — 启动失败仅告警
        _logger.warning("服务发现线程启动失败: %s", e)
