# -*- coding: utf-8 -*-
"""虫族协议运行层（SwarmRuntime）— 心跳通道 + 复活引导包 + 镜像分布（P113 接入）

用户诉求（2026-08-18，"先把虫族心跳做完，涉及源代码下沉 + 超压缩量化权重的世代分布"）：
  把 P113 协议层从"纯逻辑状态机"接入真实运行通道，三块：
    1) 心跳通道（信息素广播）：本地文件事件通道（时间戳广播）——L0 真实通道，
       跨机可扩展为 Gossip/HTTP（登记候选）
    2) 复活引导包（源代码下沉）：身份包 + 代码版本指针 + 镜像引用——分布到终端，
       晋升时凭引导包拉起新主体
    3) 权重镜像世代分布（超压缩）：SwarmMirror 量化导出 + 世代登记（completeness
       参与 SwarmProtocol 晋升仲裁打分）

复用不重造：SwarmProtocol（状态机）、SwarmMirror（量化镜像）、RemoteNodeRegistry 心跳
模式（文件时间戳广播为 L0，Gossip 为扩展）。

硬约束：默认关零回归 / 配置驱动 swarm_runtime.yaml / L8 失败跳过不崩 /
        演化权随主体身份走（本层只提供通道与镜像，不改变协议语义）
"""

from __future__ import annotations

import copy
import json
import logging
import os
import time
from typing import Any, Dict, Optional

logger = logging.getLogger("SwarmRuntime")

try:
    import yaml  # 配置驱动（L8：缺 yaml 用缺省）
except Exception as e:  # noqa: BLE001
    logger.warning("swarm_runtime 执行失败: %s", e)
    yaml = None

_TS_FMT = "%Y-%m-%d %H:%M:%S"


def _load_config() -> Dict[str, Any]:
    try:
        path = ""
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            path = _get_cfg("swarm_runtime", required=False) or ""
        except Exception as e:  # noqa: BLE001 — L8 路由不可用时回退直取
            logger.debug("_load_config 执行失败: %s", e)
            path = ""
        if not path:
            root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))
            path = os.path.join(root, "configs", "swarm_runtime.yaml")
        if os.path.exists(path) and yaml is not None:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("swarm_runtime", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("虫族运行层配置加载失败(用缺省): %s", e)
    return {}


def _now() -> str:
    return time.strftime(_TS_FMT)


class SwarmRuntime:
    """虫族协议运行层（心跳通道 / 引导包 / 镜像分布组装，默认关）"""

    def __init__(self, config: Optional[Dict[str, Any]] = None,
                 protocol: Any = None, mirror: Any = None):
        cfg = config if config is not None else _load_config()
        self.ok = bool(cfg.get("enabled", False))
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))
        self.swarm_dir = os.path.join(root, cfg.get("swarm_dir", "data/swarm"))
        self.heartbeat_file = os.path.join(self.swarm_dir, "heartbeat.json")
        self.kit_dir = os.path.join(self.swarm_dir, "kit")
        # 镜像分级备份路径（念头存档目录 / 镜像备份区）——self 持有，测试可注入临时路径
        rel_th = cfg.get("thoughts_archive_dir", "data/thoughts")
        rel_mr = cfg.get("thoughts_mirror_dir", "data/thoughts/mirrors")
        self.thoughts_dir = rel_th if os.path.isabs(rel_th) else os.path.join(root, rel_th)
        self.mirror_archive_dir = rel_mr if os.path.isabs(rel_mr) else os.path.join(root, rel_mr)
        # 新主体收敛池（念头增量合并落盘）
        rel_cg = cfg.get("converge_dir", "data/thoughts/converged")
        self.converge_dir = rel_cg if os.path.isabs(rel_cg) else os.path.join(root, rel_cg)
        self._protocol = protocol
        self._mirror = mirror
        self._stats = {"hb_sent": 0, "hb_observed": 0, "kits": 0,
                       "mirror_exports": 0, "converges": 0}

    # ── 1. 心跳通道（信息素广播，L0 文件事件） ──

    def send_heartbeat(self, primary_id: str, epoch: int = 0) -> bool:
        """主体端广播信息素：写入心跳文件（时间戳广播）。"""
        if not self.ok:
            return False
        try:
            os.makedirs(self.swarm_dir, exist_ok=True)
            payload = {"primary_id": str(primary_id), "epoch": int(epoch),
                       "ts": _now(), "unix": time.time()}
            with open(self.heartbeat_file, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            if self._protocol is not None:
                self._protocol.heartbeat(primary_id, source="runtime")
            self._stats["hb_sent"] += 1
            return True
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("信息素广播失败: %s", str(e)[:100])
            return False

    def poll_heartbeat(self) -> Dict[str, Any]:
        """候选端监听信息素：读心跳文件 → 观察者记录（抑制晋升）。"""
        if not self.ok:
            return {"ok": False, "reason": "disabled"}
        try:
            if not os.path.exists(self.heartbeat_file):
                return {"ok": False, "reason": "无信息素（主体失联候选）"}
            with open(self.heartbeat_file, "r", encoding="utf-8") as f:
                hb = json.load(f) or {}
            if self._protocol is not None and hb.get("primary_id"):
                self._protocol.observe_heartbeat(
                    hb["primary_id"], epoch=int(hb.get("epoch", 0)),
                    source="runtime")
            self._stats["hb_observed"] += 1
            return {"ok": True, **hb}
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("信息素监听失败: %s", str(e)[:100])
            return {"ok": False, "reason": f"{type(e).__name__}"}

    # ── 2. 复活引导包（源代码下沉） ──

    def build_resurrection_kit(self, identity: str, code_version: str,
                               mirror_ref: str = "", notes: str = "") -> Dict[str, Any]:
        """生成复活引导包（分布到终端：身份 + 代码版本指针 + 权重镜像引用）。

        Args:
            identity: 主体身份标识
            code_version: 源代码版本指针（Git commit / 版本号）
            mirror_ref: 权重镜像文件引用（可选，候选节点）
        """
        if not self.ok:
            return {"ok": False, "error": "disabled"}
        try:
            os.makedirs(self.kit_dir, exist_ok=True)
            kit = {
                "kit_id": f"kit_{identity}_{time.strftime('%Y%m%d%H%M%S')}",
                "identity": str(identity),
                "code_version": str(code_version),
                "mirror_ref": str(mirror_ref),
                "created_at": _now(),
                "notes": str(notes),
                "resurrection_flow": [
                    "1 收到主体失联广播（心跳超时+共识确认）",
                    "2 凭本引导包 + 镜像重建主体最小完备集",
                    "3 晋升为新主体并广播信息素（再抑制）",
                ],
            }
            path = os.path.join(self.kit_dir, f"{kit['kit_id']}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(kit, f, ensure_ascii=False, indent=2)
            self._stats["kits"] += 1
            logger.info("复活引导包已生成: %s（代码版本 %s）", path, code_version)
            return {"ok": True, "kit_file": path, "kit": kit}
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("复活引导包生成失败: %s", str(e)[:100])
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    # ── 3. 权重镜像世代分布（超压缩，委托 SwarmMirror） ──

    def export_weight_mirror(self, checkpoint_path: str, gen: Any = None,
                             bits: Optional[int] = None) -> Dict[str, Any]:
        """导出超压缩量化权重镜像并登记世代（候选节点晋升重建用）。"""
        if not self.ok:
            return {"ok": False, "error": "disabled"}
        if self._mirror is None:
            try:
                from common.L4_0_engines.cognitive.swarm_mirror import SwarmMirror
                self._mirror = SwarmMirror()
            except Exception as e:  # noqa: BLE001 — L8
                return {"ok": False, "error": f"SwarmMirror 不可用: {e}"}
        r = self._mirror.export_mirror(checkpoint_path, gen=gen, bits=bits)
        if r.get("ok"):
            self._stats["mirror_exports"] += 1
        return r

    def load_weight_mirror(self, mirror_path: str) -> Dict[str, Any]:
        """解量化重建权重（晋升时用）。"""
        if not self.ok:
            return {"ok": False, "error": "disabled"}
        if self._mirror is None:
            try:
                from common.L4_0_engines.cognitive.swarm_mirror import SwarmMirror
                self._mirror = SwarmMirror()
            except Exception as e:  # noqa: BLE001 — L8
                return {"ok": False, "error": f"SwarmMirror 不可用: {e}"}
        return self._mirror.load_mirror(mirror_path)

    # ── 3.5 镜像分级备份（data/thoughts/ 扩展：权重存档服务端，念头只登记指针） ──

    def _mirror_to_thoughts(self) -> Any:
        """镜像存档用 SwarmMirror 实例（mirror_dir → 分级备份区）。"""
        from common.L4_0_engines.cognitive.swarm_mirror import SwarmMirror
        return SwarmMirror({"enabled": True, "mirror_dir": self.mirror_archive_dir})

    def archive_mirror(self, device_id: str, checkpoint_path: str,
                       gen: Any = None, bits: Optional[int] = None) -> Dict[str, Any]:
        """镜像分级备份：权重超压缩存档到 data/thoughts/mirrors/，
        并在念头存档 {device_id}.json 登记 mirror_ref 指针（念头不持权重）。

        分层语义：引导包（KB 级）分布全终端；完整镜像（超压缩）仅服务端存档区，
        念头只登记引用——手机装不下全量 + 源码/权重泄密面最小。
        """
        if not self.ok:
            return {"ok": False, "error": "disabled"}
        try:
            mirror = self._mirror_to_thoughts()
            r = mirror.export_mirror(checkpoint_path, gen=gen, bits=bits)
            if not r.get("ok"):
                return r
            # 念头存档登记 mirror_ref（指针；念头 JSON 由 thoughts.py 管理，此处只增字段）
            thought_path = os.path.join(self.thoughts_dir, f"{device_id}.json")
            ref = {
                "mirror_ref": os.path.basename(r["mirror_file"]),
                "gen": r["gen"], "bits": r["bits"],
                "ratio": r["ratio"], "mirror_size": r["mirror_size"],
                "archived_at": _now(),
            }
            if os.path.exists(thought_path):
                try:
                    with open(thought_path, "r", encoding="utf-8") as f:
                        thought = json.load(f) or {}
                    thought["mirror_ref"] = ref
                    with open(thought_path, "w", encoding="utf-8") as f:
                        json.dump(thought, f, ensure_ascii=False, indent=2)
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("念头登记 mirror_ref 失败(镜像仍已存档): %s", str(e)[:100])
            r["thought_ref"] = ref
            self._stats["mirror_exports"] += 1
            logger.info("镜像分级备份完成 device=%s gen=%s（%s，念头已登记指针）",
                        device_id, r["gen"], os.path.basename(r["mirror_file"]))
            return r
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("镜像分级备份失败: %s", str(e)[:120])
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def restore_mirror(self, device_id: str) -> Dict[str, Any]:
        """镜像分级恢复：按念头存档的 mirror_ref 读超压缩镜像 → 解量化重建权重。

        新主体晋升重建用——凭念头登记的指针取镜像，不搬全量源码/权重到终端。
        """
        if not self.ok:
            return {"ok": False, "error": "disabled"}
        try:
            thought_path = os.path.join(self.thoughts_dir, f"{device_id}.json")
            if not os.path.exists(thought_path):
                return {"ok": False, "error": f"念头存档不存在: {device_id}"}
            with open(thought_path, "r", encoding="utf-8") as f:
                thought = json.load(f) or {}
            ref = thought.get("mirror_ref")
            if not ref or not ref.get("mirror_ref"):
                return {"ok": False, "error": f"念头 {device_id} 未登记镜像指针"}
            mirror = self._mirror_to_thoughts()
            mirror_path = os.path.join(mirror.mirror_dir, ref["mirror_ref"])
            return mirror.load_mirror(mirror_path)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("镜像分级恢复失败: %s", str(e)[:120])
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    # ── 3.6 新主体收敛合并（念头增量收敛回主体，服务端闭环） ──

    def converge_thoughts(self, new_primary_id: str) -> Dict[str, Any]:
        """新主体收敛合并：收集全部念头存档的未回写增量包，合并到主体侧收敛池。

        语义（一核多念"增量沉淀与存档分离"）：
          - 念头 increments（written=False）= 终端待回写差量（会话增量/状态增量）
          - 新主体晋升后调用本方法 → 各念头增量包合并到 data/thoughts/converged/{primary}.jsonl
          - 合并后标记 written=True（已收敛，不重复）
          - 收敛产物可被记忆回写（MatrixBridge 增量通道）/训练管线消费（登记候选）

        幂等：written=True 的增量不重复收敛（重复调用零新增）。
        硬约束：默认关 / L8 单念头失败跳过 / 配置驱动（converge_dir）。
        """
        if not self.ok:
            return {"ok": False, "error": "disabled"}
        try:
            os.makedirs(self.converge_dir, exist_ok=True)
            out_path = os.path.join(self.converge_dir, f"{new_primary_id}.jsonl")
            collected = 0
            rows = []
            # 扫描全部念头存档（{device_id}.json）
            for fname in sorted(os.listdir(self.thoughts_dir)):
                if not fname.endswith(".json") or fname.startswith("devices"):
                    continue
                device_id = fname[:-5]
                thought_path = os.path.join(self.thoughts_dir, fname)
                try:
                    with open(thought_path, "r", encoding="utf-8") as f:
                        thought = json.load(f) or {}
                    pending = [inc for inc in (thought.get("increments") or [])
                               if not inc.get("written", False)]
                    if not pending:
                        continue
                    # 收敛产物=收敛时快照（深拷贝：随后源增量标记 written=True 不污染产物）
                    row = {
                        "device_id": device_id,
                        "generation": thought.get("generation", 1),
                        "increments": copy.deepcopy(pending),
                        "converged_at": _now(),
                        "primary_id": str(new_primary_id),
                    }
                    rows.append(row)
                    collected += len(pending)
                    # 标记已收敛（增量沉淀与存档分离：增量已合并，存档留标记）
                    for inc in (thought.get("increments") or []):
                        if not inc.get("written", False):
                            inc["written"] = True
                    with open(thought_path, "w", encoding="utf-8") as f:
                        json.dump(thought, f, ensure_ascii=False, indent=2)
                except Exception as e:  # noqa: BLE001 — L8 单念头失败跳过
                    logger.warning("收敛念头 %s 失败(跳过): %s", device_id, str(e)[:100])
            if rows:
                with open(out_path, "a", encoding="utf-8") as f:
                    for r in rows:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
            self._stats["converges"] += 1
            logger.info("新主体收敛合并 primary=%s：%d 念头增量已收敛（%d 条）",
                        new_primary_id, len(rows), collected)
            return {"ok": True, "primary_id": str(new_primary_id),
                    "converged_devices": len(rows),
                    "converged_increments": collected,
                    "output": out_path}
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("新主体收敛合并失败: %s", str(e)[:120])
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        mirror_report = {}
        if self._mirror is not None:
            try:
                mirror_report = self._mirror.get_report()
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("get_activation_report 执行失败: %s", e)
        return {
            "module": "SwarmRuntime (P113 虫族运行层)",
            "ok": self.ok, "swarm_dir": self.swarm_dir,
            "stats": dict(self._stats),
            "heartbeat_channel": "file-event (L0)",
            "mirror": mirror_report,
        }


__all__ = ["SwarmRuntime"]
