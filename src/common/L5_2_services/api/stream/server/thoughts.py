# -*- coding: utf-8 -*-
"""终端念头协议 + 设备授权（阶段1 服务端）

一核多念：每个手机终端 = 核心派生的一个念头（注意力探针），可回收（长期存档）。
本模块提供服务端侧念头协议端点 + 设备+用户两级授权，核心意识唯一在核心。

端点：
  POST /api/device/register    用户token → 设备 token（绑定 device_id + user_id，自动注册）
  POST /api/device/revoke      撤销设备（= 撤销念头存档访问）
  POST /api/thought/derive     设备 token → 念头实例（首次派生 = 第一代）
  POST /api/thought/heartbeat  心跳续期（超时 → 挂起）
  POST /api/thought/archive    正常回收（存档，不销毁）
  POST /api/thought/resurrect  重新接入装载（复活）

接入方式（账号体系，无配对码）：
  1. 手机端先注册/登录账号（/api/user/register 或 /api/user/login）拿用户 token
  2. 再用用户 token 调 /api/device/register 自动注册本设备，换设备 token
  3. 设备 token 用于全部念头协议端点

硬约束落地：
  - 配置驱动 + 动态激活（L8）：enabled=false 时全部端点返回 disabled，零回归
  - 禁止硬编码：存档目录/容量上限/超时/有效期全部读 configs/services/thoughts.yaml
  - 客户端不触碰权重/记忆：念头只存状态包 + 增量包，不载入任何模型权重
"""
from __future__ import annotations

import json
import os
import time
import uuid
import threading

import yaml
from flask import request, jsonify

from common.L2_0_tools.path.canon import path_canon
from common.L4_0_engines.api.core_modules.stream_server_core import app, _server_logger
from common.L5_2_services.api.stream.server.mobile_ws import (
    _get_model_status, _get_system_status,
)

logger = _server_logger

# ═══════════════════════════════════════════════════════
# 配置加载（配置驱动，读 configs/services/thoughts.yaml）
# ═══════════════════════════════════════════════════════
_CONFIG_PATH = path_canon.get_configs_dir("thoughts.yaml")
_LOCK = threading.Lock()          # 文件读写锁（Flask threaded=True 需线程安全）


import logging
_logger = logging.getLogger(__name__)
def _load_config() -> dict:
    """读取 configs/services/thoughts.yaml 的 thoughts 段，异常降级为默认配置"""
    default = {
        "enabled": False,
        "archive_dir": "data/thoughts",
        "devices_file": "data/thoughts/devices.json",
        "archive_max_generations": 10,
        "heartbeat_timeout_seconds": 120,
        "device_token_ttl_days": 30,
    }
    try:
        if _CONFIG_PATH.exists():
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            default.update(cfg.get("thoughts", {}) or {})
    except Exception as e:  # noqa: BLE001 — 配置读取失败降级默认（L8）
        logger.debug("thoughts 配置读取失败，使用默认: %s", e)
    return default


def _archive_dir() -> str:
    """存档目录绝对路径（经 path_canon 解析，禁止硬编码）"""
    cfg = _load_config()
    return str(path_canon.resolve_path(cfg.get("archive_dir", "data/thoughts")))


def _devices_path() -> str:
    """设备注册索引文件绝对路径"""
    cfg = _load_config()
    return str(path_canon.resolve_path(cfg.get("devices_file", "data/thoughts/devices.json")))


def _thought_path(device_id: str) -> str:
    """某设备的念头存档文件绝对路径"""
    return os.path.join(_archive_dir(), f"{device_id}.json")


# ═══════════════════════════════════════════════════════
# 持久化：设备注册 + 念头存档（JSON + 线程锁）
# ═══════════════════════════════════════════════════════
def _read_json(path: str, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _write_json(path: str, data) -> bool:
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        logger.debug("写 JSON 失败 %s: %s", path, e)
        return False


def _load_devices() -> dict:
    return _read_json(_devices_path(), {})


def _save_devices(devices: dict) -> bool:
    return _write_json(_devices_path(), devices)


def _load_thought(device_id: str) -> dict:
    return _read_json(_thought_path(device_id), None)


def _save_thought(device_id: str, thought: dict) -> bool:
    return _write_json(_thought_path(device_id), thought)


# ═══════════════════════════════════════════════════════
# 设备授权
# ═══════════════════════════════════════════════════════
def _make_token() -> str:
    return uuid.uuid4().hex + uuid.uuid4().hex


def _authenticate_device() -> tuple:
    """从 Authorization 头提取并校验设备 token。

    返回 (ok, device_id_or_err)。校验：token 存在、未撤销、未过期。
    """
    cfg = _load_config()
    if not cfg.get("enabled", False):
        return False, "thoughts disabled"

    auth = request.headers.get("Authorization", "")
    token = auth[7:] if auth.startswith("Bearer ") else auth
    if not token:
        return False, "missing device token"

    with _LOCK:
        devices = _load_devices()
        for did, d in devices.items():
            if d.get("token") == token:
                if d.get("revoked", False):
                    return False, "device revoked"
                expires = d.get("expires_at", 0)
                if expires and expires < time.time():
                    return False, "device token expired"
                return True, did
    return False, "invalid device token"


# ═══════════════════════════════════════════════════════
# 念头生命周期核心
# ═══════════════════════════════════════════════════════
def _now() -> float:
    return time.time()


def _new_thought(device_id: str, user_id: str, device_name: str) -> dict:
    """首次派生：第一代念头"""
    t = _now()
    return {
        "device_id": device_id,
        "user_id": user_id,
        "device_name": device_name,
        "generation": 1,
        "status": "running",            # running | suspended | archived
        "state_pack": {                  # 状态包（念头=注意力探针，只持指针不持权重）
            "context": {},
            "perception_summary": {},
            "matrix_view": {},
            "memory_index": [],          # 记忆索引指针（只指不搬）
        },
        "increments": [],                # 增量包（回写核心记忆的差量，带已回写标记）
        "timeline": [{"event": "derive", "at": t}],
        "created_at": t,
        "updated_at": t,
    }


# ═══════════════════════════════════════════════════════
# 路由
# ═══════════════════════════════════════════════════════
@app.route('/api/device/register', methods=['POST'])
def device_register():
    """用户token → 设备 token（账号体系，无配对码）。

    校验用户token（复用 user_auth.UserAuth），按 (user_id, device_name)
    创建或复用设备记录。同一账号同一设备名幂等：重复注册返回同一设备。
    """
    cfg = _load_config()
    if not cfg.get("enabled", False):
        return jsonify({"ok": False, "error": "thoughts disabled"}), 503

    auth = request.headers.get("Authorization", "")
    user_token = auth[7:] if auth.startswith("Bearer ") else auth
    if not user_token:
        return jsonify({"ok": False, "error": "缺少用户 token，请先登录"}), 401

    # 校验用户 token
    try:
        from common.L5_2_services.api.user_auth import UserAuth
        user = UserAuth.verify_token(user_token)
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": f"用户体系不可用: {e}"}), 500
    if not user:
        return jsonify({"ok": False, "error": "用户 token 无效或已过期，请重新登录"}), 401

    data = request.get_json(silent=True) or {}
    device_name = (data.get("device_name") or "").strip() or "默认设备"
    user_id = str(user.get("username") or user.get("id") or "user")

    with _LOCK:
        devices = _load_devices()
        # 幂等：同一用户同一设备名复用已有记录
        for did, d in devices.items():
            if d.get("user_id") == user_id and d.get("device_name") == device_name:
                if not d.get("revoked", False):
                    return jsonify({
                        "ok": True,
                        "device_id": did,
                        "token": d.get("token"),
                        "user_id": user_id,
                        "device_name": d.get("device_name"),
                        "reused": True,
                    })

        device_id = uuid.uuid4().hex[:16]
        token = _make_token()
        ttl = int(cfg.get("device_token_ttl_days", 30))
        devices[device_id] = {
            "device_id": device_id,
            "token": token,
            "user_id": user_id,
            "device_name": device_name,
            "paired_at": _now(),
            "expires_at": _now() + ttl * 24 * 3600,
            "revoked": False,
        }
        _save_devices(devices)

    return jsonify({
        "ok": True,
        "device_id": device_id,
        "token": token,
        "user_id": user_id,
        "device_name": device_name,
        "reused": False,
        "token_ttl_days": ttl,
    })


@app.route('/api/device/revoke', methods=['POST'])
def device_revoke():
    """撤销设备（= 撤销该设备念头的存档访问）"""
    ok, ident = _authenticate_device()
    if not ok:
        return jsonify({"ok": False, "error": ident}), 401
    with _LOCK:
        devices = _load_devices()
        if ident in devices:
            devices[ident]["revoked"] = True
            _save_devices(devices)
    return jsonify({"ok": True, "device_id": ident})


@app.route('/api/thought/derive', methods=['POST'])
def thought_derive():
    """念头派生：设备 token → 念头实例。首次派生=第一代；已存在则复活续代。"""
    ok, ident = _authenticate_device()
    if not ok:
        return jsonify({"ok": False, "error": ident}), 401

    data = request.get_json(silent=True) or {}
    device_name = (data.get("device_name") or "").strip()

    with _LOCK:
        devices = _load_devices()
        dev = devices.get(ident, {})
        user_id = dev.get("user_id", "")

        thought = _load_thought(ident)
        if thought is None:
            thought = _new_thought(ident, user_id, device_name or dev.get("device_name", ""))
        else:
            # 复活续代（存档中再次接入）
            thought["generation"] = int(thought.get("generation", 0)) + 1
            thought["status"] = "running"
            thought["device_name"] = device_name or thought.get("device_name", "")
            thought["updated_at"] = _now()
            thought.setdefault("timeline", []).append({"event": "resurrect", "at": _now()})
        _save_thought(ident, thought)

    return jsonify({
        "ok": True,
        "device_id": ident,
        "generation": thought["generation"],
        "status": thought["status"],
        "state_pack": thought.get("state_pack", {}),
        "timeline": thought.get("timeline", []),
    })


@app.route('/api/thought/heartbeat', methods=['POST'])
def thought_heartbeat():
    """心跳续期：更新念头存活时间戳；可上报轻量状态包增量。"""
    ok, ident = _authenticate_device()
    if not ok:
        return jsonify({"ok": False, "error": ident}), 401

    data = request.get_json(silent=True) or {}
    with _LOCK:
        thought = _load_thought(ident)
        if thought is None:
            return jsonify({"ok": False, "error": "念头不存在，请先派生"}), 404
        thought["updated_at"] = _now()
        thought["status"] = "running"
        # 轻量状态包合并（手机端上报，不触碰权重/记忆）
        if isinstance(data.get("state_pack"), dict):
            thought["state_pack"].update(data["state_pack"])
        _save_thought(ident, thought)

    return jsonify({
        "ok": True,
        "device_id": ident,
        "generation": thought.get("generation", 1),
        "status": thought["status"],
    })


@app.route('/api/thought/archive', methods=['POST'])
def thought_archive():
    """正常回收：念头存档（休眠体），不销毁；增量包标记待回写。"""
    ok, ident = _authenticate_device()
    if not ok:
        return jsonify({"ok": False, "error": ident}), 401

    data = request.get_json(silent=True) or {}
    with _LOCK:
        thought = _load_thought(ident)
        if thought is None:
            return jsonify({"ok": False, "error": "念头不存在"}), 404
        thought["status"] = "archived"
        thought["updated_at"] = _now()
        # 回收时带上的增量包（手机端本地工作产物，标记待回写核心）
        if isinstance(data.get("increments"), list):
            for inc in data["increments"]:
                inc.setdefault("written", False)
            thought["increments"].extend(data["increments"])
        thought.setdefault("timeline", []).append({"event": "archive", "at": _now()})
        _save_thought(ident, thought)

    return jsonify({
        "ok": True,
        "device_id": ident,
        "status": "archived",
        "generation": thought.get("generation", 1),
        "increments_count": len(thought.get("increments", [])),
    })


@app.route('/api/thought/resurrect', methods=['POST'])
def thought_resurrect():
    """复活：重新接入装载存档（同设备 token 再次接入）"""
    ok, ident = _authenticate_device()
    if not ok:
        return jsonify({"ok": False, "error": ident}), 401

    with _LOCK:
        thought = _load_thought(ident)
        if thought is None:
            return jsonify({"ok": False, "error": "无存档，请先派生"}), 404
        thought["status"] = "running"
        thought["updated_at"] = _now()
        thought.setdefault("timeline", []).append({"event": "resurrect", "at": _now()})
        _save_thought(ident, thought)

    return jsonify({
        "ok": True,
        "device_id": ident,
        "generation": thought.get("generation", 1),
        "status": "running",
        "state_pack": thought.get("state_pack", {}),
    })


# ═══════════════════════════════════════════════════════
# 智能体三件套（2026-08-21，参考 OpenMinis 架构模式，GPL 不复制代码）
#  1) 技能触发   POST /api/thought/skill       —— 念头调用服务端系统能力
#  2) 事件推送   POST /api/thought/events/pull —— 服务端→念头事件（免轮询状态）
#  3) 设备工具   POST /api/thought/tools       —— 传感器/设备暴露为工具
# 全部：配置驱动 + 设备授权 + 线程锁 + L8 降级（缺依赖返回降级结果，不崩）
# ═══════════════════════════════════════════════════════
import collections

# ── 技能注册表（配置驱动：读 configs/services/skill_orchestration.yaml，不硬编码）──
def _load_skill_registry() -> set:
    """读取技能编排注册表中的技能名（skill_required）"""
    names: set = set()
    try:
        p = None
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            p = _get_cfg("skill_orchestration", required=False)
        except Exception:  # noqa: BLE001 — 路由不可用 → 回退旧路径（L8）
            p = None
        if not p:
            p = path_canon.get_configs_dir("skill_orchestration.yaml")
        if p and os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            for orch in (cfg.get("orchestrations") or {}).values():
                for feat in orch.get("features") or []:
                    if feat.get("skill_required"):
                        names.add(feat["skill_required"])
                for sk in orch.get("skills") or []:
                    if isinstance(sk, str):
                        names.add(sk)
                    elif isinstance(sk, dict) and sk.get("name"):
                        names.add(sk["name"])
    except Exception as e:  # noqa: BLE001 — L8
        logger.debug("技能注册表读取失败: %s", e)
    return names


# 服务端系统能力处理器（念头可调用的基础能力；agent Skill 环境在 Agent 层）
def _skill_memory_retrieve(**kw) -> dict:
    """记忆检索技能：MemoryRecall().recall（复用已有组件，L8 降级）"""
    try:
        from common.L4_0_engines.cognitive.memory_recall import MemoryRecall
        goal = kw.get("goal", "")
        top_k = int(kw.get("top_k", 3) or 3)
        if not goal:
            return {"unavailable": True, "reason": "goal 必填"}
        recalled = MemoryRecall().recall(goal=goal, top_k=top_k)
        return {"recalled": recalled if isinstance(recalled, list) else []}
    except Exception as e:  # noqa: BLE001 — L8
        return {"unavailable": True, "reason": str(e)[:100]}


def _skill_training_status(**kw) -> dict:
    """训练状态技能：读统一训练图配置登记（不实例化模型，L8 降级）"""
    try:
        from common.L2_0_tools.path.canon import path_canon as _pc
        import yaml as _yaml
        p = _pc.get_configs_dir("brain_trainable_components.yaml")
        cfg = {}
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                cfg = _yaml.safe_load(f) or {}
        comps = cfg.get("components", {}) or {}
        enabled = {n for n, s in comps.items() if s.get("enabled", True)}
        return {"registered_components": len(comps),
                "enabled_components": len(enabled),
                "regions": sorted({str(s.get("region", "")) for s in comps.values()
                                   if s.get("region")})}
    except Exception as e:  # noqa: BLE001 — L8
        return {"unavailable": True, "reason": str(e)[:100]}


_SKILL_HANDLERS = {
    "system_status": lambda **kw: _get_system_status(),
    "model_status": lambda **kw: _get_model_status(),
    "memory_retrieve": _skill_memory_retrieve,
    "training_status": _skill_training_status,
}

# ── 技能/工具参数 Schema（执行能力·字节级语法约束）
# 参考 needle agent/tools.py 的 Field 约束集（type/min/max/length/pattern/enum）。
# 服务端在分发前先按 schema 校验 args，坏参返回可读错误，不让处理器崩溃或静默错行为。
# L8：schema 缺失时跳过校验（放行），降级为旧行为，零回归。
_SKILL_SCHEMAS = {
    "system_status": {"type": "object", "properties": {}, "required": []},
    "model_status": {"type": "object", "properties": {}, "required": []},
    "training_status": {"type": "object", "properties": {}, "required": []},
    "memory_retrieve": {
        "type": "object",
        "properties": {
            "goal": {"type": "string", "minLength": 1, "description": "检索目标/关键词"},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
        },
        "required": ["goal"],
    },
}

_TOOL_SCHEMAS = {
    "bluetooth": {"type": "object", "properties": {}, "required": []},
    "camera": {"type": "object", "properties": {}, "required": []},
    "microphone": {"type": "object", "properties": {}, "required": []},
}


def _check_value(name: str, val, spec: dict, errors: dict) -> None:
    """按字段 spec 校验单个值（needle Field 约束子集：type/min/max/length/pattern/enum）"""
    _type_map = {"string": str, "integer": int, "number": (int, float),
                 "boolean": bool, "array": list, "object": dict}
    t = spec.get("type")
    if t in _type_map and not isinstance(val, _type_map[t]):
        errors[name] = f"应为 {t}，实际 {type(val).__name__}"
        return
    if t == "integer" and isinstance(val, bool):
        errors[name] = "应为 integer，实际 bool"
        return
    if isinstance(val, bool):
        return
    if isinstance(val, (int, float)):
        if spec.get("minimum") is not None and val < spec["minimum"]:
            errors[name] = f"不能小于 {spec['minimum']}"
        if spec.get("maximum") is not None and val > spec["maximum"]:
            errors[name] = f"不能大于 {spec['maximum']}"
    if isinstance(val, str):
        if spec.get("minLength") is not None and len(val) < spec["minLength"]:
            errors[name] = f"长度不能小于 {spec['minLength']}"
        if spec.get("maxLength") is not None and len(val) > spec["maxLength"]:
            errors[name] = f"长度不能大于 {spec['maxLength']}"
        if spec.get("pattern") is not None:
            try:
                import re as _re
                if not _re.match(spec["pattern"], val):
                    errors[name] = f"格式不匹配 {spec['pattern']}"
            except Exception as e:
                _logger.debug("_check_value 操作失败: %s", e)
    if spec.get("enum") is not None and val not in spec["enum"]:
        errors[name] = f"枚举值无效：{val}"


def _validate_args(schema: dict, args: dict) -> tuple:
    """按 JSON schema 校验 args（字节级语法约束）。

    返回 (ok, errors)。ok=False 时 errors 为每个字段的中文错误信息（手机端可读）。
    传入 None/空 schema 或非 object schema → 放行（L8）。
    """
    if not schema or not isinstance(schema, dict):
        return True, {}
    if schema.get("type", "object") != "object":
        return True, {}
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return False, {"_": "args 必须是对象"}
    errors: dict = {}
    for name in schema.get("required") or []:
        if name not in args:
            errors[name] = "必填字段缺失"
    for name, spec in (schema.get("properties") or {}).items():
        if name not in args:
            continue
        _check_value(name, args[name], spec, errors)
    return (len(errors) == 0), errors


def _invoke_skill(skill_name: str, args: dict) -> dict:
    """执行技能：注册表 + schema 校验 + 处理器映射（L8：未登记/无处理器/无schema → 降级/放行）"""
    registry = _load_skill_registry()
    if skill_name in _SKILL_HANDLERS:
        ok, errors = _validate_args(_SKILL_SCHEMAS.get(skill_name), args or {})
        if not ok:
            return {"ok": False, "skill": skill_name,
                    "error": "参数校验失败", "validation": errors}
        try:
            result = _SKILL_HANDLERS[skill_name](**(args or {}))
            return {"ok": True, "skill": skill_name, "result": result}
        except Exception as e:  # noqa: BLE001 — L8
            return {"ok": False, "skill": skill_name, "error": f"执行失败: {e}"}
    if skill_name in registry:
        return {"ok": False, "skill": skill_name,
                "error": "技能已登记但无服务端处理器（Agent 层技能）"}
    return {"ok": False, "skill": skill_name, "error": "技能未登记"}


# ── 事件缓冲（服务端→念头，环形队列 + 序号）──
_event_buffer: collections.deque = collections.deque(maxlen=200)
_event_lock = threading.Lock()
_event_seq = 0


def _push_event(etype: str, data: dict) -> None:
    """系统事件入队（供服务端各模块调用；线程安全）"""
    global _event_seq
    with _event_lock:
        _event_seq += 1
        _event_buffer.append({"seq": _event_seq, "type": etype,
                              "at": _now(), "data": data})


def _pull_events(after_seq: int) -> list:
    with _event_lock:
        return [e for e in _event_buffer if e["seq"] > after_seq]


# 快照差异事件源：状态变化（组件数/模型加载/running）自动入队（免轮询感知变化）
_snapshot_cache: dict = {}
_SNAPSHOT_FIELDS = ("components", "models_loaded", "running", "status")


def _snapshot_diff(device: str, snapshot: dict) -> list:
    """对比上次快照，变化字段入队（线程安全，复用 _event_lock）"""
    with _event_lock:
        prev = _snapshot_cache.get(device)
        _snapshot_cache[device] = dict(snapshot)
    if not prev:
        return []
    changes = []
    for k in _SNAPSHOT_FIELDS:
        if prev.get(k) != snapshot.get(k):
            changes.append({"type": "state_change", "at": _now(),
                            "field": k, "from": prev.get(k), "to": snapshot.get(k)})
    return changes


# ── 设备工具注册表（传感器/设备能力，L8 缺依赖降级）──
def _tool_bluetooth(**kw) -> dict:
    """蓝牙设备状态（经数据桥/传感器服务读取，降级返回 unavailable）"""
    try:
        from common.L4_0_engines.cognitive.bluetooth import BluetoothCore
        bc = BluetoothCore()
        devs = bc.list_devices() if hasattr(bc, "list_devices") else []
        return {"devices": devs}
    except Exception as e:  # noqa: BLE001 — L8
        return {"unavailable": True, "reason": str(e)[:100]}


def _tool_camera(**kw) -> dict:
    """摄像头状态（感知入口，降级返回 unavailable）"""
    try:
        from common.L4_0_engines.cognitive.camera_video_stream import CameraVideoStream
        cs = CameraVideoStream()
        return {"running": getattr(cs, "is_running", lambda: False)()}
    except Exception as e:  # noqa: BLE001 — L8
        return {"unavailable": True, "reason": str(e)[:100]}


def _tool_microphone(**kw) -> dict:
    """麦克风/音频输入状态（降级返回 unavailable）"""
    try:
        import sounddevice as sd  # 可选依赖
        devices = sd.query_devices() if hasattr(sd, "query_devices") else []
        return {"devices": list(devices) if devices is not None else []}
    except Exception as e:  # noqa: BLE001 — L8
        return {"unavailable": True, "reason": str(e)[:100]}


_TOOL_HANDLERS = {
    "bluetooth": _tool_bluetooth,
    "camera": _tool_camera,
    "microphone": _tool_microphone,
}


def _invoke_tool(tool_name: str, args: dict) -> dict:
    """统一工具调用适配器（SERVICE_ADAPTER_PATTERN 轻量版）：
    注册表分发 + schema 校验 + 统一 ok/result 格式 + L8 降级（缺依赖返回 unavailable）"""
    if tool_name not in _TOOL_HANDLERS:
        return {"ok": False, "error": "未知工具",
                "available": sorted(_TOOL_HANDLERS)}
    ok, errors = _validate_args(_TOOL_SCHEMAS.get(tool_name), args or {})
    if not ok:
        return {"ok": False, "tool": tool_name,
                "error": "参数校验失败", "validation": errors}
    try:
        result = _TOOL_HANDLERS[tool_name](**(args or {}))
        return {"ok": True, "tool": tool_name, "result": result}
    except Exception as e:  # noqa: BLE001 — L8
        return {"ok": False, "tool": tool_name,
                "error": str(e)[:100]}


# ── 意图路由（理解能力·配置驱动轻量路由）──
# 参考 needle ContrastiveHead 的"每轮 top-N 工具检索"思想，但用配置关键词/别名
# + 字符打分替代模型向量：零依赖、可离线、毫秒级。min_confidence 充当置信度门控。
def _load_intent_rules() -> dict:
    """读取 configs/services/thoughts.yaml 的 intent_routing 段，异常降级为关闭"""
    default = {"enabled": False, "min_confidence": 0.35, "max_results": 3,
               "score_weights": {"keyword": 1.0, "alias": 0.8},
               "skills": {}, "tools": {}}
    try:
        if _CONFIG_PATH.exists():
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            for k, v in (cfg.get("intent_routing") or {}).items():
                default[k] = v
    except Exception as e:  # noqa: BLE001 — L8
        logger.debug("intent_routing 配置读取失败，使用默认: %s", e)
    return default


def _score_intent(text: str, rules: dict) -> list:
    """按规则对文本打分，返回排序后的候选列表。

    打分：命中 keywords 计 weight.keyword，命中 aliases 计 weight.alias；求和后
    除以 (weight 上限×规则数) 归一化到 0-1（每规则至多命中一次）。无命中得 0 分。
    返回 [{"name", "type", "confidence", "matched"}]，未达 min_confidence 的丢弃。
    """
    if not rules.get("enabled"):
        return []
    weights = rules.get("score_weights") or {"keyword": 1.0, "alias": 0.8}
    wk = float(weights.get("keyword", 1.0))
    wa = float(weights.get("alias", 0.8))
    norm = max(wk, wa)  # 单规则满分上限
    low = text.lower() if isinstance(text, str) else ""
    results = []
    for typ, group in (("skill", rules.get("skills") or {}),
                       ("tool", rules.get("tools") or {})):
        for name, rule in group.items():
            kws = rule.get("keywords") or []
            als = rule.get("aliases") or []
            hit = 0
            if any(k and k in low for k in kws if isinstance(k, str)):
                hit += wk
            if any(a and a in low for a in als if isinstance(a, str)):
                hit += wa
            if hit <= 0:
                continue
            conf = min(1.0, hit / norm)  # 单规则命中则 conf=1，多规则由调用方聚合
            results.append({"name": name, "type": typ, "confidence": conf,
                            "matched": {"keywords": [k for k in kws if k in low],
                                        "aliases": [a for a in als if a in low]}})
    return results


def _route_intent(text: str) -> dict:
    """意图路由主入口：打分 → 归一化 → 置信度门控 → top-N。返回标准 intent 结构。"""
    rules = _load_intent_rules()
    if not rules.get("enabled"):
        return {"ok": False, "error": "intent routing disabled"}
    text = (text or "").strip()
    if not text:
        return {"ok": False, "error": "text 必填"}
    scored = _score_intent(text, rules)
    if not scored:
        return {"ok": True, "matched": False, "candidates": [],
                "min_confidence": rules.get("min_confidence")}
    # 置信度为绝对量纲（keyword 命中=1.0，仅 alias 命中=0.8），跨规则可直接比较；
    # 因此直接按 min_confidence 门控即可，不做二次归一化（否则会把弱匹配抬成 1.0）。
    min_conf = float(rules.get("min_confidence", 0.35))
    candidates = [c for c in scored if c["confidence"] >= min_conf]
    candidates.sort(key=lambda c: c["confidence"], reverse=True)
    max_n = int(rules.get("max_results", 3))
    return {"ok": True, "matched": bool(candidates),
            "candidates": candidates[:max_n],
            "min_confidence": min_conf}


@app.route('/api/thought/intent', methods=['POST'])
def thought_intent():
    """意图路由：自然语言 → 技能/工具候选（理解能力，智能体三件套·4）。

    手机端输入一句话（如"帮我看下系统状态"），服务端按配置关键词/别名打分，
    返回最匹配的技能/工具候选（含置信度）。无匹配返回 matched=false（不路由）。
    """
    ok, ident = _authenticate_device()
    if not ok:
        return jsonify({"ok": False, "error": ident}), 401
    body = request.get_json(silent=True) or {}
    text = body.get("text", "")
    result = _route_intent(text)
    if not result.get("ok"):
        # disabled 或 text 缺失
        status = 503 if result.get("error") == "intent routing disabled" else 400
        return jsonify(result), status
    _push_event("intent", {"device": ident, "text": text,
                           "matched": result.get("matched", False),
                           "candidates": [c["name"] for c in result.get("candidates", [])]})
    return jsonify({"ok": True, "device_id": ident, **result})


# ── 端点 ─────────────────────────────────────────────
@app.route('/api/thought/skill', methods=['POST'])
def thought_skill():
    """技能触发：念头调用服务端系统能力（智能体三件套·1）"""
    ok, ident = _authenticate_device()
    if not ok:
        return jsonify({"ok": False, "error": ident}), 401
    body = request.get_json(silent=True) or {}
    skill_name = body.get("skill_name", "")
    if not skill_name:
        return jsonify({"ok": False, "error": "skill_name 必填"}), 400
    result = _invoke_skill(skill_name, body.get("args") or {})
    with _LOCK:
        thought = _load_thought(ident)
        if thought is not None:
            thought.setdefault("increments", []).append({
                "type": "skill_call", "skill": skill_name,
                "result": result.get("result") or result.get("error"),
                "at": _now(),
            })
            _save_thought(ident, thought)
    _push_event("skill", {"device": ident, "skill": skill_name,
                          "ok": result.get("ok", False)})
    return jsonify({"ok": True, "device_id": ident, **result})


@app.route('/api/thought/events/pull', methods=['POST'])
def thought_events_pull():
    """事件拉取：服务端→念头事件 + 系统状态快照（智能体三件套·2，免轮询）"""
    ok, ident = _authenticate_device()
    if not ok:
        return jsonify({"ok": False, "error": ident}), 401
    body = request.get_json(silent=True) or {}
    after_seq = int(body.get("after_seq", 0) or 0)
    events = _pull_events(after_seq)
    snapshot = _get_system_status()
    # 快照差异事件源：状态变化自动入队并返回
    changes = _snapshot_diff(ident, snapshot)
    events = events + changes
    last_seq = events[-1]["seq"] if events else after_seq
    _push_event("pull", {"device": ident, "seq": last_seq})
    return jsonify({"ok": True, "device_id": ident,
                    "events": events, "last_seq": last_seq,
                    "snapshot": snapshot})


@app.route('/api/thought/tools', methods=['POST'])
def thought_tools():
    """设备工具调用：传感器/设备能力暴露（智能体三件套·3）"""
    ok, ident = _authenticate_device()
    if not ok:
        return jsonify({"ok": False, "error": ident}), 401
    body = request.get_json(silent=True) or {}
    tool_name = body.get("tool", "")
    result = _invoke_tool(tool_name, body.get("args") or {})
    if not result.get("ok"):
        if result.get("error") == "未知工具":
            return jsonify({"ok": False, "error": "未知工具",
                            "available": result.get("available")}), 400
        return jsonify({"ok": False, "tool": tool_name,
                        "error": result.get("error")}), 200
    _push_event("tool", {"device": ident, "tool": tool_name,
                         "ok": not result.get("result", {}).get("unavailable", False)})
    return jsonify({"ok": True, "device_id": ident, "tool": tool_name,
                    "result": result.get("result")})
