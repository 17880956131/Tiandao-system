# -*- coding: utf-8 -*-
"""全脑模型双端对齐与权重包转移服务（专项 2026-08-21）

- publish_latest：把电脑端最新全脑 checkpoint（data/checkpoints/whole_brain_v*.wbc）
  打包 zip（权重 + _meta.json）→ 注册进 model_repo/whole-brain-v<version>/
- list_packages：扫描 model_repo/whole-brain-* → 包清单（含 compute_req）
- align(phone_capability)：双端对齐状态 = 全脑包清单 + 算力匹配决策（镜像
  model_matching.dart 规则：ready/degraded/rejected + 建议"模型在哪边"）
方向：算力大者承载——电脑侧算力大默认承载；手机侧 ready 时可下载本地。
硬约束：L8（无产物如实 404/空清单，不编造）/ L4（checkpoint≤500MB）/ 复用不重造
"""

import json
import logging
import os
import re
import shutil
import zipfile
from typing import Any, Dict, List, Optional, Tuple

from common.L2_0_tools.path.canon import path_canon

log = logging.getLogger(__name__)

# checkpoint 文件名：whole_brain_v<version>_<step>.wbc + _meta.json
_CKPT_RE = re.compile(r"^whole_brain_v([\w.\-]+)_(\d+)\.wbc$")
_DEFAULT_COMPUTE_REQ = {"min_ram_gb": 8.0, "rec_ram_gb": 16.0,
                        "engines": ["cpu", "gpu"]}


def _sha256_file(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


class WholeBrainTransfer:
    """全脑权重包打包/对齐服务单例"""

    _instance: Optional["WholeBrainTransfer"] = None

    def __init__(self):
        root = path_canon.project_root
        self._checkpoints_dir = str(root / "data" / "checkpoints")
        self._model_repo_dir = str(root / "data" / "model_repo")

    @classmethod
    def get_instance(cls) -> "WholeBrainTransfer":
        if cls._instance is None:
            cls._instance = WholeBrainTransfer()
        return cls._instance

    # ── 电脑端 checkpoint 扫描 ──────────────────────────
    def _list_checkpoints(self) -> List[Dict[str, Any]]:
        """扫描 data/checkpoints 下 whole_brain_v*.wbc（含 meta）"""
        out = []
        if not os.path.isdir(self._checkpoints_dir):
            return out
        try:
            for fn in sorted(os.listdir(self._checkpoints_dir)):
                m = _CKPT_RE.match(fn)
                if not m:
                    continue
                version, step = m.group(1), int(m.group(2))
                meta_p = os.path.join(self._checkpoints_dir,
                                      f"{fn[:-4]}_meta.json")
                meta = {}
                if os.path.isfile(meta_p):
                    try:
                        with open(meta_p, "r", encoding="utf-8") as f:
                            meta = json.load(f)
                    except Exception as e:
                        log.debug("_list_checkpoints 操作失败: %s", e)
                out.append({
                    "version": version,
                    "step": step,
                    "file": os.path.join(self._checkpoints_dir, fn),
                    "size_bytes": os.path.getsize(os.path.join(self._checkpoints_dir, fn)),
                    "meta": meta,
                })
        except Exception as e:  # noqa: BLE001 — L8
            log.warning("whole_brain_transfer 扫描 checkpoint 异常: %s", str(e)[:120])
        return out

    # ── 打包注册 ────────────────────────────────────────
    def publish_latest(self) -> Optional[Dict[str, Any]]:
        """打包最新 checkpoint → 注册 model_repo/whole-brain-v<version>/。

        返回包信息；无 checkpoint 产物 → None（如实，不编造）。
        """
        ckpts = self._list_checkpoints()
        if not ckpts:
            log.warning("whole_brain_transfer publish: 无 checkpoint 产物（如实）")
            return None
        # 取最新（step 最大）
        latest = max(ckpts, key=lambda c: (c["step"], c["version"]))
        version = latest["version"]
        model_id = f"whole-brain-v{version}"
        pkg_dir = os.path.join(self._model_repo_dir, model_id)
        files_dir = os.path.join(pkg_dir, "files")
        os.makedirs(files_dir, exist_ok=True)

        # 权重 zip：wbc + meta.json
        zip_name = f"{model_id}.zip"
        zip_path = os.path.join(files_dir, zip_name)
        try:
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.write(latest["file"], arcname=f"whole_brain_v{version}_{latest['step']:06d}.wbc")
                meta_p = os.path.join(self._checkpoints_dir,
                                      f"whole_brain_v{version}_{latest['step']:06d}_meta.json")
                if os.path.isfile(meta_p):
                    zf.write(meta_p, arcname="meta.json")
        except Exception as e:  # noqa: BLE001 — L8
            log.warning("whole_brain_transfer 打包失败: %s", str(e)[:120])
            return None

        sha = _sha256_file(zip_path)
        size = os.path.getsize(zip_path)
        compute_req = _DEFAULT_COMPUTE_REQ
        extra = latest.get("meta", {}).get("compute_req")
        if isinstance(extra, dict) and extra:
            compute_req = {**_DEFAULT_COMPUTE_REQ, **extra}

        manifest = {
            "id": model_id,
            "name": f"全脑模型 v{version}",
            "arch": "whole_brain",
            "params_b": latest.get("meta", {}).get("params_b", 9.5),
            "quant": "none",
            "size_bytes": size,
            "compute_req": compute_req,
            "version": version,
            "step": latest["step"],
            "source": "whole_brain_transfer",
            "files": [{"path": zip_name, "size": size, "sha256": sha}],
        }
        with open(os.path.join(pkg_dir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        log.info("全脑权重包注册成功: %s (%.1fMB)", model_id, size / 1024 / 1024)
        return manifest

    # ── 包清单 ──────────────────────────────────────────
    def list_packages(self) -> List[Dict[str, Any]]:
        """扫描 model_repo/whole-brain-* 目录 → 包清单"""
        out = []
        if not os.path.isdir(self._model_repo_dir):
            return out
        try:
            for mid in sorted(os.listdir(self._model_repo_dir)):
                if not mid.startswith("whole-brain-"):
                    continue
                mp = os.path.join(self._model_repo_dir, mid, "manifest.json")
                if not os.path.isfile(mp):
                    continue
                try:
                    with open(mp, "r", encoding="utf-8") as f:
                        man = json.load(f)
                    out.append({
                        "id": man.get("id", mid),
                        "name": man.get("name", mid),
                        "arch": man.get("arch", ""),
                        "params_b": man.get("params_b", 0),
                        "version": man.get("version", ""),
                        "step": man.get("step", 0),
                        "size_bytes": man.get("size_bytes", 0),
                        "compute_req": man.get("compute_req", {}),
                    })
                except Exception:
                    continue
        except Exception as e:  # noqa: BLE001 — L8
            log.warning("whole_brain_transfer 扫描包异常: %s", str(e)[:120])
        return out

    # ── 对齐匹配（镜像 model_matching.dart 规则） ────────
    @staticmethod
    def _match_compute(phone_cap: Dict[str, Any], req: Dict[str, Any]) -> Dict[str, Any]:
        """手机算力档案 × compute_req → 匹配决策（与客户端 model_matching.dart 同规则）"""
        avail_gb = int(phone_cap.get("available_ram_mb", 0) or 0) // 1024
        sup = ["cpu"]
        if phone_cap.get("gpu_family", "none") != "none":
            sup.append("gpu")
        min_ram = float(req.get("min_ram_gb", 0) or 0)
        rec_ram = float(req.get("rec_ram_gb", min_ram) or min_ram)
        req_engines = req.get("engines", ["cpu"]) or ["cpu"]
        engines = [e for e in req_engines if e in sup]
        if not engines:
            return {"status": "rejected", "engines": [],
                    "reasons": ["引擎不匹配"],
                    "suggestion": "模型留在电脑侧（手机无所需引擎，走远端调用）"}
        if avail_gb >= int(rec_ram):
            status = "ready"
            suggestion = "手机算力足够，可下载全脑包到手机本地承载"
        elif avail_gb >= int(min_ram):
            status = "degraded"
            suggestion = "手机内存低于推荐档，可下载但运行降级；或模型留电脑侧"
        else:
            status = "rejected"
            suggestion = "手机内存不足，模型留在电脑侧（算力大者承载）"
        return {"status": status, "engines": engines,
                "reasons": [], "suggestion": suggestion}

    def align(self, phone_cap: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """双端对齐状态：电脑侧版本 + 全脑包清单 + 匹配决策"""
        from common.L1_0_definitions.version import VERSION  # noqa: PLC0415
        packages = self.list_packages()
        latest = packages[-1] if packages else None
        match = None
        if latest and phone_cap:
            match = self._match_compute(phone_cap, latest.get("compute_req", {}))
        return {
            "ok": True,
            "server_version": f"天道 v{VERSION}",
            "whole_brain": {
                "versions": packages,
                "latest": latest["id"] if latest else None,
                "count": len(packages),
            },
            "match": match,
            "phone_capability": phone_cap or {},
            "note": "算力大者承载：电脑侧算力大默认承载；手机侧 ready 时可下载本地",
        }
