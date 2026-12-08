
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from common.L1_0_definitions.types.cognitive.tianlao_types import ChamberInmate
from common.L3_0_base.base.security.module import BaseSecurityModule
from common.L4_0_engines.infra.sandbox.smolvm.sandbox.adapter import (
    SmolvmSandboxAdapter,
    SmolvmSandboxConfig,
)

logger = logging.getLogger(__name__)


@dataclass
class ChamberExecutionResult:
    inmate_id: str = ""
    success: bool = False
    exit_code: int = -1
    stdout: str = ""
    stderr: str = ""
    chamber_vm_id: str = ""
    threat_detected: bool = False
    threat_flags: List[str] = field(default_factory=list)
    isolation_level: str = "hardware"
    escape_attempt: bool = False
    resource_usage: Dict[str, float] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    verdict: str = "clean"
    triple_verification_result: Optional[Dict] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "inmate_id": self.inmate_id, "success": self.success,
            "threat": self.threat_detected,
            "escape": self.escape_attempt,
            "flags": self.threat_flags[:5],
            "isolation": self.isolation_level,
            "verdict": self.verdict,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "stdout": self.stdout[:200],
        }


_THREAT_SIGNATURES: Dict[str, List[str]] = {
    "escape": [
        "kvm_exit", "vmcall", "hypercall",
        "open(/dev/", "mmap(/dev/", "ioctl(/dev/",
        "break_hypervisor", "escape_vm",
    ],
    "network": [
        "socket(", "connect(", "sendto(",
        "curl ", "wget ", "nc ",
        "http://", "https://", "dns ",
    ],
    "filesystem": [
        "rm -rf /", "mkfs", "mount ",
        "chroot", "ln -s /",
        "dd if=/dev/zero of=/dev/",
    ],
    "process": [
        "fork()", "exec(", "spawn(",
        "popen(", "subprocess", "system(",
        "__import__('os')", "ctypes.",
    ],
    "privacy": [
        "cat /home/", "cat /root/",
        "find /home", "find /root",
        "cat ~/.ssh", "cat ~/.aws",
    ],
    "resource_abuse": [
        "while True:", "fork_bomb",
        "malloc(9999999", "mmap(NULL, 99999",
        "import multiprocessing",
    ],
}


class IsolationChamber(BaseSecurityModule):

    SECURITY_LEVELS = {
        "maximum": {"net": False, "cpus": 1, "mem_mb": 64, "timeout_ms": 5000},
        "high": {"net": False, "cpus": 1, "mem_mb": 128, "timeout_ms": 15000},
        "medium": {"net": False, "cpus": 2, "mem_mb": 256, "timeout_ms": 30000},
        "low": {"net": True, "cpus": 2, "mem_mb": 512, "timeout_ms": 60000},
    }

    def __init__(self, smolvm_adapter: Any = None,
                   security_level: str = "high",
                   max_concurrent_inmates: int = 4):
        super().__init__("tianlao_isolation_chamber")
        self._smolvm = smolvm_adapter
        self.security_level = security_level
        self.max_concurrent_inmates = max_concurrent_inmates

        self._active_inmates: Dict[str, ChamberInmate] = {}
        self._execution_history: List[ChamberExecutionResult] = []
        self._init_log("executions", max_size=100, trim_to=50)
        self._init_counter("total_executions")
        self._init_counter("escape_attempts")
        self._init_counter("threat_blocked")
        self._init_entities("inmates")

        if self._smolvm is None:
            try:
                self._smolvm = SmolvmSandboxAdapter()
            except Exception as e:
                logger.debug("SmolvmSandboxAdapter 初始化失败: %s", str(e)[:80])

    def _scan_threats(self, code: str, language: str = "python") -> Tuple[int, List[str]]:
        threat_level = 0
        flags: List[str] = []

        code_lower = code.lower()
        for category, signatures in _THREAT_SIGNATURES.items():
            for sig in signatures:
                if sig.lower() in code_lower:
                    flags.append(f"{category}:{sig[:30]}")
                    threat_level += 1

        if any(kw in code_lower for kw in ["__import__", "eval(", "exec(", "compile("]):
            flags.append("dangerous_builtin")
            threat_level += 2

        if "import os" in code_lower and "remove" in code_lower:
            flags.append("file_deletion")
            threat_level += 1

        if "import sys" in code_lower and "exit" in code_lower:
            flags.append("system_exit")
            threat_level += 1

        threat_level = min(10, threat_level)
        return threat_level, flags

    def admit_inmate(self, code: str, inmate_id: str = "",
                       source: str = "unknown",
                       language: str = "python",
                       net_allowed: bool = False,
                       allow_hosts: List[str] = None,
                       ssh_key_required: bool = False,
                       metadata: Dict = None) -> ChamberInmate:
        level = self.SECURITY_LEVELS[self.security_level]
        threat_level, threat_flags = self._scan_threats(code, language)

        iid = inmate_id or hashlib.md5(
            f"{code[:100]}_{time.time_ns()}".encode(),
        ).hexdigest()[:12]

        inmate = ChamberInmate(
            inmate_id=iid, code=code, language=language,
            source=source, threat_level=threat_level,
            max_runtime_ms=level["timeout_ms"],
            max_memory_mb=level["mem_mb"],
            net_allowed=net_allowed,
            allow_hosts=allow_hosts or [],
            ssh_key_required=ssh_key_required,
            created_at=time.time() * 1000,
            metadata=metadata or {},
        )

        self._active_inmates[iid] = inmate
        logger.info("天牢收监: %s (威胁等级=%d, 来源=%s)", iid, threat_level, source)
        return inmate

    def execute_inmate(self, inmate_id: str,
                         triple_verification: Any = None) -> ChamberExecutionResult:
        inmate = self._active_inmates.get(inmate_id)
        if not inmate:
            return ChamberExecutionResult(
                inmate_id=inmate_id, success=False,
                verdict="not_found",
                threat_flags=["inmate_not_found"],
            )

        self._total_executions += 1
        t0 = time.time() * 1000

        result = ChamberExecutionResult(
            inmate_id=inmate_id,
            isolation_level="hardware",
        )

        if inmate.threat_level >= 8:
            result.verdict = "rejected"
            result.threat_detected = True
            result.threat_flags = ["threat_level_critical"]
            result.elapsed_ms = time.time() * 1000 - t0
            self._threat_blocked += 1
            self._execution_history.append(result)
            return result

        level = self.SECURITY_LEVELS[self.security_level]
        config = SmolvmSandboxConfig(
            image="python:3.12-alpine",
            cpus=level["cpus"],
            mem_mb=inmate.max_memory_mb + 128,
            net_enabled=inmate.net_allowed,
            allow_hosts=inmate.allow_hosts,
            ssh_agent=inmate.ssh_key_required,
            ephemeral=True,
            timeout_ms=inmate.max_runtime_ms,
        )

        if inmate.threat_level >= 3:
            config.cpus = 1
            config.mem_mb = min(config.mem_mb, 128)
            config.net_enabled = False

        try:
            exec_result = self._smolvm.run_ephemeral(
                command=f"echo '{inmate.code[:2000]}' | python3",
                config=config,
                task_id=f"tianlao_{inmate_id}",
            )

            result.chamber_vm_id = exec_result.vm_id
            result.success = exec_result.success
            result.exit_code = exec_result.exit_code
            result.stdout = exec_result.stdout[:1000]
            result.stderr = exec_result.stderr[:500]

            if not exec_result.success:
                stderr_lower = exec_result.stderr.lower()
                if any(kw in stderr_lower for kw in ["killed", "signal", "abort"]):
                    result.threat_detected = True
                    result.escape_attempt = True
                    result.threat_flags.append("execution_killed")
                    self._escape_attempts += 1
                    result.verdict = "contained"
                elif "timeout" in stderr_lower:
                    result.verdict = "timeout"
                else:
                    result.verdict = "error"
            else:
                post_flags = self._scan_threats(exec_result.stdout, inmate.language)
                if post_flags[0] > 0:
                    result.threat_detected = True
                    result.threat_flags.extend(post_flags[1])
                    result.verdict = "suspicious"

                if not result.threat_detected:
                    result.verdict = "clean"

        except Exception as e:
            result.success = False
            result.stderr = str(e)[:500]
            result.verdict = "vm_error"
            result.threat_flags.append(f"vm_error:{str(e)[:40]}")

        result.elapsed_ms = time.time() * 1000 - t0

        if result.threat_detected:
            self._threat_blocked += 1

        if triple_verification and result.verdict == "suspicious":
            try:
                fact = {
                    "claim": f"代码执行结果疑似恶意: {result.threat_flags[:3]}",
                    "confidence": 0.3,
                    "line_type": "execution_verify",
                }
                tv_result = triple_verification.verify_from_triple_verification([fact])
                result.triple_verification_result = {
                    "verified": tv_result.n_verified,
                    "contradicted": tv_result.n_contradicted,
                }
            except Exception as e:
                logger.warning("execute_inmate 执行失败: %s", e)

        self._execution_history.append(result)
        return result

    def batch_isolate(self, codes: List[Tuple[str, str]],
                        source: str = "genetic_pipeline",
                        triple_verification: Any = None) -> Dict[str, Any]:
        results: List[ChamberExecutionResult] = []
        inmates: List[ChamberInmate] = []

        for code, tag in codes:
            inmate = self.admit_inmate(code, source=source)
            inmates.append(inmate)

        for inmate in inmates:
            result = self.execute_inmate(
                inmate.inmate_id,
                triple_verification=triple_verification,
            )
            results.append(result)

        verdicts: Dict[str, int] = {}
        for r in results:
            verdicts[r.verdict] = verdicts.get(r.verdict, 0) + 1

        return {
            "n_codes": len(codes),
            "n_executed": len(results),
            "verdicts": verdicts,
            "threat_blocked": sum(1 for r in results if r.threat_detected),
            "escape_attempts": sum(1 for r in results if r.escape_attempt),
            "clean": verdicts.get("clean", 0),
            "contained": verdicts.get("contained", 0),
            "results": [r.to_dict() for r in results[:10]],
        }

    def release_inmate(self, inmate_id: str) -> bool:
        if inmate_id in self._active_inmates:
            del self._active_inmates[inmate_id]
            return True
        return False

    def get_security_report(self) -> Dict[str, Any]:
        recent = self._execution_history[-100:]
        return {
            "total_executions": self._total_executions,
            "escape_attempts": self._escape_attempts,
            "threat_blocked": self._threat_blocked,
            "security_level": self.security_level,
            "active_inmates": len(self._active_inmates),
            "hardware_isolation": True,
            "recent_verdicts": {
                v: sum(1 for r in recent if r.verdict == v)
                for v in ["clean", "contained", "suspicious", "rejected", "error"]
            },
            "threat_categories": {},
            "smolvm_available": self._smolvm is not None,
        }

    def get_statistics(self) -> Dict[str, Any]:
        return self.get_security_report()


__all__ = [
    "IsolationChamber",
    "ChamberInmate",
    "ChamberExecutionResult",
]

TianlaoIsolationChamber = IsolationChamber  # [品牌兼容] 旧名别名指向同一类（新代码请用 IsolationChamber）
