
from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from common.L3_0_base.base.module.module import BaseModule

logger = logging.getLogger(__name__)


@dataclass
class SmolvmSandboxConfig:
    image: str = "alpine"
    cpus: int = 2
    mem_mb: int = 2048
    net_enabled: bool = False
    allow_hosts: List[str] = field(default_factory=list)
    gpu_enabled: bool = False
    gpu_vram_mb: int = 2048
    ssh_agent: bool = False
    volumes: Dict[str, str] = field(default_factory=dict)
    init_commands: List[str] = field(default_factory=list)
    timeout_ms: float = 30000.0
    workspace_dir: str = "/workspace"
    ephemeral: bool = True
    entrypoint: List[str] = field(default_factory=lambda: ["/bin/sh", "-c"])

    def to_smolfile(self) -> str:
        lines = [f'image = "{self.image}"']
        if self.net_enabled:
            lines.append("net = true")
        if self.gpu_enabled:
            lines.append("gpu = true")
            lines.append(f"gpu_vram = {self.gpu_vram_mb}")

        if self.allow_hosts:
            lines.append("\n[network]")
            lines.append(f"allow_hosts = {json.dumps(self.allow_hosts)}")

        if self.volumes:
            lines.append("\n[volumes]")
            for host, guest in self.volumes.items():
                lines.append(f'"{host}" = "{guest}"')

        if self.init_commands:
            lines.append("\n[dev]")
            lines.append(f"init = {json.dumps(self.init_commands)}")

        if self.ssh_agent:
            lines.append("\n[auth]")
            lines.append("ssh_agent = true")

        return "\n".join(lines)

    def to_cli_flags(self) -> List[str]:
        flags = []
        flags.extend(["--cpus", str(self.cpus)])
        flags.extend(["--mem", str(self.mem_mb)])
        if self.net_enabled:
            flags.append("--net")
        for host in self.allow_hosts:
            flags.extend(["--allow-host", host])
        if self.gpu_enabled:
            flags.append("--gpu")
        if self.ssh_agent:
            flags.append("--ssh-agent")
        for host, guest in self.volumes.items():
            flags.extend(["-v", f"{host}:{guest}"])
        return flags


@dataclass
class SmolvmExecutionResult:
    task_id: str = ""
    success: bool = False
    exit_code: int = -1
    stdout: str = ""
    stderr: str = ""
    elapsed_ms: float = 0.0
    vm_id: str = ""
    config: Optional[SmolvmSandboxConfig] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "task_id": self.task_id, "success": self.success,
            "exit_code": self.exit_code,
            "stdout": self.stdout[:500],
            "stderr": self.stderr[:200],
            "elapsed_ms": round(self.elapsed_ms, 1),
            "vm_id": self.vm_id,
        }


@dataclass
class SmolvmPackResult:
    pack_id: str = ""
    binary_path: str = ""
    size_bytes: int = 0
    image: str = ""
    build_ms: float = 0.0
    success: bool = False

    def to_dict(self) -> Dict:
        return {
            "pack_id": self.pack_id,
            "binary": self.binary_path,
            "size_mb": round(self.size_bytes / (1024 * 1024), 1),
            "image": self.image,
            "build_ms": round(self.build_ms, 1),
        }


class SmolvmSandboxAdapter(BaseModule):

    SMOLVM_BIN = os.environ.get("SMOLVM_BIN", "smolvm")

    def __init__(self, smolvm_path: str = "",
                   output_dir: str = "data/smolvm_outputs",
                   default_image: str = "alpine",
                   auto_install: bool = False):
        super().__init__(name="tianbing_smolvm_adapter")
        self._smolvm = smolvm_path or self.SMOLVM_BIN
        self.output_dir = output_dir
        self.default_image = default_image
        self.auto_install = auto_install

        os.makedirs(output_dir, exist_ok=True)

        self._available = self._check_available()
        self._exec_count = 0
        self._active_vms: Dict[str, SmolvmSandboxConfig] = {}
        self._packed_binaries: Dict[str, SmolvmPackResult] = {}
        self._execution_log: List[SmolvmExecutionResult] = []
        self._max_log = 200

    def _check_available(self) -> bool:
        try:
            result = subprocess.run(
                [self._smolvm, "--help"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0:
                logger.info("smolvm 可用: %s", self._smolvm)
                return True
        except (FileNotFoundError, subprocess.TimeoutExpired) as e:
            logger.debug("_check_available 执行失败: %s", e)

        if self.auto_install:
            # 安全审计（行为变更）：原逻辑 `curl ... | bash` 自动执行远程脚本已移除。
            # 新逻辑：仅下载 install.sh 到临时文件，默认不执行；
            # 必须显式设置环境变量 SMOLVM_ALLOW_INSTALL=1 才会用 ["bash", path] 执行，
            # 禁止 shell 拼接。未开关时仅记录下载路径并落入 mock 模式。
            logger.info("smolvm 未安装, 下载官方安装脚本到临时文件（默认不自动执行）...")
            install_url = "https://smolmachines.com/install.sh"
            tmp_path = ""
            try:
                fd, tmp_path = tempfile.mkstemp(prefix="smolvm_install_", suffix=".sh")
                os.close(fd)
                urllib.request.urlretrieve(install_url, tmp_path)
                logger.info("smolvm 安装脚本已下载: %s", tmp_path)
            except Exception as dl_err:
                logger.warning("smolvm 安装脚本下载失败: %s", dl_err)
                tmp_path = ""

            if tmp_path and os.environ.get("SMOLVM_ALLOW_INSTALL") == "1":
                try:
                    subprocess.run(["bash", tmp_path], timeout=60)
                    self._smolvm = "smolvm"
                    return True
                except Exception as install_err:
                    logger.warning("smolvm 自动安装执行失败: %s", install_err)
            elif tmp_path:
                logger.warning(
                    "smolvm 安装脚本无官方哈希可校验且项目网络受限，拒绝盲执行；"
                    "如需安装请人工审阅后设置环境变量 SMOLVM_ALLOW_INSTALL=1 再重试。"
                    "脚本位于: %s", tmp_path
                )

        logger.info("smolvm 不可用, 使用 mock 模式")
        return False

    def is_available(self) -> bool:
        return self._available

    def run_ephemeral(self, command: str,
                        config: SmolvmSandboxConfig = None,
                        task_id: str = "") -> SmolvmExecutionResult:
        self._exec_count += 1
        cfg = config or SmolvmSandboxConfig(
            image=self.default_image, ephemeral=True,
        )
        tid = task_id or f"smolvm_ep_{self._exec_count}"
        t0 = time.time() * 1000

        if self._available:
            return self._run_real_ephemeral(cfg, command, tid, t0)
        return self._run_mock_ephemeral(cfg, command, tid, t0)

    def _run_real_ephemeral(self, cfg: SmolvmSandboxConfig,
                               command: str, tid: str,
                               t0: float) -> SmolvmExecutionResult:
        try:
            args = [self._smolvm, "machine", "run",
                      "--image", cfg.image,
                      *cfg.to_cli_flags(),
                      "--", "/bin/sh", "-c", command]
            result = subprocess.run(
                args, capture_output=True, text=True,
                timeout=cfg.timeout_ms / 1000.0,
            )
            return SmolvmExecutionResult(
                task_id=tid, success=(result.returncode == 0),
                exit_code=result.returncode,
                stdout=result.stdout, stderr=result.stderr,
                elapsed_ms=time.time() * 1000 - t0,
                config=cfg,
            )
        except subprocess.TimeoutExpired as e:
            logger.warning("_run_real_ephemeral 执行失败: %s", e)
            return SmolvmExecutionResult(
                task_id=tid, success=False, exit_code=-1,
                stderr=f"超时 ({cfg.timeout_ms}ms)",
                elapsed_ms=time.time() * 1000 - t0, config=cfg,
            )
        except Exception as e:
            return SmolvmExecutionResult(
                task_id=tid, success=False, exit_code=-1,
                stderr=str(e),
                elapsed_ms=time.time() * 1000 - t0, config=cfg,
            )

    def _run_mock_ephemeral(self, cfg: SmolvmSandboxConfig,
                               command: str, tid: str,
                               t0: float) -> SmolvmExecutionResult:
        logger.debug("smolvm mock: %s (image=%s)", command[:60], cfg.image)
        time.sleep(0.01)

        mock_stdout = f"[smolvm mock] 命令: {command[:100]}\n[smolvm mock] 镜像: {cfg.image}\n[smolvm mock] 执行完成, 退出码 0"

        result = SmolvmExecutionResult(
            task_id=tid, success=True, exit_code=0,
            stdout=mock_stdout, stderr="",
            elapsed_ms=time.time() * 1000 - t0,
            vm_id=f"mock_vm_{self._exec_count}",
            config=cfg,
        )

        self._execution_log.append(result)
        if len(self._execution_log) > self._max_log:
            self._execution_log = self._execution_log[-self._max_log:]

        return result

    def run_persistent(self, vm_name: str, command: str,
                         config: SmolvmSandboxConfig = None,
                         init: bool = False) -> SmolvmExecutionResult:
        self._exec_count += 1
        cfg = config or SmolvmSandboxConfig(
            image=self.default_image, ephemeral=False,
        )
        tid = f"smolvm_{vm_name}_{self._exec_count}"
        t0 = time.time() * 1000

        if init or vm_name not in self._active_vms:
            self._active_vms[vm_name] = cfg

        if self._available:
            return self._run_real_persistent(vm_name, command, cfg, tid, t0)
        return self._run_mock_ephemeral(cfg, command, tid, t0)

    def _run_real_persistent(self, vm_name: str, command: str,
                                cfg: SmolvmSandboxConfig, tid: str,
                                t0: float) -> SmolvmExecutionResult:
        try:
            if vm_name not in self._active_vms:
                create_args = [
                    self._smolvm, "machine", "create",
                    "--name", vm_name,
                    "--image", cfg.image,
                    *cfg.to_cli_flags(),
                ]
                subprocess.run(create_args, capture_output=True, timeout=30)
                subprocess.run(
                    [self._smolvm, "machine", "start", "--name", vm_name],
                    capture_output=True, timeout=10,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),  # [P879] 弹窗治理：smolvm CLI 外部可执行程序不闪黑窗
                )

            exec_args = [
                self._smolvm, "machine", "exec",
                "--name", vm_name, "--",
                "/bin/sh", "-c", command,
            ]
            result = subprocess.run(
                exec_args, capture_output=True, text=True,
                timeout=cfg.timeout_ms / 1000.0,
            )
            return SmolvmExecutionResult(
                task_id=tid, success=(result.returncode == 0),
                exit_code=result.returncode,
                stdout=result.stdout, stderr=result.stderr,
                elapsed_ms=time.time() * 1000 - t0,
                vm_id=vm_name, config=cfg,
            )
        except Exception as e:
            return SmolvmExecutionResult(
                task_id=tid, success=False, exit_code=-1,
                stderr=str(e),
                elapsed_ms=time.time() * 1000 - t0,
                vm_id=vm_name, config=cfg,
            )

    def stop_vm(self, vm_name: str) -> bool:
        if not self._available:
            self._active_vms.pop(vm_name, None)
            return True
        try:
            subprocess.run(
                [self._smolvm, "machine", "stop", "--name", vm_name],
                capture_output=True, timeout=10,
            )
            self._active_vms.pop(vm_name, None)
            return True
        except Exception as e:
            logger.warning("stop_vm 执行失败: %s", e)
            return False

    def pack_workload(self, pack_name: str, image: str,
                        entrypoint: List[str] = None,
                        init_commands: List[str] = None) -> SmolvmPackResult:
        pack_id = f"pack_{pack_name}_{int(time.time()) % 100000}"
        t0 = time.time() * 1000
        output_path = os.path.join(self.output_dir, pack_name)

        if not self._available:
            mock_size = 32 * 1024 * 1024 + hash(image) % (16 * 1024 * 1024)
            result = SmolvmPackResult(
                pack_id=pack_id, binary_path=output_path,
                size_bytes=mock_size, image=image,
                build_ms=50, success=True,
            )
            self._packed_binaries[pack_name] = result
            return result

        try:
            args = [
                self._smolvm, "pack", "create",
                "--image", image, "-o", output_path,
            ]
            subprocess.run(args, capture_output=True, timeout=120)
            size = os.path.getsize(output_path) if os.path.exists(output_path) else 0

            result = SmolvmPackResult(
                pack_id=pack_id, binary_path=output_path,
                size_bytes=size, image=image,
                build_ms=time.time() * 1000 - t0, success=size > 0,
            )
            self._packed_binaries[pack_name] = result
            return result
        except Exception as e:
            logger.warning("pack_workload 执行失败: %s", e)
            return SmolvmPackResult(
                pack_id=pack_id, binary_path="",
                size_bytes=0, image=image, build_ms=0, success=False,
            )

    def generate_smolfile(self, name: str,
                            config: SmolvmSandboxConfig) -> str:
        content = config.to_smolfile()
        path = os.path.join(self.output_dir, f"{name}.Smolfile")
        with open(path, "w") as f:
            f.write(content)
        return path

    def sandbox_for_spatialclaw(self,
                                   code: str,
                                   timeout_ms: float = 30000.0) -> SmolvmExecutionResult:
        config = SmolvmSandboxConfig(
            image="python:3.12-alpine",
            ephemeral=True,
            timeout_ms=timeout_ms,
            init_commands=[
                "pip install numpy pillow 2>/dev/null || true",
            ],
        )
        return self.run_ephemeral(
            command=f"python3 -c '{code[:500]}'",
            config=config,
        )

    def sandbox_for_webwright(self,
                                code: str,
                                allow_hosts: List[str] = None,
                                timeout_ms: float = 60000.0) -> SmolvmExecutionResult:
        config = SmolvmSandboxConfig(
            image="alpine",
            net_enabled=True,
            allow_hosts=allow_hosts or [],
            ephemeral=True,
            timeout_ms=timeout_ms,
            init_commands=[
                "apk add -q chromium playwright 2>/dev/null || true",
            ],
        )
        return self.run_ephemeral(
            command=f"python3 -c '{code[:500]}'",
            config=config,
        )

    def sandbox_for_duix(self,
                           command: str,
                           gpu_enabled: bool = False) -> SmolvmExecutionResult:
        config = SmolvmSandboxConfig(
            image="nvidia/cuda:12.1-runtime-ubuntu22.04" if gpu_enabled else "alpine",
            gpu_enabled=gpu_enabled,
            ephemeral=True,
            timeout_ms=120000.0,
        )
        return self.run_ephemeral(command=command, config=config)

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "smolvm_available": self._available,
            "smolvm_binary": self._smolvm,
            "exec_count": self._exec_count,
            "active_vms": len(self._active_vms),
            "vm_names": list(self._active_vms.keys())[:10],
            "packed_binaries": list(self._packed_binaries.keys())[:10],
            "log_size": len(self._execution_log),
            "default_image": self.default_image,
        }


__all__ = [
    "SmolvmSandboxAdapter",
    "SmolvmSandboxConfig",
    "SmolvmExecutionResult",
    "SmolvmPackResult",
]
