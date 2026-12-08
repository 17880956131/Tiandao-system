from __future__ import annotations

import json
import os
import shutil
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from common.L3_0_base import BaseModule
from ._types import Verdict, VersionRecord
from ._utils import (
    DEPLOY_BACKUP_DIR,
    MAX_RECURSION_DEPTH,
    MIN_FITNESS_THRESHOLD,
    ROLLBACK_HISTORY_SIZE,
    VERIFY_TIMEOUT_SECONDS,
    VERSION_FILE,
    _hash_module,
    _tick_func,
    logger,
)


class AutoVerifier(BaseModule):
    def __init__(self, sandbox_class: Optional[type] = None,
                 timeout: float = VERIFY_TIMEOUT_SECONDS,
                 fitness_threshold: float = MIN_FITNESS_THRESHOLD,
                 use_external_sandbox: bool = False):
        self.timeout = timeout
        self.fitness_threshold = fitness_threshold
        self.use_external_sandbox = use_external_sandbox
        self._sandbox_class = sandbox_class
        self._stats: Dict[str, Any] = {"verified": 0, "passed": 0, "failed": 0,
                                         "sandbox_failures": 0, "timeouts": 0,
                                         "self_harm_detected": 0}
        self._lock = threading.RLock()
        self._reference_outputs: List[np.ndarray] = []

    def add_reference(self, output: np.ndarray) -> None:
        self._reference_outputs.append(np.asarray(output, dtype=np.float32)[:32])

    def verify(self, module_source: str, expected_score: float = 0.0,
               recursion_depth: int = 0, max_depth: int = MAX_RECURSION_DEPTH) -> Tuple[Verdict, float, Dict[str, Any]]:
        self._stats["verified"] += 1

        if recursion_depth >= max_depth:
            self._stats["failed"] += 1
            return Verdict.FAIL_RECURSION_GUARD, 0.0, {"reason": "max_depth_exceeded"}

        if self._is_self_harming(module_source):
            self._stats["failed"] += 1
            self._stats["self_harm_detected"] += 1
            return Verdict.FAIL_SELF_HARM, 0.0, {"reason": "self_harming_code_detected"}

        fitness = 0.0
        info: Dict[str, Any] = {"mode": "direct"}
        sandbox_passed = True

        if self.use_external_sandbox and self._sandbox_class is not None:
            fitness, sandbox_passed, info = self._verify_via_sandbox(module_source)
            if not sandbox_passed:
                self._stats["failed"] += 1
                self._stats["sandbox_failures"] += 1
                return Verdict.FAIL_SANDBOX, fitness, info
        else:
            fitness, sandbox_passed, info = self._verify_direct(module_source)

        info["fitness_raw"] = fitness
        info["recursion_depth"] = recursion_depth

        if fitness < self.fitness_threshold:
            self._stats["failed"] += 1
            return Verdict.FAIL_FITNESS, fitness, info

        self._stats["passed"] += 1
        return Verdict.PASS, fitness, info

    def _is_self_harming(self, source: str) -> bool:
        dangerous = [
            "os.remove", "os.unlink", "shutil.rmtree",
            "subprocess.call(", "os.system(", "os.exec",
            "sys.exit(", "importlib.reload",
            "globals().clear", "locals().clear",
            "setattr(sys,", "sys.setrecursionlimit",
            'open("' + os.path.basename(__file__) + '","w")',
        ]
        src_lower = source.lower()
        for pattern in dangerous:
            if pattern.lower() in src_lower:
                return True
        return False

    def _verify_direct(self, module_source: str) -> Tuple[float, bool, Dict[str, Any]]:
        t0 = time.perf_counter()
        try:
            output = _tick_func(module_source)
            elapsed = time.perf_counter() - t0
        except Exception as e:
            return 0.0, False, {"reason": str(e)[:200], "mode": "direct"}

        fitness = float(np.mean(np.abs(output)))
        if np.isnan(fitness) or np.isinf(fitness):
            return 0.0, False, {"reason": "nan_or_inf_output", "mode": "direct"}

        ref_match = 0.0
        if self._reference_outputs:
            for ref in self._reference_outputs:
                diff = np.linalg.norm(output[:len(ref)] - ref[:len(output)])
                ref_match = max(ref_match, 1.0 / (1.0 + diff))
        fitness = 0.7 * fitness + 0.3 * ref_match
        fitness = float(np.tanh(fitness))

        info = {
            "mode": "direct",
            "elapsed_ms": round(elapsed * 1000, 3),
            "output_norm": float(np.linalg.norm(output)),
            "reference_match": float(ref_match),
        }
        return fitness, True, info

    def _verify_via_sandbox(self, module_source: str) -> Tuple[float, bool, Dict[str, Any]]:
        try:
            sandbox = self._sandbox_class()
            t0 = time.perf_counter()
            result = sandbox.execute(module_source, timeout=self.timeout)
            elapsed = time.perf_counter() - t0
            if hasattr(result, "success") and not result.success:
                return 0.0, False, {"reason": "sandbox_execution_failed", "mode": "sandbox"}
            output_val = float(result.output if hasattr(result, "output") else 0)
            fitness = float(np.tanh(abs(output_val)))
            info = {"elapsed_ms": round(elapsed * 1000, 3), "mode": "sandbox"}
            return fitness, True, info
        except Exception as e:
            return 0.0, False, {"reason": str(e)[:200], "mode": "sandbox"}

    def get_stats(self) -> Dict[str, Any]:
        total = max(1, self._stats["verified"])
        return {
            "total_verified": self._stats["verified"],
            "pass_rate": round(self._stats["passed"] / total, 3),
            "fail_rate": round(self._stats["failed"] / total, 3),
            "sandbox_failure_rate": round(self._stats["sandbox_failures"] / total, 3),
            "self_harm_rate": round(self._stats["self_harm_detected"] / total, 3),
        }


class RecursiveDeployer(BaseModule):
    def __init__(self, backup_dir: Optional[str] = None,
                 rollback_history_size: int = ROLLBACK_HISTORY_SIZE):
        if backup_dir is None:
            backup_dir = DEPLOY_BACKUP_DIR
        self.backup_dir = backup_dir
        self.rollback_history_size = rollback_history_size
        self._version_history: List[VersionRecord] = self._load_version_history()
        self._current_generation: int = len(self._version_history)
        self._rollback_count: int = 0
        self._lock = threading.RLock()
        self._hot_modules: Dict[str, Any] = {}

    def _load_version_history(self) -> List[VersionRecord]:
        if os.path.exists(VERSION_FILE):
            try:
                with open(VERSION_FILE, "r") as f:
                    data = json.load(f)
                return [VersionRecord(**r) for r in data]
            except Exception as e:
                logger.debug("_load_version_history 执行失败: %s", e)
        return []

    def _save_version_history(self) -> None:
        with open(VERSION_FILE, "w") as f:
            json.dump([{
                "generation": r.generation,
                "parent_hash": r.parent_hash,
                "child_hash": r.child_hash,
                "fitness": r.fitness,
                "rolled_back": r.rolled_back,
                "timestamp": r.timestamp,
                "deployment_success": r.deployment_success,
            } for r in self._version_history], f, indent=2)

    def backup_module(self, module_path: str) -> str:
        backup_name = f"gen{self._current_generation}_{os.path.basename(module_path)}"
        backup_path = os.path.join(self.backup_dir, backup_name)
        shutil.copy2(module_path, backup_path)
        return backup_path

    def deploy(self, parent_hash: str, child_hash: str, fitness: float,
               module_path: str, new_source: str) -> bool:
        try:
            self.backup_module(module_path)
            with open(module_path, "w", encoding="utf-8") as f:
                f.write(new_source)

            record = VersionRecord(
                generation=self._current_generation + 1,
                parent_hash=parent_hash,
                child_hash=child_hash,
                fitness=fitness,
                rolled_back=False,
                timestamp=time.time(),
                deployment_success=True,
            )
            self._current_generation += 1
            self._version_history.append(record)
            self._save_version_history()

            logger.info("Deployed gen %d | fitness=%.4f | hash=%s",
                         self._current_generation, fitness, child_hash[:8])
            return True
        except Exception as e:
            logger.error("Deploy failed: %s", e)
            return False

    def rollback(self) -> Optional[int]:
        last = self._version_history[-1] if self._version_history else None
        if last is None:
            return None
        backup_name = f"gen{last.generation}" if len(self._version_history) > 1 else None
        if backup_name is None:
            return None

        for fname in os.listdir(self.backup_dir):
            if fname.startswith(f"gen{last.generation - 1}_"):
                backup_path = os.path.join(self.backup_dir, fname)
                target_path = os.path.join(
                    os.path.dirname(os.path.dirname(self.backup_dir)),
                    os.path.basename(fname).split("_", 1)[1])
                if os.path.exists(backup_path) and os.path.dirname(target_path):
                    shutil.copy2(backup_path, target_path)
                    last.rolled_back = True
                    last.deployment_success = False
                    self._rollback_count += 1
                    self._save_version_history()
                    logger.warning("Rollback to gen %d", last.generation - 1)
                    return last.generation - 1
        return None

    def get_lineage(self) -> List[Dict[str, Any]]:
        return [{
            "generation": r.generation,
            "parent_hash": r.parent_hash[:8] if r.parent_hash else "root",
            "fitness": r.fitness,
            "rolled_back": r.rolled_back,
        } for r in self._version_history]

    def get_stats(self) -> Dict[str, Any]:
        return {
            "current_generation": self._current_generation,
            "rollback_count": self._rollback_count,
            "history_size": len(self._version_history),
            "latest_fitness": self._version_history[-1].fitness if self._version_history else 0.0,
        }

    def register_hot_module(self, name: str, module: Any) -> None:
        self._hot_modules[name] = module

    def hot_reload(self, name: str, new_source: str) -> bool:
        if name not in self._hot_modules:
            return False
        try:
            local_ns: Dict[str, Any] = {}
            exec(new_source, {"np": np}, local_ns)
            if "compute" not in local_ns:
                return False
            self._hot_modules[name] = local_ns["compute"]
            return True
        except Exception as e:
            logger.warning("hot_reload 执行失败: %s", e)
            return False


class RecursionGuardImprove(BaseModule):
    def __init__(self, max_depth: int = MAX_RECURSION_DEPTH,
                 max_generations_per_hour: int = 20,
                 min_fitness_gain: float = 0.001):
        self.max_depth = max_depth
        self.max_generations_per_hour = max_generations_per_hour
        self.min_fitness_gain = min_fitness_gain
        self._generation_timestamps: List[float] = []
        self._fitness_trajectory: List[float] = []
        self._halted: bool = False
        self._halt_reason: str = ""
        self._lock = threading.RLock()

    def check(self, depth: int, fitness: float) -> Tuple[bool, str]:
        if self._halted:
            return False, self._halt_reason

        if depth >= self.max_depth:
            self._halted = True
            self._halt_reason = f"max_recursion_depth_{self.max_depth}"
            return False, self._halt_reason

        now = time.time()
        self._generation_timestamps.append(now)
        self._fitness_trajectory.append(fitness)

        recent = [t for t in self._generation_timestamps if t > now - 3600]
        if len(recent) > self.max_generations_per_hour:
            self._halted = True
            self._halt_reason = "generation_rate_exceeded"
            return False, self._halt_reason

        if len(self._fitness_trajectory) >= 3:
            recent_fit = self._fitness_trajectory[-3:]
            if recent_fit[-1] < recent_fit[0] * (1.0 + self.min_fitness_gain):
                if all(d < self.min_fitness_gain for d in np.abs(np.diff(recent_fit))):
                    pass

        return True, "proceed"

    def track_deployment(self, success: bool, depth: int, parent_hash: str,
                          child_hash: str, fitness: float) -> Dict[str, Any]:
        check_ok, reason = self.check(depth, fitness)
        return {
            "allowed": check_ok,
            "reason": reason,
            "depth": depth,
            "depth_remaining": max(0, self.max_depth - depth - 1),
            "fitness": fitness,
        }

    def get_stats(self) -> Dict[str, Any]:
        now = time.time()
        recent_1h = len([t for t in self._generation_timestamps if t > now - 3600])
        return {
            "depth_used": len(self._fitness_trajectory),
            "depth_max": self.max_depth,
            "depth_remaining": max(0, self.max_depth - len(self._fitness_trajectory)),
            "generations_last_hour": recent_1h,
            "halted": self._halted,
            "halt_reason": self._halt_reason,
            "fitness_trajectory": self._fitness_trajectory[-10:] if self._fitness_trajectory else [],
        }

    def reset(self) -> None:
        self._halted = False
        self._halt_reason = ""
        self._generation_timestamps.clear()
        self._fitness_trajectory.clear()


class RecursiveSelfImproverImprove(BaseModule):
    def __init__(self, max_depth: int = MAX_RECURSION_DEPTH,
                 backup_dir: Optional[str] = None,
                 use_sandbox: bool = False,
                 auto_deploy: bool = False,
                 target_module_path: Optional[str] = None):
        if backup_dir is None:
            backup_dir = DEPLOY_BACKUP_DIR
        self.verifier = AutoVerifier(use_external_sandbox=use_sandbox)
        self.deployer = RecursiveDeployer(backup_dir=backup_dir)
        self.guard = RecursionGuardImprove(max_depth=max_depth)
        self.auto_deploy = auto_deploy
        self.target_module_path = target_module_path
        self._current_depth: int = 0
        self._parent_hash: str = "root"
        self._self_improving: bool = False
        self._improvement_thread: Optional[threading.Thread] = None

    def bootstrap_reference(self, reference_module_source: str) -> None:
        output = _tick_func(reference_module_source)
        self.verifier.add_reference(output)
        self._parent_hash = _hash_module(reference_module_source)
        logger.info("Bootstrap reference | hash=%s | output_norm=%.4f",
                     self._parent_hash[:8], float(np.linalg.norm(output)))

    def evaluate_child(self, child_source: str) -> Dict[str, Any]:
        child_hash = _hash_module(child_source)
        verdict, fitness, info = self.verifier.verify(
            child_source, recursion_depth=self._current_depth,
            max_depth=self.guard.max_depth)

        allowed, guard_reason = self.guard.check(self._current_depth, fitness)

        result = {
            "verdict": verdict.value,
            "fitness": fitness,
            "child_hash": child_hash[:8],
            "info": info,
            "can_deploy": allowed and verdict == Verdict.PASS,
            "guard_reason": guard_reason,
            "depth": self._current_depth,
        }
        return result

    def improve_one_cycle(self, child_source: str,
                           target_path: Optional[str] = None) -> Dict[str, Any]:
        child_hash = _hash_module(child_source)
        verdict, fitness, info = self.verifier.verify(
            child_source, recursion_depth=self._current_depth,
            max_depth=self.guard.max_depth)

        allow, reason = self.guard.check(self._current_depth, fitness)

        result: Dict[str, Any] = {
            "verdict": verdict.value,
            "fitness": fitness,
            "child_hash": child_hash[:8],
            "parent_hash": self._parent_hash[:8],
            "depth": self._current_depth,
            "deployed": False,
            "rolled_back": False,
        }

        if not allow:
            result["reason"] = reason
            return result

        if verdict != Verdict.PASS:
            result["reason"] = verdict.value
            return result

        deploy_path = target_path or self.target_module_path
        if deploy_path and self.auto_deploy and os.path.exists(deploy_path):
            deployed = self.deployer.deploy(
                self._parent_hash, child_hash, fitness,
                deploy_path, child_source)
            if deployed:
                self._parent_hash = child_hash
                self._current_depth += 1
                result["deployed"] = True
                result["depth"] = self._current_depth

        return result

    def run_self_improvement_loop(self, child_generator: Callable[[], str],
                                   max_cycles: int = 3,
                                   interval_seconds: float = 0.0) -> List[Dict[str, Any]]:
        self._self_improving = True
        results: List[Dict[str, Any]] = []
        cycle = 0
        while cycle < max_cycles and self._self_improving:
            if self.guard._halted:
                break
            child_source = child_generator()
            target = self.target_module_path
            result = self.improve_one_cycle(child_source, target)
            results.append(result)
            if not result["deployed"]:
                break
            cycle += 1
            if interval_seconds > 0:
                time.sleep(interval_seconds)
        self._self_improving = False
        return results

    def stop(self) -> None:
        self._self_improving = False

    def rollback(self) -> Optional[int]:
        return self.deployer.rollback()

    def get_lineage(self) -> List[Dict[str, Any]]:
        return self.deployer.get_lineage()

    def get_stats(self) -> Dict[str, Any]:
        return {
            "verifier": self.verifier.get_stats(),
            "deployer": self.deployer.get_stats(),
            "guard": self.guard.get_stats(),
            "current_depth": self._current_depth,
            "auto_deploy": self.auto_deploy,
        }

    def reset(self) -> None:
        self._current_depth = 0
        self._parent_hash = "root"
        self.guard.reset()
        self.verifier = AutoVerifier()
        self.deployer = RecursiveDeployer(backup_dir=self.deployer.backup_dir)
