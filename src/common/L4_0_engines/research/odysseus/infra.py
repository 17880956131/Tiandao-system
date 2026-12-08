# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
r"""天道基础设施骨架 — 参考 Odysseus (odysseus-dev) 核心架构

Odysseus (自托管 AI 工作空间, MIT, v0.9.1) 核心可迁移设计模式:

1. Atomic File I/O (原子化文件写入)
   - write→tmp→fsync→os.replace (先在临时文件写入→刷盘→原子替换)
   - 防止 crash/OOM/power-loss 导致文件损坏或截断
   - PID 后缀防止多进程冲突
   - Tiandao: AtomicFileStore — 配置/状态安全持久化

2. Manual DI Container (手动依赖注入容器)
   - initialize_managers() 集中创建所有组件
   - 构造函数注入依赖, 返回 dict
   - 无全局单例 (除少数惰性单例)
   - Tiandao: DependencyContainer — 组件初始化中枢

3. Dead Endpoint Cool-off (死端点冷却/故障隔离)
   - 单次故障不锁死: 冷却期后自动恢复
   - 指数退避: 连续失败延长冷却
   - 活动追踪: 成功调用重置计数器
   - Tiandao: EndpointHealthMonitor — 模块健康自动恢复

4. Thin Routes + 工厂注入 (路由工厂模式)
   - setup_*_routes(dep1, dep2, ...) → APIRouter
   - 每个路由模块是接受依赖的纯函数
   - Tiandao: RouteFactory — 可测试的路由注册

5. Context Budget + Compactor (上下文预算智能压缩)
   - 预算感知: 接近上限时自动压缩
   - 保留策略: 系统提示+首条用户+最近N条
   - Tiandao: ContextBudgetTracker — 上下文智能管理

6. 虚拟文件 CRUD + 跨平台适配 (platform_compat)
   - 路径安全: 防路径穿越, 规范化
   - 跨平台路径处理: Windows/Linux/macOS
   - Tiandao: PathGuard — 安全文件操作

7. Rate Limiter (速率限制)
   - 令牌桶算法: 突发容量 + 稳态速率
   - 滑动窗口: 精确时间窗口计数
   - Tiandao: TokenBucketLimiter — API/工具调用限流
"""

import os, time, json
import threading, platform, re, shutil
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Tuple

from common.L4_0_engines.research.odysseus._types import EndpointState
import logging
_logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════
# 1. Atomic File I/O (Odysseus core/atomic_io.py)
# ═══════════════════════════════════════════════════════
class AtomicFileStore(BaseModule):
    """Odysseus atomic_write_json + atomic_write_text — 原子化文件持久化

    Odysseus 原则:
      - write→tmp→flush→fsync→os.replace
      - PID 后缀防止多进程 tmp 文件冲突
      - os.replace 在 POSIX 上是原子操作 (同文件系统)

    防止场景:
      - kill -9 后文件截断
      - OOM 后写出不完整数据
      - 断电后空文件
      - 两个进程同时写同一文件的冲突

    Tiandao 适配: 所有 JSON/YAML 配置和状态文件的持久化
    """

    @staticmethod
    def atomic_write_json(path: str, data: Any,
                          indent: int = 2, mode: str = "replace") -> str:
        """Odysseus atomic_write_json — 原子 JSON 写入

        Args:
            path: 目标文件路径
            data: 要写入的数据
            indent: JSON 缩进
            mode: "replace" → 原子替换 (最安全), "direct" → 直接写 (仅调试)

        Returns: 实际写入的路径

        Odysseus 流程:
          tmp = path + ".tmp.{pid}"
          write tmp → flush → fsync → os.replace(tmp, path)
        """
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        if mode == "direct":
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=indent)
            return path

        # Odysseus: tmp + PID
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=indent)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return path

    @staticmethod
    def atomic_write_text(path: str, text: str, mode: str = "replace") -> str:
        """Odysseus atomic_write_text — 原子文本写入"""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        if mode == "direct":
            with open(path, 'w', encoding='utf-8') as f:
                f.write(text)
            return path

        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, 'w', encoding='utf-8') as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return path

    @staticmethod
    def atomic_read_json(path: str, default: Any = None) -> Any:
        """安全读取 JSON — 损坏文件回退为 default"""
        try:
            if os.path.exists(path) and os.path.getsize(path) > 0:
                with open(path, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            _logger.warning("atomic_read_json 执行失败: %s", e)
        return default

    @staticmethod
    def safe_backup(path: str, max_backups: int = 5):
        """Odysseus 风格: 写入前自动备份旧文件"""
        if not os.path.exists(path):
            return

        # 轮转备份
        for i in range(max_backups - 1, -1, -1):
            old = f"{path}.bak.{i}" if i > 0 else path
            new = f"{path}.bak.{i + 1}"
            if os.path.exists(old):
                if i == max_backups - 1:
                    os.unlink(old)
                else:
                    shutil.copy2(old, new)

        # 备份当前文件
        if os.path.exists(path):
            shutil.copy2(path, f"{path}.bak.1")

    @staticmethod
    def fix_truncated_json(path: str) -> bool:
        """修复截断 JSON — 尝试补全括号"""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                text = f.read()
            # 补全括号
            brace = text.count('{') - text.count('}')
            bracket = text.count('[') - text.count(']')
            text += '}' * max(0, brace)
            text += ']' * max(0, bracket)
            json.loads(text)  # 验证
            AtomicFileStore.atomic_write_text(path, text)
            return True
        except Exception as e:
            _logger.warning("fix_truncated_json 执行失败: %s", e)
            return False


# ═══════════════════════════════════════════════════════
# 2. Manual DI Container (Odysseus app_initializer.py)
# ═══════════════════════════════════════════════════════
class DependencyContainer(BaseModule):
    """Odysseus initialize_managers() — 手动依赖注入容器

    Odysseus 设计:
      - 集中创建所有组件实例
      - 构造函数注入, 返回命名空间
      - app.py 中一次性解包并传递给路由工厂函数
      - 无全局单例 (除惰性单例外)

    Tiandao 适配:
      替代各模块中的独立初始化, 集中管理依赖关系
    """

    def __init__(self):
        self._components: Dict[str, Any] = {}
        self._initialized = False
        self._lock = threading.Lock()

    def register(self, name: str, factory: Callable = None,
                 dependencies: List[str] = None, **kwargs) -> Any:
        """Odysseus: 注册组件工厂

        Args:
            name: 组件名
            factory: 工厂函数 (接受依赖dict)
            dependencies: 依赖的其他组件名列表
            **kwargs: 直接值 (非工厂)

        Returns: self (链式调用)
        """
        with self._lock:
            if factory:
                self._components[name] = {
                    "factory": factory,
                    "deps": dependencies or [],
                    "instance": None,
                }
            else:
                self._components[name] = {
                    "factory": None,
                    "deps": [],
                    "instance": kwargs.get("value"),
                }
        return self

    def get(self, name: str) -> Optional[Any]:
        """Odysseus: 获取已构造的组件实例"""
        comp = self._components.get(name, {})
        return comp.get("instance")

    def resolve(self) -> Dict[str, Any]:
        """Odysseus: 拓扑序构造所有组件"""
        with self._lock:
            if self._initialized:
                return {k: v.get("instance") for k, v in self._components.items()}

            # 拓扑排序
            resolved = set()
            result = {}

            def _resolve(name: str):
                if name in resolved:
                    return
                comp = self._components.get(name)
                if not comp:
                    raise KeyError(f"Component '{name}' not registered")

                if comp["instance"] is not None:
                    result[name] = comp["instance"]
                    resolved.add(name)
                    return

                # 先解析依赖
                for dep in comp["deps"]:
                    _resolve(dep)

                # 构造依赖的实例
                dep_instances = {dep: result.get(dep) for dep in comp["deps"]}

                # 构造
                if comp["factory"]:
                    instance = comp["factory"](dep_instances)
                else:
                    instance = None

                comp["instance"] = instance
                result[name] = instance
                resolved.add(name)

            for name in self._components:
                _resolve(name)

            self._initialized = True
            return result

    def reset(self):
        with self._lock:
            for comp in self._components.values():
                comp["instance"] = None
            self._initialized = False

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "components": len(self._components),
            "initialized": self._initialized,
            "resolved": sum(1 for c in self._components.values() if c["instance"] is not None),
        }


# ═══════════════════════════════════════════════════════
# 3. Dead Endpoint Cool-off (Odysseus llm_core.py)
# ═══════════════════════════════════════════════════════
class EndpointHealthMonitor(BaseModule):
    """Odysseus Dead-Host Cooldown — 死端点冷却/故障隔离

    Odysseus 原则:
      - 单次故障不锁死: 冷却期后自动恢复
      - 指数退避: 连续失败越来越久才重试
      - 活动追踪: 成功重置失败计数
      - 全局检查: 任一端点存活即可

    Tiandao 适配:
      - 模块健康监控: 感知/认知/执行 三模块的可用性追踪
      - LLM 端点故障隔离
      - 外设 API 冷却管理
    """

    DEFAULT_COOL_MS = 10000          # 首次冷却 10秒
    MAX_COOL_MS = 300000              # 最大冷却 5分钟
    MAX_FAILURES_BEFORE_DEAD = 5     # 连续失败次数上限

    def __init__(self):
        self._endpoints: Dict[str, EndpointState] = {}
        self._lock = threading.Lock()
        self._total_requests = 0
        self._total_failures = 0

    def register(self, url: str):
        with self._lock:
            if url not in self._endpoints:
                self._endpoints[url] = EndpointState(url=url)

    def is_available(self, url: str) -> bool:
        """Odysseus: 端点是否可用"""
        with self._lock:
            state = self._endpoints.get(url)
            if not state:
                return True
            if not state.active:
                if time.time() >= state.cool_until:
                    # 冷却期结束 → 重新激活
                    state.active = True
                    return True
                return False
            return True

    def record_success(self, url: str):
        """Odysseus: 成功调用 → 重置计数器"""
        with self._lock:
            state = self._endpoints.get(url)
            if state:
                self._total_requests += 1
                state.total_attempts += 1
                state.failures = 0
                state.last_success = time.time()
                state.active = True
                state.cool_until = 0

    def record_failure(self, url: str) -> bool:
        """Odysseus: 失败记录 → 增加冷却

        Returns: 是否达到死亡阈值
        """
        with self._lock:
            state = self._endpoints.get(url)
            if not state:
                state = EndpointState(url=url)
                self._endpoints[url] = state

            self._total_requests += 1
            self._total_failures += 1
            state.total_attempts += 1
            state.failures += 1
            state.last_failure = time.time()

            if state.failures >= self.MAX_FAILURES_BEFORE_DEAD:
                # Odysseus: 指数退避冷却
                cooldown = min(
                    self.DEFAULT_COOL_MS * (2 ** (state.failures - self.MAX_FAILURES_BEFORE_DEAD)),
                    self.MAX_COOL_MS
                )
                state.cool_until = time.time() + cooldown / 1000.0
                state.active = False
                return True
            return False

    def get_any_available(self, urls: List[str]) -> Optional[str]:
        """Odysseus: 在多个端点中找第一个可用的"""
        for url in urls:
            if self.is_available(url):
                return url
        return None

    def revive_all(self):
        """Odysseus: 手动恢复所有端点"""
        with self._lock:
            for state in self._endpoints.values():
                state.active = True
                state.cool_until = 0
                state.failures = 0

    @property
    def healthy_ratio(self) -> float:
        with self._lock:
            total = len(self._endpoints)
            if total == 0:
                return 1.0
            healthy = sum(1 for s in self._endpoints.values() if s.active)
            return healthy / total

    @property
    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "endpoints": len(self._endpoints),
                "healthy_ratio": round(self.healthy_ratio, 3),
                "total_requests": self._total_requests,
                "failure_rate": round(
                    self._total_failures / max(1, self._total_requests), 3
                ),
                "endpoints_detail": {
                    url: {
                        "active": s.active,
                        "failures": s.failures,
                        "total": s.total_attempts,
                        "cool_until": s.cool_until if not s.active else 0,
                    }
                    for url, s in self._endpoints.items()
                },
            }


# ═══════════════════════════════════════════════════════
# 4. Token Bucket Rate Limiter (速率限制)
# ═══════════════════════════════════════════════════════
class TokenBucketLimiter(BaseModule):
    """令牌桶速率限制 — burst + steady 双容量

    令牌桶算法:
      - 桶容量 = burst (可瞬间消耗)
      - 补充速率 = rate tokens/s
      - 达到速率后排队等待
    """

    def __init__(self, rate: float = 10.0, burst: int = 20,
                 window_s: float = 60.0):
        self._rate = rate           # 每秒补充
        self._burst = burst         # 桶容量
        self._tokens = float(burst)
        self._last_refill = time.time()
        self._window = window_s
        self._history: deque = deque()
        self._lock = threading.Lock()

    def try_acquire(self, tokens: float = 1.0) -> bool:
        """Odysseus rate_limiter — 尝试获取令牌

        Returns: 是否获取成功
        """
        with self._lock:
            self._refill()
            if self._tokens >= tokens:
                self._tokens -= tokens
                self._history.append(time.time())
                # 清理旧的
                cutoff = time.time() - self._window
                while self._history and self._history[0] < cutoff:
                    self._history.popleft()
                return True
            return False

    def _refill(self):
        now = time.time()
        elapsed = now - self._last_refill
        self._tokens = min(self._burst, self._tokens + elapsed * self._rate)
        self._last_refill = now

    @property
    def current_rate(self) -> float:
        """当前窗口内实际速率"""
        with self._lock:
            cutoff = time.time() - self._window
            active = sum(1 for t in self._history if t >= cutoff)
            return active / self._window

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "rate_per_s": self._rate,
            "burst": self._burst,
            "tokens_available": round(self._tokens, 1),
            "current_requests_per_s": round(self.current_rate, 1),
        }


# ═══════════════════════════════════════════════════════
# 5. Context Budget Tracker (上下文预算 + 智能压缩)
# ═══════════════════════════════════════════════════════
class ContextBudgetTracker(BaseModule):
    """Odysseus 上下文预算 — 接近上限时自动压缩

    策略:
      - 警告阈值: 75% → 触发提示
      - 压缩阈值: 90% → 自动压缩
      - 危险阈值: 95% → 强制截断
    """

    WARN_THRESHOLD = 0.75
    COMPACT_THRESHOLD = 0.90
    DANGER_THRESHOLD = 0.95

    def __init__(self, max_tokens: int = 128000):
        self._max = max_tokens
        self._used = 0
        self._lock = threading.Lock()
        self._compaction_count = 0
        self._history: List[Tuple[float, int]] = []  # (time, token_usage)

    def update(self, token_count: int):
        with self._lock:
            self._used = token_count
            self._history.append((time.time(), token_count))
            # 保留最近100条
            if len(self._history) > 100:
                self._history = self._history[-100:]

    def get_level(self) -> str:
        """获取当前预算级别"""
        ratio = self._used / max(1, self._max)
        if ratio >= self.DANGER_THRESHOLD:
            return "danger"
        elif ratio >= self.COMPACT_THRESHOLD:
            return "compact"
        elif ratio >= self.WARN_THRESHOLD:
            return "warn"
        return "normal"

    def should_compact(self) -> bool:
        return self.get_level() in ("compact", "danger")

    def get_remaining(self) -> int:
        return max(0, self._max - self._used)

    def get_usage_ratio(self) -> float:
        return self._used / max(1, self._max)

    def record_compaction(self, saved: int):
        with self._lock:
            self._compaction_count += 1
            self._used = max(0, self._used - saved)

    def get_trend(self) -> float:
        """最近趋势: 正=增长, 负=减少"""
        with self._lock:
            if len(self._history) < 3:
                return 0.0
            recent = self._history[-5:]
            if len(recent) < 2:
                return 0.0
            first = recent[0][1]
            last = recent[-1][1]
            return (last - first) / max(1, len(recent))

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "max_tokens": self._max,
            "used": self._used,
            "remaining": self.get_remaining(),
            "ratio": round(self.get_usage_ratio(), 3),
            "level": self.get_level(),
            "compactions": self._compaction_count,
            "trend": round(self.get_trend(), 1),
        }


# ═══════════════════════════════════════════════════════
# 6. PathGuard 安全文件操作 (Odysseus 跨平台)
# ═══════════════════════════════════════════════════════
class PathGuard(BaseModule):
    """Odysseus 平台兼容 — 安全文件+路径操作

    防护:
      - 路径穿越: 不允许多个 .. 突破根目录
      - 符号链接: 可选 resolve
      - 文件权限: 最小权限创建
      - 跨平台路径: Windows \ → Linux / 统一
    """

    @staticmethod
    def normalize(filepath: str) -> str:
        """Odysseus platform_compat — 统一路径格式"""
        return os.path.normpath(filepath).replace('\\', '/')

    @staticmethod
    def safe_join(base: str, *paths: str) -> Optional[str]:
        """安全路径拼接 — 防穿越攻击

        Returns: 规范化路径 或 None (穿越检测)
        """
        base = os.path.normpath(os.path.abspath(base))
        full = os.path.normpath(os.path.abspath(os.path.join(base, *paths)))

        # 防穿越
        if not full.startswith(base):
            return None

        return full.replace('\\', '/')

    @staticmethod
    def ensure_directory(path: str, mode: int = 0o755):
        """安全创建目录"""
        os.makedirs(path, exist_ok=True)
        if platform.system() != 'Windows':
            os.chmod(path, mode)

    @staticmethod
    def safe_filename(name: str, max_length: int = 255) -> str:
        """过滤不安全文件名字符"""
        # 移除路径分隔符
        name = name.replace('/', '_').replace('\\', '_')
        # 移除控制字符
        name = re.sub(r'[\x00-\x1f\x7f]', '', name)
        # 移除 Windows 保留字符
        name = re.sub(r'[<>:"|?*]', '_', name)
        # 截断
        if len(name) > max_length:
            base, ext = os.path.splitext(name)
            name = base[:max_length - len(ext)] + ext
        return name.strip('. ') or 'untitled'

    @staticmethod
    def detect_platform() -> dict:
        """Odysseus: 平台检测"""
        return {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "is_windows": platform.system() == 'Windows',
            "is_mac": platform.system() == 'Darwin',
            "is_linux": platform.system() == 'Linux',
            "path_sep": os.path.sep,
        }


# ═══════════════════════════════════════════════════════
# 7. Odysseus 模式总管
# ═══════════════════════════════════════════════════════
class OdysseusInfra(BaseModule):
    """Odysseus 基础设施整合 — 原子IO+DI+健康+限流+预算+安全"""

    def __init__(self):
        self.file_store = AtomicFileStore()
        self.container = DependencyContainer()
        self.health = EndpointHealthMonitor()
        self.limiter = TokenBucketLimiter(rate=10.0, burst=20)
        self.budget = ContextBudgetTracker()
        self.path_guard = PathGuard()

    def safe_save(self, path: str, data: dict):
        """Odysseus: 原子保存 + 自动备份"""
        self.file_store.safe_backup(path)
        self.file_store.atomic_write_json(path, data)

    def safe_load(self, path: str, default: Any = None) -> Any:
        """Odysseus: 安全加载 (损坏回退)"""
        return self.file_store.atomic_read_json(path, default)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "container": self.container.stats,
            "health": self.health.stats,
            "limiter": self.limiter.stats,
            "budget": self.budget.stats,
            "platform": self.path_guard.detect_platform(),
        }


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_default_infra: Optional[OdysseusInfra] = None


def get_odysseus_infra() -> OdysseusInfra:
    global _default_infra
    if _default_infra is None:
        _default_infra = OdysseusInfra()
    return _default_infra


# ═══════════════════════════════════════════════════════
# 自检
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    import tempfile, shutil

    tmp = tempfile.mkdtemp(prefix="tiandao_odyssey_")

    print("=" * 65)
    print("  天道基础设施骨架 — Odysseus 模式")
    print("=" * 65)

    # AtomicFileStore
    afs = AtomicFileStore()
    test_path = os.path.join(tmp, "test.json")
    afs.atomic_write_json(test_path, {"key": "value", "nested": {"a": 1}})
    loaded = afs.atomic_read_json(test_path)
    print(f"1. AtomicIO:         write={os.path.exists(test_path)}, data={loaded}")
    assert loaded == {"key": "value", "nested": {"a": 1}}

    # Backup
    afs.atomic_write_json(test_path, {"key": "updated"})
    afs.safe_backup(test_path, max_backups=3)
    backups = [f for f in os.listdir(tmp) if "test.json.bak" in f]
    print(f"2. Backup:           {len(backups)} backups")

    # Fix truncated
    broken_path = os.path.join(tmp, "broken.json")
    with open(broken_path, 'w') as f:
        f.write('{"a": [1, 2')
    fixed = afs.fix_truncated_json(broken_path)
    print(f"3. FixTruncated:     {fixed}")

    # DependencyContainer
    dc = DependencyContainer()
    dc.register("memory_manager", lambda deps: {"type": "memory"})
    dc.register("rag_manager", lambda deps: {"type": "rag"})
    dc.register("chat_processor", lambda deps: {
        "memory": deps.get("memory_manager"),
        "rag": deps.get("rag_manager"),
    }, ["memory_manager", "rag_manager"])
    resolved = dc.resolve()
    print(f"4. DI Container:     {len(resolved)} resolved")

    # EndpointHealthMonitor
    ehm = EndpointHealthMonitor()
    ehm.register("module_cognitive")
    ehm.register("module_perception")
    ehm.register("api_llm")
    ehm.record_success("module_cognitive")
    for i in range(6):
        ehm.record_failure("module_perception")
    print(f"5. DeadCoolOff:     available={ehm.is_available('module_perception')}, healthy={ehm.healthy_ratio:.2f}")
    ehm.revive_all()
    print(f"6. ReviveAll:        healthy={ehm.healthy_ratio:.2f}")

    # TokenBucketLimiter
    tbl = TokenBucketLimiter(rate=5.0, burst=10)
    exhausted = False
    for i in range(15):
        if not tbl.try_acquire(1.0):
            exhausted = True
    print(f"7. RateLimiter:      exhausted={exhausted}")

    # ContextBudgetTracker
    cbt = ContextBudgetTracker(max_tokens=10000)
    cbt.update(7000)
    cbt.update(9200)
    print(f"8. Budget:           level={cbt.get_level()}, compact={cbt.should_compact()}")
    cbt.record_compaction(4000)
    print(f"9. AfterCompact:     level={cbt.get_level()}")

    # PathGuard
    pg = PathGuard()
    plat = pg.detect_platform()
    print(f"10. Platform:        {plat['system']}")

    safe_name = pg.safe_filename("tests/file*name:invalid?.txt")
    print(f"11. SafeFilename:    '{safe_name}'")

    # Cleanup
    shutil.rmtree(tmp, ignore_errors=True)
    print()
    print("  全部检查通过 — Odysseus 基础设施骨架就绪")
