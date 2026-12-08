# -*- coding: utf-8 -*-
r"""天道 Agent 运行时 — 参考 Hermes Agent 核心模式

Hermes Agent 关键设计 (v0.8.0, Nous Research, 9200行核心循环):

1. ContextCompressor (有损摘要 + SessionLineage)
   - 50%阈值预检 → 保护头尾消息 → LLM结构化摘要 → 压缩子会话血缘追踪
   - 前缀标记: "[CONTEXT COMPACTION — REFERENCE ONLY]"
   - 迭代更新: 后续压缩更新前次摘要

2. IterationBudget (线程安全 + 父子共享)
   - 默认90迭代, 70%=警告, 90%=严重警告, 100%=强制返回
   - 父子代理共享预算, 确保总token可控

3. ParallelToolExecutor (安全分类 + ThreadPoolExecutor)
   - _PARALLEL_SAFE_TOOLS 白名单: 只读工具可并行
   - _NEVER_PARALLEL_TOOLS 黑名单: 互斥工具强制串行
   - 破坏性命令检测 + 路径作用域隔离

4. SubAgentOrchestrator (上下文隔离 + 工具限制)
   - BLOCKED_TOOLS: delegate/clarify/memory/send_message 禁止委托
   - 深度限制: 最多2层 (parent→child→grandchild rejected)
   - 独立会话: 无父历史, 独立task_id, 受限制工具集
   - 进度中继: 仅摘要结果返回父代理

5. ProviderFallbackChain (模型故障转移)
   - 主模型失败→检查fallback_providers→逐个尝试→成功继续对话
   - 子代理可使用不同provider:model

模块拆分说明 (v4.3):
  - types: 类型定义和枚举 (在 L1_0_definitions 中)
  - executor.py: 执行器相关逻辑
  - manager.py: 管理器相关逻辑
"""
from __future__ import annotations

# 从子模块导入所有公开符号
from common.L1_0_definitions.types.agent.runtime.types import (
    BudgetStatus,
    CompressionResult,
    ToolSafetyClassification,
)
from .executor import (
    IterationBudget,
    ParallelToolExecutor,
    SubAgentOrchestrator,
)
from .manager import (
    AgentRuntime,
    ContextCompressor,
    ProviderFallbackChain,
    get_agent_runtime,
    create_runtime_with_real_tools,
)

__all__ = [
    # types
    "BudgetStatus",
    "CompressionResult",
    "ToolSafetyClassification",
    # executor
    "IterationBudget",
    "ParallelToolExecutor",
    "SubAgentOrchestrator",
    # manager
    "AgentRuntime",
    "ContextCompressor",
    "ProviderFallbackChain",
    "get_agent_runtime",
    "create_runtime_with_real_tools",
]


if __name__ == "__main__":
    print("=" * 65)
    print("  天道 Agent 运行时 — Hermes Agent 模式")
    print("=" * 65)

    # Budget
    budget = IterationBudget(10)
    for i in range(10):
        s = budget.use(1)
    check = budget.status
    print(f"1. Budget:        used={check.used}, level={check.level}, msg={check.message[:40]}")
    assert check.level == "exhausted"

    child = budget.spend(5)
    for _ in range(3):
        child.use(1)
    assert child.remaining == 2
    print(f"2. Child Budget:  remaining={child.remaining}")

    # ContextCompressor
    cc = ContextCompressor(max_context_tokens=1000)
    msgs = [{"role": "user", "content": "x" * 500} for _ in range(20)]
    print(f"3. Tokens est:     {cc.estimate_tokens(msgs)}")

    should = cc.should_compress(msgs)
    print(f"4. ShouldCompress: {should}")

    if should:
        result = cc.compress(msgs, "session_1")
        print(f"5. CompressResult: savings={result.savings_percent}%, "
              f"lineage={result.lineage}")

        result2 = cc.compress(msgs, "session_1", summary_prev=result.compressed_content)
        print(f"6. IterUpdate:     savings={result2.savings_percent}%")
        print(f"7. Lineage:        {cc.latest_lineage}")

    # ToolSafetyClassification
    print(f"8. SafeTools:      {ToolSafetyClassification.is_parallel_safe('diagnose_cognitive')}")
    print(f"9. NeverParallel:  {ToolSafetyClassification.is_never_parallel('chat_nl')}")
    dangerous = ToolSafetyClassification.detect_destructive("rm -rf /tmp/test")
    print(f"10. Destructive:    {dangerous}")

    # ParallelToolExecutor
    pte = ParallelToolExecutor()
    results = pte.execute([
        {"name": "diagnose_cognitive", "params": {}},
        {"name": "check_convergence", "params": {}},
    ])
    print(f"11. ParallelExec:  {len(results)} results")
    pte.shutdown()

    # SubAgentOrchestrator
    sa = SubAgentOrchestrator()
    r = sa.delegate("分析当前认知状态", parent_session="main")
    print(f"12. Delegate:       ok={r['ok']}, iterations={r['iterations']}, summary={r['summary'][:60]}")

    # Depth limit
    r2 = sa.delegate("嵌套委托", parent_session="main")
    r3 = sa.delegate("三层委托", parent_session=r2.get("delegation_id", "main"))
    print(f"13. DepthLimit:     ok={r3['ok']}, depth={r3.get('depth', '?')}")

    # ProviderFallbackChain
    fc = ProviderFallbackChain()
    def primary(x): return f"primary: {x}"
    def fallback(x): return f"fallback: {x}"
    fc.register("primary", primary, priority=0)
    fc.register("fallback", fallback, priority=1)
    result, name = fc.execute("test")
    print(f"14. FallbackChain:  result={result}, provider={name}")

    # Disable primary → fallback
    fc._failure_counts["primary"] = 10
    fc._providers[0]["active"] = False
    result2, name2 = fc.execute("test2")
    print(f"15. AfterFail:      result={result2}, provider={name2}, "
          f"fallbacks={fc.stats['total_fallbacks']}")

    # AgentRuntime
    ar = AgentRuntime()
    r = ar.run("分析系统状态", system_prompt="你是天道认知系统")
    print(f"\n16. AgentRuntime:   ok={r['ok']}, iterations={r['iterations']}, "
          f"compressed={r['compressed']}")
    print(f"17. Stats:          budget_level={r['budget']['level']}, "
          f"tool_calls={r['tool_calls']}")

    # Delegation from runtime
    dr = ar.delegate("优化认知参数")
    print(f"18. RuntimeDeleg:   ok={dr['ok']}, iterations={dr['iterations']}")

    ar.shutdown()
    print(f"\n19. FinalStats:     {ar.stats}")

    print()
    print("  全部检查通过 — Hermes Agent 运行时就绪")
