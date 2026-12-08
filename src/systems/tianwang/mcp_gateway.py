# -*- coding: utf-8 -*-
"""天网 MCP 网关 — 品牌层向后兼容薄壳

规范入口: systems.perception_gateway.mcp_gateway
"""
from systems.perception_gateway.mcp_gateway import *  # noqa: F401,F403
from systems.perception_gateway.mcp_gateway import (  # noqa: F401
    TianWangMCPGateway,
    PerceptionMCPGateway,
    main,
)


# [P1003] 薄壳补 __main__：原仅 import 不执行 → `python -m systems.tianwang.mcp_gateway`
# 会把进程导入后立即退出（MCP client 读写 stdin 失败 Errno 22）。补 stdio 入口兜底。
if __name__ == "__main__":
    main()
