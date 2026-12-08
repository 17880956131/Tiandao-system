# 逻辑清册 unknown 层 (自动提取, 逻辑锚定物理位置)

> 由 scripts/extract_logic_inventory.py 生成 — 名字会变, 逻辑锚定在此

本层含真实逻辑连接文件: 4 个


## `mcp_bridge`  [bridge, ⚠孤立, 167行]
- 物理位置: `systems/tiandao/mcp_bridge.py`
- 完整模块路径: `systems.tiandao.mcp_bridge`
- 说明: mcp_bridge.py — 天道系统 MCP 桥接层
  - `def _sess()` 
  - `def _get(path, timeout)` 
  - `def _post(path, data, timeout)` 
  - `def load_tools_schema()` 
  - `def call_tool(tool_name, arguments)` 
  - `def _mcp_serve()` 
  - `def _cli()` 

## `brain_registry`  [registry, 🔗被引用x2, 163行]
- 物理位置: `whole_brain/assembler/brain_registry.py`
- 完整模块路径: `whole_brain.assembler.brain_registry`
- 说明: 认知矩阵组件注册表 — C2 组件统一注册与动态装配入口
  - **class ComponentInfo** — C2 组件注册信息
    - `def load_class(self)` 
  - **class CognitiveComponentRegistry** — 认知矩阵组件注册表（单例）
    - `def __new__(cls)` 
    - `def register(self, info)` — 注册一个组件
    - `def get(self, name)` 
    - `def get_class(self, name)` 
    - `def list_by_category(self, category)` 
    - `def list_by_role(self, role)` 
    - `def list_by_brain_region(self, brain_region)` — 按脑区列出组件
    - `def list_brain_regions(self)` — 列出所有脑区及其组件
    - `def list_all(self)` 
    - `def get_matrix_core_config(self)` — 获取矩阵核心配置
    - `def get_corpus_callosum_config(self)` — 获取胼胝体配置
    - `def get_brain_fluid_config(self)` — 获取脑液编排器配置
    - ... 另 6 个方法
  - `def get_component_registry()` — 获取组件注册表单例（从 YAML 自动加载）

## `mcp_gateway`  [gate, 🔗被引用x1, 157行]
- 物理位置: `systems/tianwang/mcp_gateway.py`
- 完整模块路径: `systems.tianwang.mcp_gateway`
- 说明: 天网 MCP 网关 — 通过标准 MCP 协议暴露 Tiandao 社交感知能力
  - **class TianWangMCPGateway(BaseModule)** — 天网 MCP 网关 — 对标 Agent-Reach MCP Server
    - `def __init__(self)` 
    - `def _get_adapter(self)` 
    - `def _get_scraper(self)` 
    - `def handle_request(self, request)` 
    - `def _call_tool(self, msg_id, tool_name, args)` 
    - `def _tool_doctor(self, _args)` 
    - `def _tool_search_platform(self, args)` 
    - `def _tool_search_all(self, args)` 
    - `def _tool_scrape(self, args)` 
    - `def _tool_set_cookie(self, args)` 
    - `def _tool_read_content(self, args)` 
    - `def _response(self, msg_id, result)` 
    - ... 另 3 个方法
  - `def main()` — MCP 服务器 CLI 入口

## `fusion`  [fusion, ⚠孤立, 55行]
- 物理位置: `systems/tianshu/fusion.py`
- 完整模块路径: `systems.tianshu.fusion`
- 说明: 天书系统 — 知识融合与冲突解决
  - **class KnowledgeFusion(BaseModule)** — 知识融合 — 置信度累积 + 冲突检测 + 时间衰减
    - `def __init__(self, source_weights, alpha, decay_rate)` 
    - `def merge_confidence(self, existing_conf, new_conf, source)` 
    - `def detect_conflicts(self, triple, existing_triples)` 
    - `def apply_time_decay(self, timestamp, current_time)` 
    - `def get_stats(self)` 