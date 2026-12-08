# P839 MCPHub 自动发现层（活的触手）设计与验证专项

> **[规则U] 文档溯源块**
> - 作者：徐源泽 + AI 辅助
> - 生成日期：2026-10-20
> - 工具来源：豆包（生成模型版本不可见，如实标注，不编造模型名）
> - AI 代理标识：本文档由 AI 代理按 P145/P168/P363 规则与 P297 验证隔离原则生成
> - 本文档正文标题与文件名编号一致（P839）；代码注释中 `[P838]` 为语义标签不受编号冲突影响

---

## 〇、编号冲突一句话（详见第六章）

本专项初拟编号 **P838**（代码注释 `[P838]` 已按此写入），执行期间他线抢注 `P838_重启验证三线实证.md`，按**规则M（P 编号分配闸门）**本线文档改用 **P839**。代码注释语义标签不改名、不回改生产文件。

---

## 一、背景与范围决策

### 1.1 需求

P835 已落地 MCPHub 运行时管理接口（MCPHubAdminMixin），但外部 MCP server 的接入方式仍是**人工写死 `external_servers` 配置**（当前仅 tianwang_mcp 一条）。本专项把外部 MCP server 接入从"人工写死"升级为**"活的触手"**：自动发现 → 自适应握手 → 信任闸门 → 动态注册。

### 1.2 范围决策（核心硬约束，必须写死）

**用户原话约束："外网连不上，只能连国内的局域网/家庭局域网"。**

由此得出发现层的不可逾越边界：

| 决策项 | 取值 | 理由 |
|--------|------|------|
| 扫描范围 | **只扫本机回环 127.0.0.1 + 从本机网卡推导的 RFC1918 私有段** | 外网不可达，扫外网是无效流量且有安全噪声 |
| RFC1918 私有段 | 127/8、10/8、172.16/12、192.168/16 | 家庭局域网/办公局域网的标准私网段 |
| 非 RFC1918 地址 | **代码写死一律跳过，绝不探测** | `_is_rfc1918` 静态判定，公网/CGNAT/TEST-NET 全部 False |
| 配置 scope 默认值 | `[loopback, lan]` | 两层来源，均为内网 |

**安全边界是写死在代码里的，不是靠配置自觉**：`_is_rfc1918()` 判定逻辑对 4 段 oktet 逐一校验，任何非 RFC1918 地址（含 8.8.8.8、114.114.114.114、100.64.0.1 CGNAT、203.0.113.5 TEST-NET）一律返回 False 并跳过——验证 I 步 8 用例静态+直调双验（见 §4.1）。

---

## 二、设计

### 2.1 候选发现源（四类）

| 来源 | source 标记 | 机制 | 说明 |
|------|------------|------|------|
| 回环端口清单 | `loopback` | TCP connect 探测 127.0.0.1 的 6 个默认端口（3000/5000/8000/8080/8090/9000） | 本机起的 mock/测试 server 主战场 |
| 局域网子网推导 | `lan` | `gethostbyname_ex`（失败降级 `ipconfig` 解析）取本机网卡 IPv4 → 仅保留 RFC1918 地址 → 每个 /24 推导 1..lan_max_hosts 主机 | 主机上限 32，避免扫描风暴；127.x 归 loopback 源不重复扫 |
| 项目网关模块 stdio 候选 | `stdio_gateway` | 递归扫 `src/systems/**/mcp_gateway.py` → 模块路径（如 `systems.tianwang.mcp_gateway`）→ venv python `-m 模块` spawn | 与配置 external_servers 已有项重复则跳过（tianwang_mcp 已在配置） |
| venv 包候选报告 | `venv` | 扫 `.venv/Lib/site-packages` 目录名含 `mcp` 的包 | **仅候选报告**（`error="venv 候选包（仅报告，未自动握手）"`），不握手不注册工具 |

既有 `external_servers`（tianwang_mcp）保留不动，发现层与既有接入链路并存，不替代。

### 2.2 自适应握手

- **帧格式**：换行分隔 JSON-RPC 2.0，与既有 stdio `_rpc` 同帧格式；新增 TCP 客户端 `_disco_tcp_rpc`（`id` 复用 `self._msg_seq`），语义对齐 `_rpc`。
- **握手流程**：TCP connect → `initialize`（宽容跳过——轻量 server 可能无握手，与 `_connect_external_servers` 同语义）→ `tools/list` → 注册工具。
- **stdio 候选**：复用既有 `self._spawn_client/_rpc`，握手与 TCP 同流程。

### 2.3 信任闸门（双层防御，如实描述）

发现的服务**默认 trusted=False → 其工具 `_tool_enabled=False`**，放行通道有二：`mcp_admin trust(server_key)` 运行时放行 / 配置 `discovery.trusted_keys` 预置白名单。

| 防御层 | 机制 | 实测表现（D 步） |
|--------|------|------------------|
| 第一道闸 | 未信任工具 invoke 时，MCPHub 既有启用闸门直接拒绝 | `invoke("mock_echo")` → `ok=False, error='工具已禁用（mcp_admin）: mock_echo'` |
| 第二道闸 | 即便强制 enable 未信任工具，发现层 handler `_call_discovered_external` 内部再查 `info.trusted`，未信任直接返回拒绝文本 | `"未信任的发现服务（server_key=...），请先 mcp_admin trust 或加入配置 discovery.trusted_keys"` |

撞名规则：发现的工具名若已被内部/既有 handler 占用，**一律跳过不覆盖**（与 `_connect_external_servers` 撞名跳过语义一致，内部优先）。

### 2.4 活性维护

- `discover()`：全量发现（loopback+lan TCP 线程池并发 + 网关 stdio spawn + venv 候选报告）；**活记录（ok=True）跳过，死记录（ok=False）复活重探**——重探成功保留原 `discovered_at` 与 `trusted` 标志、先关旧 conn/回收旧 proc 防泄漏、重注册工具（`_register_discovered_tools` 同时认 `trusted_keys` 与记录级 trust 标志）；重探失败更新 error/last_seen 不崩。
- `rescan()`：增量活性重探——只复用既有连接/proc 探测：TCP 连接发 `tools/list`，stdio 探 `proc.poll()`；活→更新 `last_seen`；失联→`ok=False, error='服务消失'` 并**解绑其工具条目**（`_unbind_discovered_tools`），但 `_discovered_servers` 记录保留。
- venv 候选不参与 rescan。
- **周期自动 rescan（P839 第二波新增，MCPHubRescanMixin）**：`rescan_interval_seconds>0` 且 discovery enabled 时启动 daemon 线程（惯例对齐 `distributed/compute/master_server.py`），线程循环 = `rescan()`→`discover()`（先解绑失联、再复活死 key/发现新服务）；间隔 `max(1.0, cfg)` 钳制防热循环；interval<=0 不启动；stop Event 提供 `_disco_stop_periodic()` 停止句柄；线程体 L8 异常不外抛。

### 2.5 扫描安全

| 约束 | 取值 | 作用 |
|------|------|------|
| TCP connect | 只读探测，不发送业务数据（仅 initialize/tools/list 握手帧） | 最小侵入 |
| 超时钳制 | 200~500ms（配置 connect_timeout_ms=300，代码内 max(200,min(500,cfg))） | 单候选不阻塞 |
| 并发上限 | max_concurrency=32（ThreadPoolExecutor） | 不做全端口风暴 |
| 候选上限 | max_candidates=50（tcp_cands 截断） | 防爆 |
| 失败处理 | 未监听端口 connect 拒绝**安静跳过**，不重试、不记 error | 无端口风暴 |

---

## 三、实现

### 3.1 文件清单与挂接点

| 文件 | 变动 | 行数（实测） | 说明 |
|------|------|------------|------|
| `src/common/L4_0_engines/cognitive/mcp_hub_discovery_mixin.py` | **新增**（第二波改：复活语义） | 499 | `MCPHubDiscoveryMixin`，纯 Mixin 挂接，不新建独立模块（P145）；第二波增死 key 复活重探 + `_register_discovered_tools` 认记录级 trust 标志 |
| `src/common/L4_0_engines/cognitive/mcp_hub_rescan_mixin.py` | **新增（第二波）** | 69 | `MCPHubRescanMixin`，周期自动 rescan daemon 线程（`_rescan_post_init`/`_disco_rescan_loop`/`_disco_stop_periodic`），P168 同范式文件头规则U溯源 |
| `src/common/L4_0_engines/cognitive/mcp_hub.py` | 修改 | 426 | ①import MCPHubDiscoveryMixin + MCPHubRescanMixin；②基类链 `class MCPHub(MCPHubAdminMixin, MCPHubDiscoveryMixin, MCPHubRescanMixin, MCPHubGovernanceMixin, BaseSingleton)`；③`_on_init` 尾部 `self._discovery_post_init(cfg)` → `self._rescan_post_init(cfg)`（均在 `_admin_post_init` 之后）；④`get_activation_report()` 增 `discovered_servers` 段（hasattr 兜底） |
| `src/common/L4_0_engines/cognitive/mcp_hub_admin_mixin.py` | 修改 | 490 | `_ADMIN_ACTIONS` 增 5 动作（discover/rescan/trust/untrust/list_discovered），既有 7 项（list/status/enable/disable/refresh/set_rate_limit/audit）不动；分发分支增 5 条；`_split_handler` 增识 `_call_discovered_external` partial |
| `configs/model/cognitive/mcp_tools.yaml` | 修改 | — | `mcp.discovery` 段新增（11 键，全配置化 P363）；`rescan_interval_seconds` 注释改"已生效：>0 时周期线程自动 rescan+discover（0=关闭）"；`mcp_admin` 工具 description 增 5 动作说明 |
| `configs/model/module_registry/quick_reference.yaml` | 修改 | — | 登记 `mcp_hub:discovery_mixin`（P326 快速索引闸门）；第二波追加 `mcp_hub:rescan_mixin` 条目 |

**P168 行数达标**：两个 mixin Python readlines 口径实测 **499 / 69 行（均 ≤500 达标）**；架构审查 CODE-LEN 硬闸门（1000 行）未触发（新文件未出现在任何 ERROR/WARNING 条目）。

### 3.2 配置化（mcp.discovery 段，11 键全配置化）

| 键 | 默认值 | 作用 |
|----|--------|------|
| enabled | true | 总开关 |
| scope | [loopback, lan] | 探测源（绝不扫外网） |
| loopback_ports | [3000,5000,8000,8080,8090,9000] | 回环端口清单 |
| lan_ports | 同 loopback_ports | 局域网端口清单 |
| lan_max_hosts | 32 | 每 /24 子网主机数上限 |
| connect_timeout_ms | 300 | 探测超时（代码钳制 200~500ms） |
| max_concurrency | 32 | 探测线程池并发上限 |
| rescan_interval_seconds | 300 | 周期 rescan 间隔（**已生效，第二波**：>0 时 MCPHubRescanMixin daemon 线程自动 rescan+discover，0=关闭） |
| trusted_keys | [] | 发现即信任的 server_key 白名单 |
| discover_on_start | false | _on_init 尾部是否自动 discover（默认手动 mcp_admin discover） |
| max_candidates | 50 | TCP 候选上限（防爆） |

---

## 四、验证记录

**验证方式**：实跑（`.venv\Scripts\python.exe tmp\mcp_discovery_verify.py`），非听实现方报告。测试配置全部内存态注入（`MCPHub.get_instance(config=内存dict)`，BaseSingleton 透传 kwargs → `_on_init(config=)` 直接可用，无需 monkeypatch）；**未改动 configs/model/cognitive/mcp_tools.yaml**。mock MCP server：`tmp/mcp_mock_server.py`（TCP 127.0.0.1，换行分隔 JSON-RPC 2.0，暴露 mock_echo/mock_add 两工具）。完整原始记录见 `tmp/mcp_discovery_verify_report.txt`。

### 4.1 A~K 逐项（全 PASS）

| 项 | 结果 | 实测内容 |
|----|------|----------|
| A | PASS | 选空闲端口 bind:0 取端口后释放，子进程起 mock server，读到 MOCK_READY。实测 free_port=55055 |
| B | PASS | 内存态配置实例化 MCPHub（fresh 进程），hub.ok=True；`get_instance(config=)` 入参方式实测可用 |
| C | PASS | `hub.discover()` → ok=True；`_discovered_servers` 含 `tcp_127.0.0.1_55055`；trusted=False；tools=['mock_echo','mock_add'] |
| D | PASS | trust 前 `invoke("mock_echo",{"message":"ping"})` → ok=False，error='工具已禁用（mcp_admin）: mock_echo'（设计内：未信任=工具禁用） |
| E | PASS | `mcp_admin trust(server_key=tcp_127.0.0.1_55055)` → ok=True；invoke mock_echo → ok=True，result='echo: ping'；invoke mock_add(a=2,b=3) → ok=True，result='sum: 5' |
| F | PASS | （独立子进程）另一无服务空闲端口（实测 54473）重新实例化 → discover() ok=True 无崩溃，该端口无记录（connect 拒绝安静跳过，no_record=True） |
| G | PASS | 含 mock 实例 rescan() → alive=1；`mcp_admin untrust` → ok=True，收回后 invoke → ok=False；终止 mock 子进程后 rescan() → dead=1，工具已解绑：invoke 返回 ok=False，error='工具未注册（白名单外）: mock_echo' |
| H | PASS | `get_activation_report()["discovered_servers"]` 段存在且含 mock 服务；`mcp_admin list_discovered` → ok=True |
| I | PASS | 防外网写死双验：静态读码确认 `_is_rfc1918` 只放行 127/8、10/8、172.16/12、192.168/16；Python 直调 8 用例全符：8.8.8.8 / 114.114.114.114 / 100.64.0.1(CGNAT) / 203.0.113.5(TEST-NET) 全 False；192.168.1.10 / 10.0.0.1 / 172.20.3.4 / 127.0.0.1 全 True |
| J | PASS | py_compile 三文件全过：mcp_hub.py / mcp_hub_admin_mixin.py / mcp_hub_discovery_mixin.py |
| K | PASS | 审计日志还原：测试前 logs/mcp_tools.jsonl 不存在（快照 absent/0 字节）；测试期产生的文件已删除，测试后确认不存在，恢复懒创建原态 |

**收尾状态**：mock 子进程全部终止（无 mcp_mock_server 残留进程）；未修改 src/、configs/ 下任何文件，仅 tmp/ 新增验证脚本与报告。

### 4.2 架构审查对照（scripts/architecture_audit.py，工作目录=项目根）

| 指标 | 基线（P838 前，tmp/arch_baseline_before_p838.txt） | 实测（本线后） | 判定 |
|------|------|------|------|
| CRITICAL | 0 | 0 | 一致 ✓ |
| ERROR | 2 | 2 | 一致 ✓ |
| WARNING | 8 | 8 | 一致 ✓ |
| INFO | 2100 | 2103 | +3（新文件进入代码长度扫描，属允许范围，非新增问题） |

- ERROR 两条目逐字一致（无新增）：`[REG-001] adb_sensor_bridge.py` / `[REG-001] xpu_worker_client.py`（均他线预存）。
- WARNING 八条目逐字一致（全部为预存 CODE-LEN-001：generic.py / training_engine.py / whole_brain_component_mixin.py / consciousness_space.py / training_step_mixin.py / dashboard.py / system_orchestrator.py / serve_train_coordinator.py）。
- 新文件 `mcp_hub_discovery_mixin.py` 未出现在任何 ERROR/WARNING 条目 ✓。

### 4.3 gateway 模块 stdio spawn 候选路径实测（第二波补测，tmp/mcp_gateway_verify.py / 报告 tmp/mcp_gateway_verify_report.txt）

取消 P297 隔离补丁，真实 `discover()` 拉起 `src/systems/**/mcp_gateway.py` 两个候选：

| 项 | 结果 | 实测 |
|----|------|------|
| `stdio_systems.perception_gateway.mcp_gateway` | PASS | ok=True，6 工具全注册（initialize 宽容跳过→tools/list 握手），trust 闸门 PASS |
| `stdio_systems.tianwang.mcp_gateway` | FAIL（他线缺陷现场复现） | ok=False，`OSError: [Errno 22] Invalid argument` |
| invoke 调用 | 未实测（风险边界） | 6 工具全触发真实外网动作（搜索/采集/健康探测/Cookie），_rpc 无超时，按规则不 invoke |

**tianwang Errno 22 根因（P835 悬案闭环）**：他线薄壳 `src/systems/tianwang/mcp_gateway.py` 全文仅 re-export import，**缺 `if __name__ == "__main__": main()` 守卫**——`python -m systems.tianwang.mcp_gateway` 导入命名后即退出 rc=0，不进 serve 循环；客户端 readline 拿 EOF、二次 `stdin.flush()` 破 pipe 抛 Errno 22。生产 yaml 接入路径同错复现，确认非本线引入。本线不动他线网关文件；修复建议（一行 main 守卫）留给网关线。收尾：网关子进程显式 kill 零残留，审计日志还原。

---

## 五、已知限制与待办（如实记录，均为设计内/验证隔离边界）

| # | 限制 | 说明 |
|---|------|------|
| 1 | ~~rescan/discover 不复活失联服务~~ **已解决（第二波）** | discover() 改为：活记录（ok=True）跳过，死记录（ok=False）重探复活——重探成功保留原 discovered_at/trusted、先关旧 conn/回收旧 proc、重注册工具；重探失败更新 error 不崩。实测 E 步：杀 mock→判死解绑→同端口重启 mock→周期线程 1.2s 内复活，trusted 保持 True、discovered_at 保留、invoke 'echo: revive' 成功 |
| 2 | ~~周期自动 rescan 未实现~~ **已实现（第二波）** | MCPHubRescanMixin daemon 线程（惯例对齐 master_server.py）：rescan_interval_seconds>0 且 discovery enabled 时启动，循环 = rescan()→discover()（先解绑失联、再复活/发现新服务），间隔 max(1.0,cfg) 钳制，0=关闭。实测 B 步：mock 起后 1.0s 内自动发现（无需手动 discover）；F 步子进程 interval=0 → 无线程 |
| 3 | ~~gateway 模块 stdio spawn 候选路径本次验证未实测~~ **已实测（第二波补测，tmp/mcp_gateway_verify_report.txt）** | 取消 P297 隔离补丁真实 discover()：两候选均被发现；perception_gateway spawn→握手→注册 6 工具全通（trust 闸门 PASS）；tianwang 复现已知 Errno 22——根因定位为他线薄壳 `src/systems/tianwang/mcp_gateway.py` 无 `if __name__ == "__main__": main()` 入口，`python -m` 导入即退出 rc=0，客户端 readline EOF、二次 flush 破 pipe 抛 Errno 22（生产 yaml 接入同错复现）。本线不动他线网关文件；修复建议（一行：薄壳尾部加 main 守卫）留给网关线。invoke 未实测（风险边界）：6 工具均触发真实外网动作且 _rpc 无超时，逐条风险已记录 |
| 4 | max_candidates=50 会截断局域网全量候选 | 如本机网卡推导的 /24 × 6 端口组合超 50，靠后候选被截断（防爆优先） |
| 5 | untrusted 消息语义 | "工具已禁用"（mcp_admin 启用闸门）为第一道拒绝；"未信任的发现服务"（handler 内）为第二道——两道消息文本不同，调用方需区分 |
| 6 | mcp_admin 节流对管理动作同样生效 | 同工具节流 0.01s（rate_limit_min），脚本内连发管理动作需 >0.01s 间隔（invoke 设计行为，非缺陷；验证脚本已加 50ms 节奏间隔） |
| 7 | 验证配置内存补登 mcp_admin internal 注册项 | 任务草图 tools=[] 与 E 步"经 mcp_admin 通道 trust"矛盾（不注册则 invoke 无管理通道入口），按生产 yaml 的 mcp_admin 注册项补登，取可用形态，如实记录 |

---

## 六、编号冲突记录（规则M 留痕）

| 节点 | 事实 |
|------|------|
| 初次实查 | docs/validation 最大文档为 P837；`scripts/allocate_p_number.py --next` 当时返回 **838** |
| 本线初拟 | 编号 P838——mixin 文件头注释、mcp_hub.py/admin mixin/yaml 中的 `[P838]` 语义标签已按此写入 |
| 执行中途 | 他线创建 `P838_重启验证三线实证.md`（索引 line 282 已登记：重启生产 pid=29708→新 pid=2700 + P831/P833/P836 三线实证），P838 被抢注 |
| 处置 | 按**规则M（P 编号分配闸门，P431 事故）**：编号被占用 → 用下一可用编号；本线文档改用 **P839**。本线从未创建过 P838 文件名文档，无存量撞号需改名 |
| 语义标签 | 代码注释 `[P838]` 是语义标签不受编号冲突影响，不回改生产文件（避免触碰他线工作树） |

---

## 七、变更清单（本线新增/修改文件一览）

| 文件 | 变动类型 |
|------|----------|
| `src/common/L4_0_engines/cognitive/mcp_hub_discovery_mixin.py` | 新增（499 行，P168 ≤500 达标）；第二波改：死 key 复活重探 + `_register_discovered_tools` 认记录级 trust 标志 + `_discovery_report` note 更新 |
| `src/common/L4_0_engines/cognitive/mcp_hub_rescan_mixin.py` | **第二波新增**（69 行，MCPHubRescanMixin 周期 rescan daemon 线程） |
| `src/common/L4_0_engines/cognitive/mcp_hub.py` | 修改（import/基类链/_discovery_post_init + _rescan_post_init 挂接/discovered_servers 报告段） |
| `src/common/L4_0_engines/cognitive/mcp_hub_admin_mixin.py` | 修改（_ADMIN_ACTIONS +5 动作/分发 +5 分支/_split_handler 增识） |
| `configs/model/cognitive/mcp_tools.yaml` | 修改（mcp.discovery 段 11 键 + rescan_interval_seconds 注释改已生效 + mcp_admin description 增 5 动作） |
| `configs/model/module_registry/quick_reference.yaml` | 修改（已登记 mcp_hub:discovery_mixin/rescan_mixin；因混入他线在途 hunk，本线提交未含，待他线收口后补登） |
| `tmp/mcp_mock_server.py` / `tmp/mcp_mock_smoke.py` / `tmp/mcp_discovery_verify.py` / `tmp/mcp_rescan_verify.py` / `tmp/mcp_gateway_verify.py` | 新增（P297 隔离验证工具，tmp/ 不提交） |
| `tmp/mcp_discovery_verify_report.txt` / `tmp/mcp_rescan_verify_report.txt` / `tmp/mcp_gateway_verify_report.txt` / `tmp/arch_baseline_before_p838.txt` | 新增（验证记录与基线快照） |
| `docs/validation/P839_MCPHub自动发现层（活的触手）设计与验证专项.md` | 新增（本文档） |
| `docs/validation/_P系列专项文档统一索引.md` | 修改（P839 行 +1；第五章编号冲突登记表追加 1 条） |

**合规自检**：P145 无独立模块（纯 Mixin 挂接 MCPHub）；P168 Mixin 范式（两 mixin 499/69 行均 ≤500 达标，见 §三.1）；P326 已登记 quick_reference（本线 mcp: 区域增改，未碰他线 hunk）；P363 discovery 段全配置化；P382 路径经 `_disco_root()` 5×dirname 推导；规则T 验证工具全部 tmp/ 隔离；规则S 本线未 git commit，显式 add 纪律交收口线。
