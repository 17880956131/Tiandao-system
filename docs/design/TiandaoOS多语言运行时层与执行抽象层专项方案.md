# TiandaoOS 多语言运行时层与执行抽象层专项方案

> **定位**：系统侧多语言兼容架构落地（设计 + 实现 + 验证）。
> **结论**：系统侧不锁死单一语言——内核不绑定语言，运行时按需分层，任务按语言分派到已装运行时；缺失优雅降级。
> **登记**：全文档联动索引 §1.2 功能域表。
> **状态**：✅ 已落地（2026-08-12）

---

## 一、背景与目标

用户需求："系统侧的操作系统应该是多语言兼容的，不然到时候怎么办。"

现状：项目为 Python 单一语言体系（认知/训练/服务全 Python）；mkosi 镜像仅含 python3 最小化包。若系统侧锁死单一语言，将来遇到"某任务只有某语言有现成库"的场景即被卡住。

目标：
1. 系统侧具备**多语言承载能力**（能承载 + 按需启用），而非默认预装全部
2. 任务执行**不硬编码单一解释器**——经执行抽象层按语言分派
3. 缺失运行时**优雅降级**（记录原因，不崩溃），符合 L8

## 二、架构（四层）

```
Tiandao OS
├── 内核层          Linux（不绑定任何脚本语言）
├── 运行时层        多语言运行时，mkosi 分层可选：
│                    ├─ base   ：python3 + 系统工具（最小镜像 ~425MB）
│                    ├─ ps7    ：+ PowerShell Core（系统管理 Shell）
│                    └─ node   ：+ Node.js（前端构建/工具链）
├── 执行抽象层       统一任务接口 → 按语言分派（runtime_selector）
└── 应用层          天道源码（Python 为主，可调其它语言）
```

## 三、已落地组件

### 3.1 运行时注册表 — `configs/common/runtime/runtimes.yaml`

配置驱动（禁止硬编码运行时列表）：每个运行时以 `enabled` 开关 + `cmd` + `version_flag` 登记。
已登记：python / pwsh / node；预留 go 条目（新增条目即自动纳入探测）。

### 3.2 执行抽象层 — `src/common/L2_0_tools/runtime/runtime_selector.py`

| 能力 | 说明 |
|---|---|
| `detect()` | 探测启用运行时可用性：cmd 存在 **且** 版本命令执行成功（rc=0）才算可用，杜绝假阳性 |
| `get_capabilities()` | 能力清单（可对外暴露：如 /api/discover 的运行时信息） |
| `select(lang)` | 按语言选择运行时，缺失返回原因（L8 优雅降级） |
| `run(lang, args)` | 分派执行；运行时缺失抛 `RuntimeUnavailableError`，不崩溃 |

### 3.3 mkosi 分层 — `configs/tiandao_os/mkosi.conf.d/`

- `mkosi.conf`：默认 base（python3 最小镜像，含分层说明）
- `mkosi.conf.d/ps7.conf`：`mkosi --profile ps7` 时追加 powershell + dotnet-runtime
- `mkosi.conf.d/node.conf`：`mkosi --profile node` 时追加 nodejs + npm
- 旧版 mkosi 不支持 profile 时，合并 [Content] Packages 到主配置即可

## 四、验证结果（2026-08-12，实测）

| 项 | 结果 |
|---|---|
| python 探测（坏 uv trampoline） | ✅ 正确判为**不可用**（命令存在但执行失败 → 假阳性拦截） |
| pwsh 探测 | ✅ 可用（`C:\Program Files\PowerShell\7\pwsh.EXE`） |
| node 探测 | ✅ 可用（v24.14.0） |
| select 未登记语言（go） | ✅ 降级返回 reason，不崩溃 |
| run 真实分派（node `6*7`） | ✅ 返回 `42`，rc=0 |
| run 缺失运行时（坏 python） | ✅ 抛 `RuntimeUnavailableError`，系统未崩溃 |

## 四·五、终端会话机制对照（2026-08-15 轻量登记 · 远期参考）

> 用户分享知乎科普文《Terminal / TTY / PTY / Shell / SSH 五者关系详解》（zhuanlan.zhihu.com/p/2070979712302819220）。复核结论：**通用操作系统原理科普，与当前执行抽象层无机制借鉴缺口**，登记为远期参考（若未来 TiandaoOS 需要真正的终端会话管理/PTY 分配）。

| 科普概念 | 当前项目状态 | 远期参考价值 |
|---|---|---|
| Terminal 模拟器（输入显示+控制序列解释） | 前端 Web 终端（无独立实现） | 若未来提供 Web 终端/远程 shell 能力时参考 ANSI/VT 解释 |
| TTY/PTY（内核终端接口+行规程+作业控制） | 执行抽象层仅 `run(lang, args)` 非交互式执行（无 PTY 分配） | **关键对照**：当前非交互式执行=无 PTY 语义（无终端模式/作业控制/isatty），符合"机器处理结果"场景；若未来要交互式子进程（远程 vim/全屏工具）才需 PTY 分配 |
| Shell（命令解释+管道+作业控制） | runtime_selector 直接分派运行时，不经 Shell 中间层 | 保持直连（避免 Shell 引入的转义/展开层），符合 L8 与确定性 |
| SSH（认证加密+会话控制+窗口尺寸同步） | 公网隧道仅 TCP 透传（localhost_run），不协商 PTY | 若未来需远程交互式会话，参考 SSH 的 window-change/SIGWINCH 同步机制 |

**结论（诚实）**：该科普不提供新机制，当前执行抽象层的"非交互式直连"设计经对照验证是**正确取舍**（机器处理结果场景不分配 PTY 更优，与科普文 §十九 结论一致）；登记为远期参考（Web 终端/远程交互式会话能力启用时再评估），当前零改动。

---

## 五、边界与后续

- 执行抽象层已可独立使用；接入系统任务管道（TaskEngine）与 /api/discover 能力上报为后续增量（当前不强接，避免过度工程）
- 多语言运行时与[协同计算能力设计预留](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/协同计算能力设计预留.md)关联：协同计算启用后，客户端本地运行时能力由本层探测上报
- mkosi profile 仅配置落地，**未实际构建镜像**（本机无 mkosi/Ubuntu 构建环境），构建验证待有环境时执行

## 六、硬约束遵守

- L8 优雅降级：缺失运行时记录原因，不崩溃 ✓
- L12 本地离线：运行时按需分层安装，不预装全部 ✓
- 禁止硬编码：运行时清单全部配置化（runtimes.yaml）✓
- 动态激活：enabled 开关 + 配置变更 reload() 即时纳入 ✓
- 补丁方法论：新增独立模块 + 配置，不改动既有训练/服务链 ✓
