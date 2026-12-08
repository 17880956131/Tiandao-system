# PowerShell 7 终端损坏诊断与修复记录

> 文档层级：环境维护·事件记录（非项目功能机制）
> 日期：2026-08-14
> 触发：终端 PowerShell 7 内置模块全部无法加载（NetTCPIP/CimCmdlets/Utility/Management 均报错），用户要求修复
> 关联：无（环境问题，不涉核心意识/训练/感知主线）

---

## 一、问题现象

终端每次执行命令后报错：

```
The 'Get-Location' command was found in the module 'Microsoft.PowerShell.Management',
but the module could not be loaded due to the following error:
[Cannot find the built-in module 'c:\program files\powershell\7\Modules\
Microsoft.PowerShell.Management' that is compatible with the 'Core' edition.]
```

- `Get-Location` / `Select-String` / `Get-NetTCPConnection` / `Get-CimInstance` 全部失败
- 连 `Get-Location`（Microsoft.PowerShell.Management 核心模块）都不可用 → 终端基本瘫痪
- **Python 命令不受影响**（.venv 解释器独立于 pwsh），项目服务可正常启动

## 二、诊断过程与根因

### 2.1 排除项（正常）

| 检查项 | 结果 |
|---|---|
| PSModulePath（当前进程） | 含 `C:\Program Files\PowerShell\7\Modules`，正常 |
| PSModulePath（注册表 HKCU/HKLM） | 未污染，标准默认值 |
| `C:\Program Files\PowerShell\7` | 存在，引擎文件（pwsh.exe/System.Management.Automation.dll 等）完好 |
| `C:\Program Files\PowerShell\7\Modules` | 存在 |

### 2.2 根因实锤

**PowerShell 7 核心模块目录全部为空壳**（文件被清空，安装被破坏）：

| 模块 | 状态 |
|---|---|
| Microsoft.PowerShell.Management | 目录存在但 **0 项**（无 psd1/dll） |
| Microsoft.PowerShell.Utility / Security / Diagnostics / Host | 同，0 项 |
| Microsoft.PowerShell.Core | 目录缺失（注：此模块本由引擎内嵌，zip 不提供，缺失属正常） |
| CimCmdlets / PSDiagnostics / Microsoft.WSMan.Management | 0 项 |
| PSReadLine | 有 dll 无 psd1（不完整） |
| PackageManagement / PowerShellGet | 残留 2-3 项（不完整） |

**结论**：pwsh 引擎能启动，但内置核心模块文件被清空 → 所有核心 cmdlet 不可用。无第二份 pwsh 副本可复制（scoop/choco/VS Code 均无），卸载注册表无 MSI 记录。

## 三、修复方案（用户级，无需管理员）

**选型**：官方 zip 便携版 PowerShell 7.5.2 → 用户目录 + 用户 PATH 前置。无需管理员/UAC，可逆（移除 PATH 即回退），不触碰损坏的 Program Files 安装。

### 3.1 下载（网络约束记录）

- 直连 GitHub：~80KB/s（太慢，110MB 需 20+ 分钟）
- ghproxy.net 镜像：30KB/s；ghfast.top：不稳定 60-290KB/s
- **GitHub 直连多段并发**（Range 请求）有效：4 连接 = 800KB/s，16 连接可到 MB/s 级
- 采用 **12-16 段并发 + 每段 Range + 段级重试（10 次）+ zip testzip 校验 + sha256 比对** 完成 109.8MB 下载
- 排障：首版 16 段有段失败导致 zip CRC 损坏（System.DirectoryServices.dll）→ 重跑 12 段 + 末段补测；单段卡死（seg7）→ 独立补段脚本 + `urllib` headers 传参位置修正（`Request(url, headers=...)` 非位置第二参）

### 3.2 解压与校验

- 解压到 `C:\Users\17880\pwsh7`（zipfile，含 Defender 扫描锁定的 PermissionError 重试 10×）
- 核心模块校验：Management/Utility/Security/Diagnostics/CimCmdlets/PSReadLine/Host 全部 psd1 存在

### 3.3 PATH 前置

- `HKCU\Environment\Path` 前置 `C:\Users\17880\pwsh7`（去重，REG_EXPAND_SZ 保留）
- 新进程 `shutil.which('pwsh')` → 便携版

## 四、验证结果

便携 pwsh 7.5.2 全模块正常（`scripts/_tmp_check_pwsh.ps1`）：

```
PSVersion = 7.5.2        PSHOME = C:\Users\17880\pwsh7
Mgmt/Utility/Security/Diagnostic/CIM = 7.0.0.0
PSReadLine = 2.3.6
Get-Location / Get-Process / Get-ChildItem 全部可用
```

## 五、生效条件与遗留

### 5.1 生效条件

**重启 TraeCode（或新开独立系统终端）**。环境变量在进程启动时快照，已运行的 IDE 终端持有旧 PATH → 仍解析损坏的 `C:\Program Files\PowerShell\7\pwsh.exe`；新终端按新 PATH 解析便携版。

### 5.2 遗留项

- `C:\Program Files\PowerShell\7` 损坏安装仍在（PATH 后段，不参与解析）。如需彻底清除，后续可管理员权限重装官方 MSI 覆盖（写入 Program Files）
- **可逆性**：从用户 PATH 移除 `C:\Users\17880\pwsh7` 即回退
- 临时脚本：`scripts/_tmp_fix_pwsh.py` 保留可复用（pwsh 再损坏可重跑）；`_tmp_diag_pwsh.py`/`_tmp_multi_dl.py`/`_tmp_fix_seg.py`/`_tmp_check_pwsh.ps1` 为一次性工具
- 下载包保留：`~/Downloads/PowerShell-7.5.2-win-x64.zip`（110MB，可作离线备份）

## 六、复现入口（如实记录）

| 环节 | 入口 |
|---|---|
| 模块完整性诊断 | [scripts/_tmp_diag_pwsh.py](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/_tmp_diag_pwsh.py) |
| 多段并发下载 | [scripts/_tmp_multi_dl.py](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/_tmp_multi_dl.py) + [scripts/_tmp_fix_seg.py](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/_tmp_fix_seg.py) |
| 解压+验证+PATH 修复 | [scripts/_tmp_fix_pwsh.py](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/_tmp_fix_pwsh.py)（可复用） |
| 便携 pwsh 完整性自检 | [scripts/_tmp_check_pwsh.ps1](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/_tmp_check_pwsh.ps1) |

**状态**：🟢 修复完成（2026-08-14：用户级便携 pwsh 7.5.2 就绪，PATH 已前置；当前 IDE 会话待重启生效）

---

## 七、复诊记录（2026-08-21）

> 触发：用户"PowerShell 7 模块损坏（历史已知）检查修复情况"——对 8-14 修复后持续出现的命令末尾报错（`Get-Location ... could not be loaded`）做复查并修复。

### 7.1 复诊结论（与 8-14 状态不同）

**PowerShell 7 安装现已完好，8-14 的空壳损坏已不复存在**；剩余报错实为 TRAE 常驻终端会话状态问题，新开终端实例后已消除。

| 检查项 | 结果 |
|---|---|
| 生效 pwsh | `C:\Program Files\PowerShell\7\pwsh.exe`（标准安装） |
| 版本 / PSHOME | 7.6.0 / `C:\Program Files\PowerShell\7` |
| `Import-Module Microsoft.PowerShell.Management`（独立进程 -NoProfile） | ✅ IMPORT_OK |
| `$PSHOME\Modules\Microsoft.PowerShell.Management\*.psd1` | ✅ 存在（CompatiblePSEditions="Core"，NestedModules→dll） |
| `$PSHOME\Microsoft.PowerShell.Commands.Management.dll` | ✅ 存在 |
| 宿主环境变量（PSModulePath / PSHOME / profile / 模块缓存） | ✅ 均无污染 |
| 用户 PATH 解析 pwsh | → `C:\Program Files\PowerShell\7\pwsh.EXE`（便携版未参与解析） |
| 便携版 `C:\Users\17880\pwsh7`（7.5.2） | ✅ 仍完整（含 Management psd1），作离线备份保留 |

**根因**：8-14 损坏安装（Program Files）后被恢复/升级至 7.6.0，模块文件完整 → 独立进程全功能正常。报错仅出现在 TRAE 常驻终端实例（会话内模块加载状态损坏，命令本身 exit 0 不受影响）。

### 7.2 修复动作

- **新开终端实例**（`target_terminal=new`）→ 此后 `Get-Location`、python 命令均不再伴随报错，当前会话已恢复干净。
- 临时诊断脚本（`scripts/verified/_diag_pwsh.py`）已删除；处置方法已登记项目记忆。

### 7.3 后续应对（如再遇同类报错）

1. 先验 `C:\Program Files\PowerShell\7\pwsh.exe -NoProfile -Command "Import-Module Microsoft.PowerShell.Management"`——独立进程正常即安装无碍；
2. 报错仅为命令末尾噪音且 exit 0 → 重开终端（TRAE 内新建终端实例）即可，无需动 PS7 安装；
3. 若独立进程也失败 → 走 8-14 便携版方案（`C:\Users\17880\pwsh7` 仍在，PATH 前置即恢复）。

**状态**：🟢 复诊完成（2026-08-21：安装完好确认，常驻终端会话报错经新开终端消除；便携版保留作备份）

### 7.4 二次复诊（2026-08-21 同日晚，用户再触发"PowerShell 7 模块损坏（历史已知）检查修复情况"）

| 检查项 | 结果 |
|---|---|
| 便携版 `C:\Users\17880\pwsh7`（7.5.2）独立进程 | ✅ 7.5.2 / PSHOME=pwsh7 / Management=Get-Item / Utility=Write-Output / NetTCPIP 全可用 |
| 系统版 `C:\Program Files\PowerShell\7`（7.6.0）独立进程 | ✅ 7.6.0 / PSHOME=Program Files / Management/Utility/NetTCPIP 全可用 |
| 用户 PATH 前置便携版 | ✅ `C:\Users\17880\pwsh7` 为 HKCU Path 第一项 |
| 两版本 psd1/dll 文件 | ✅ Management psd1（16476B）+ 核心 dll 均存在 |

**结论**：安装层完好无复损（8-14 空壳早已不在），报错仅在 TRAE 常驻终端会话（模块加载状态损坏、exit 0 不受影响）；**新开终端实例后 `Get-Location`/`Get-Item` 干净无噪音**——处置与 §7.2 一致。

**状态**：🟢 二次复诊完成（2026-08-21：双版本独立进程全功能正常 + 用户 PATH 已前置便携版 + 新终端干净）。
