# P898 ONVIF 云台误判与执行器孤岛事故记录与接线修复专项

> **核查/实施日期**：2026-10-27
> **性质**：工程事故记录（误判定案 → 实测推翻 → 执行器接线修复全链闭环）
> **前置**：P888（硬盘打爆事故与 checkpoint 保留专项，本线续）/ R8（视觉链路闭环：camera/rgb 消费链与视觉训练链路）
> **锁纪律**：训练保持停止；全程未杀任何进程；只显式 add 本线文件，他线在途改动零接触
> **编号冲突记录**：`allocate_p_number.py --next` 返回 898（执行前实查，P897 已占用，grep 磁盘/索引零命中无撞号）
> **生成模型**：豆包（模型版本不可见——诚实标注，不编造）
> **AI 代理标识**：本文件由 AI 助手代笔，基于源码实查 + 局域网协议实测 + 画面帧像素差实证生成

---

## 一、事故事实（两日对账）

| 日期 | 事件 | 结论 | 证据强度 |
|---|---|---|---|
| 2026-10-26 | 首次实测 TP-LINK TL-IPC48AW 云台 ONVIF PTZ | 定案 **"ONVIF 只应答不执行、固件仅认 App 私有协议"** → 代码走数字云台（camera_dptz 协议模拟）路线 | HTTP 应答状态（弱） |
| 2026-10-27 | 重测（正确端点 + 画面帧像素差） | **推翻**：物理云台真实转动（像素差 mean=58.73，阈值 0.5 的 117 倍） | 协议 SOAP + RTSP 画面帧（强） |

**被带偏的直接后果**：device_manager.yaml 注释写死错误定案，数字云台（camera_dptz）成为主推路线，物理直控被搁置——整整一天时间与"模型控制真实云台"目标背道而驰。

## 二、根因链（三因叠加）

### 根因 1：端点错误（probe 恒败的物理原因）

- 配置 url = `http://192.168.8.110:80/onvif/device_service`
- **实测事实**：80 端口只有 Web 管理界面（无 ONVIF 端点）；ONVIF 服务实际在 **2020 端口**（GetCapabilities 的 XAddr 返回），统一服务端点 `http://192.168.8.110:2020/onvif/service`
- 旧端点 probe（GetSystemDateAndTime）指向 80 端口 → 恒失败/恒不可用 → 直接得出"ONVIF 不可用/不执行"表象

### 根因 2：验证方法缺陷（"应答 ≠ 执行"）

- 昨天验证只看 HTTP 应答状态码（200 = "执行成功"），**未抓画面帧做执行前后对比**
- 活性链第七层判据（活着≠有效）的典型反例：**"有应答 ≠ 有执行"**——即使设备真的只应答不执行，也须用画面/传感器变化实证，不能以应答冒充执行
- 教训镜像：今天正确做法 = ContinuousMove → Stop → RTSP 抓帧 → 像素差 mean=58.73 → 判定电机真实转动

### 根因 3：执行器孤岛（写了没人接）

- **CameraPtzExecutor（270 行全实现）2026-10-26 已写好**：probe（匿名 GetSystemDateAndTime）/ WS-UsernameToken 认证 / GetProfiles（含 TP-LINK 属性式 token 兼容）/ execute（left/right/up/down→ContinuousMove+Stop、stop、home）
- **但全库零调用方**：gateway 无注册步骤、`_ALLOWED_CONTROL` 白名单无 camera_ptz、`_dispatch_control` 无 actuator 分叉、action_bridge.map 为空
- 孤岛 = 从未接线 = 即使判定正确也无法执行——装配缺失（与 P339/P561 装配闸门教训同源）

## 三、纠正与接线修复（提交 4a5495d，3 文件 +85/-2）

| 文件 | 改动 | 说明 |
|---|---|---|
| `configs/common/hardware/device_manager.yaml` | camera_ptz.url **80 → 2020** + 修订错误定案注释 | 实测端点；注释改为带证据链的定案（防再次误判） |
| `src/common/L0_0_adapters/hardware/gateway/hardware_gateway.py` | `_ALLOWED_CONTROL["camera_ptz"]` 白名单 + `_register_ptz_device`（配置驱动 P363，**probe 未过不注册禁假**）+ `_dispatch_control` 分发 | 接线：模型动作 → 门控链 → ONVIF 电机 |
| `configs/common/hardware/hardware_gateway.yaml` | action_bridge.map 模型 trigger `camera_look_*` → camera_ptz（enabled 默认 false 零回归；step 由命令 confidence×0.6 驱动） | 模型侧触发映射就绪 |

## 四、验证（禁假，全实证）

1. **gateway 机制实测**（经项目 HardwareGateway 门控链，非手写脚本）：
   - `HardwareGateway().scan_devices()` → camera_ptz 已注册（actuator, vision+motion, ONVIF PTZ 执行器）
   - `gw.control("camera_ptz","ptz_move",{direction:left, step:0.4})` → **ok:True，云台左移 0.4s（ContinuousMove, profile_1）**
   - `gw.control("camera_ptz","ptz_home",{})` → **ok:True，云台回中（绝对定位 pan=0/tilt=0）**
2. **action_bridge.resolve 六 trigger 全对**：camera_look_left/right/up/down → (camera_ptz, ptz_move, {direction, step=confidence×0.6})；camera_look_stop → ptz_stop；camera_look_home → ptz_home；enabled 默认 false 零回归 ✓
3. **py_compile**：hardware_gateway.py PASS
4. **架构审查**：ERROR 4（REG-001 他线存量）+ WARNING 13（CODE-LEN 存量）**全存量零新增**
5. **pre-commit 8 闸门全 Passed**（含 Tiandao P-Number Gate 规则 M 确认无撞号）

## 五、教训（防复发条款）

1. **硬件实测必须效果级验证**：协议应答（HTTP 200/SOAP 成功）≠ 执行成功。凡"设备动作类"定案，必须抓执行前后可观测变化（画面像素差/传感器读数/状态字段）作为证据链，呼应规则"活着≠有效"。
2. **端点以 GetCapabilities XAddr 为准**：不凭记忆/端口猜测；服务端点变更（80→2020）须实测确认后固化进配置注释（含证据）。
3. **新执行器写完必须接线**：全库 grep 调用方为零 = 孤岛 = 未交付。装配闸门（注册表/白名单/分发/消费链四查）是硬流程，不是可选。
4. **错误定案可推翻、且要留推翻路径**：定案注释须带可复核证据（时间/命令/输出），今日实测即按此推翻；配置注释已改为证据链式。

## 六、遗留与后续（诚实挂账）

- **action_bridge.enabled 仍 false**（生产零回归设计）：模型侧 MotorCortex 产生 `camera_look_*` trigger 后翻 true 即全自动——触发链路（MotorCortex 命令 → bridge → gateway）模型侧产出未实证，待用户拍板开启时机
- **camera_dptz（数字云台）保留**：作为物理直控的回退路径（P750 组件下线闸门：未被更优算法替代前不下线），二选一/并存语义未定
- **云台动作频控/安全边界**：门控链参数校验已有（direction 枚举 + step 0.1-3.0），高频转动/连续转动的限流未加——写操作安全策略待评估
- 训练仍保持停止（P895 判据修正前不启动，P890 准入复核范围）
