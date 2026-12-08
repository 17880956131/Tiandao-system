# P1034 多摄像头稳定硬件 ID 绑定改造——配置驱动取代 device_index 盲目扫描

> 主题：让每个 USB 摄像头按稳定硬件标识（DirectShow 友好名 / VID&PID / InstanceId 后缀）
> 配对、按配置声明顺序打开，取代脆弱的 `device_index` 与代码盲目扫描抢占。
> 本文只记录身份绑定改造；摄像头零帧/OpenCV 取流失败是独立硬件故障，见第六章，本改造不解决它。

---

## 一、问题起点（取证，非推测）

- `device_manager.yaml` 中 `camera_front/camera_0/camera_2` 全部靠 `device_index`（0/1/2）绑定，无任何稳定硬件 ID。
- 旧 `manager.py` 的 `_probe_camera_cv2` 在配置 index 打不开时，**扫描 0–4，哪个能开就抓哪个并改写 device_index，不校验物理身份**——多 USB 摄像头环境下必然混乱抢占。
- 对照：RTSP 路（`camera_rtsp`）有 url + 动态发现 + IP 漂移治理，是正确范式；本地 USB 路却没有等价机制。

## 二、关键取证（决定方案的两个事实）

1. **两套枚举栈顺序相反**：SetupAPI 顺序为 XiaoMi=0、UGREEN=1；DirectShow 顺序为 UGREEN=0、XiaoMi=1。
   因此 SetupAPI 序号不能当 OpenCV（CAP_DSHOW）index，用枚举序号当身份本就不可靠。
2. **改造前就存在的真实缺陷**：`device_index` 写在 yaml 顶层，而 `ManagedDevice.params = cfg.get("params", {})` 只取 params 子段，
   导致旧代码 `params.get("device_index", 0)` 对所有设备都拿不到配置值、错误走默认 0，只能靠盲目扫描兜底。

### 已放弃的路径（避免重复试）
- 手写 DirectShow COM 枚举（C# ICreateDevEnum/IPropertyBag）：反复 `InvalidOleVariantTypeException`（Specified OLE variant is invalid），放弃。
- 最终采用解析 `ffmpeg -list_devices` 输出：与 OpenCV CAP_DSHOW 同源同顺序，同时拿到友好名与 `@device_pnp` 符号链接。
  注意此 ffmpeg 版本把视频设备标记为 `(none)` 而非 `(video)`，正则需匹配任意引号名、仅排除 `(audio)`。

## 三、方案与函数契约

新增于 `src/common/L0_0_adapters/hardware/camera/config.py`：

- `enumerate_dshow_cameras(force=False)`：返回有序
  `[{"index","name","vid_pid","instance_suffix","path"}]`，带模块级缓存与锁；无 ffmpeg/调用失败返回空列表。
- `resolve_camera_index(match, fallback_index, on_mismatch) -> (index, info)`：
  match 支持 `dshow_name`（精确）、`name_contains`（子串）、`vid_pid`（"VID:PID" 大写）、`instance_suffix`（子串），多条件 AND。
  - `on_mismatch="error"`：不命中抛 `CameraIdentityError`；
  - `on_mismatch="fallback"`：退回 fallback_index 并告警；
  - 无 match：直接返回 fallback_index。
- vid/pid 与 suffix 从 `@device_pnp_...usb#vid_xxxx&pid_yyyy...#suffix#` 提取。

## 四、改动文件清单（原地修改，无新增代码文件）

| 文件 | 改动 |
|------|------|
| `src/common/L0_0_adapters/hardware/camera/config.py` | 新增 `_find_ffmpeg`/`enumerate_dshow_cameras`/`resolve_camera_index`/`CameraIdentityError` 及缓存锁 |
| `src/common/L4_0_engines/hardware/device/manager.py` | `_probe_device` 注入顶层 device_index/match/on_mismatch；`_probe_camera_cv2` 按身份解析、try/finally 释放、删除 0–4 盲目扫描 |
| `src/common/L1_0_definitions/config/camera_config.py` | re-export 补 resolve_camera_index/CameraIdentityError |
| `scripts/xpu_inference_worker.py` | 新增 `_resolve_candidate_indices`；三处写死的 (0,1,2)/(0,1) 遍历替换为配置声明的候选 index |
| `configs/common/hardware/device_manager.yaml` | camera_front 绑 UGREEN(0C45:636B)、camera_0 绑 XiaoMi(2B7E:C817)，均 on_mismatch:error；camera_2 无 match 不抢占 |

设备绑定坐标：
- UGREEN Camera 1080P：VID&PID **0C45:636B**，DirectShow index=0，instance_suffix `8&315a9f63&0&0000`。
- XiaoMi WebCam：VID&PID **2B7E:C817**，DirectShow index=1，instance_suffix `6&1dad042e&1&0000`。

## 五、实测结果（端到端 DeviceManager 初始化）

身份配对正确，且全程无一条"自动扫描抢占"日志：

| 逻辑设备 | 解析 index | 匹配身份 | 行为 |
|----------|-----------|----------|------|
| camera_front | 0 | UGREEN Camera 1080P | 身份正确 |
| camera_0 | 1 | XiaoMi WebCam | 身份正确 |
| camera_2 | 2 | 无（不写 match） | 打不开即 None，不抢占 |
| camera_rtsp | -1 | 无 | 不参与本地枚举 |

- 语法验证：`ast.parse` + 实际导入链通过（py_compile 因沙箱 pyc 缓存目录 Permission denied 无法写文件，属环境权限非语法错误）。
- 架构审查 `scripts/architecture_audit.py`：7 ERROR（全历史 REG-001）+ 19 WARNING（全历史 CODE-LEN-001），**无一条本次新增**；
  本次 4 个改动文件行数 300/25/506/540，均未超 1000。
- 本次临时调试脚本已按规则清理。

## 六、未解决：零帧/黑帧（诚实声明，ID 改造不解决）

端到端中三个本地摄像头仍 `status=error / 驱动返回 None`。这是此前已定性的独立硬件故障：
OpenCV 在当前进程环境无法建立捕获（DSHOW/MSMF/ANY 均 open=False，降级 OpenCV 5.0→4.14 无效）；
ffmpeg 虽能 open 但数据通道返回全 0/近 0 缓冲（真实暗帧必有热噪声 std>0，全像素精确 0 即驱动返回零缓冲）。
控制通道（PnP/SetupAPI/ffmpeg 枚举）正常，数据通道挂死。当前无管理员权限，软件重置设备节点被拒。

恢复需用户侧介入（任选）：物理重新插拔 USB 摄像头 / 管理员权限重置设备节点 / 重启系统。完成后再重测取流验证真实非零帧。

---

## 溯源署名（规则 U）

- 文档类型：P 系列专项（技术改造留痕）
- 创建日期：2026-11-11
- 执行/生成主体：AI 助手（豆包）；具体底层模型版本对助手不可见，无法如实标注，不编造模型名
- 证据来源：本机 DeviceManager 端到端初始化日志、ffmpeg `-list_devices` 实测、`scripts/architecture_audit.py` 输出
- 编号：经 `scripts/allocate_p_number.py --next` 实时分配为 P1034，未复用历史编号
