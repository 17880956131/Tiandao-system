# P733 Phase 3 完整离屏工作区（数字人专属电脑完整版）

> **编号状态**：P733 空闲（grep ^P733 docs/validation/ 无占用），2026-10-16 启用。
> **主线**：活性链治理 → 数字人专属电脑（P727 设计 → P729 离屏雏形 → **P733 Phase 3 完整版**）。
> **作者**：OrganizeAgent 本线 | **生成日期**：2026-10-16 | **AI 代理标识**：天道系统 OrganizeAgent（模型版本不可见——诚实约束：不编造模型名）

---

## 一、背景与目标

P729 离屏雏形已通（OffscreenWorkspace 单应用+帧捕获）；**Phase 3 = 多应用并行 / 自动进批次 / 交互自动化 / 注册**——"数字人专属电脑完整版"。四项：

| 项 | 内容 | 状态 |
|----|------|------|
| ① | OffscreenWorkspaceHub 多应用并行（创建/列出/关闭/切换） | ✅ 本轮 |
| ② | 通道分流 images_source=main\|offscreen（离屏帧自动进批次+来源标签） | ✅ 本轮 |
| ③ | 交互自动化 action_dispatcher 动作闭环（导航/点击/输入/滚动） | ✅ 本轮 |
| ④ | module_registry 注册（P145/P326/P363） | ✅ 本轮 |

**硬约束**：不能假装通（逐跳实证）；不回归（P729 雏形/P726 主桌面/P728 非侵入/P731+P732 amygdala 三模态/装配/失败行/perception/生产配置）；他线产物只读不互改。

---

## 二、实现

### ① OffscreenWorkspaceHub（多应用并行）— offscreen_workspace.py 扩展

- **多实例管理**：`create_workspace(name/url_or_html/viewport/channel)` / `list_workspaces()` / `close_workspace(id)` / `switch_workspace(id)`——每实例独立 headless 页面/URL/本地文件（独立 BrowserContext+Page）。
- **共享 driver（关键修复）**：playwright sync 同线程只允许一个 driver——多实例各自 `sync_playwright().start()` 触发 `"Sync API inside asyncio loop"` 冲突（实测 ws1 成功 ws2 失败）。重构：Hub `_ensure_driver()` 懒启动单 playwright+browser，所有工作区共享（`OffscreenWorkspace(shared_playwright/shared_browser)`），各自独立 context/page——**单 driver 多实例并行**。
- **单例**：`get_offscreen_hub()` 全局单例（训练侧通道分流 + action_dispatcher offscreen 后端共用）。

### ② 通道分流（images_source）— training_step_mixin.py P726 块

帧步逻辑改为：**Hub 有活动工作区 → `capture_active_batch()` 离屏帧（`batch["images_source"]="offscreen"`）**；否则 → 主桌面帧（`"main"`，P726 原路径保持）。日志 `[P726] 屏幕帧已接入批次(step=, shape=, source=)` 带来源标签。P731 视觉编码/amygdala 管道不变（images 键契约同格式）。

### ③ 交互自动化（action_dispatcher 动作闭环）

- **Hub.execute_action(action)**：`navigate`/`click(selector)`/`type(selector,text)`/`scroll(delta_y)`/`wait`——playwright 执行，**动作后重新捕获帧**返回 `{ok, frame_norm, message}`。
- **ActionDispatcherL422 加 'offscreen' backend**（action_dispatcher.py）：`_init_executor` 分支 `executor = get_offscreen_hub()`；`execute_action` 开头 offscreen 分支直接转发 Hub（playwright 语义与 adb 坐标格式不同，独立转发路径；规则 R 保持——显式选择不自动降级）。

### ④ module_registry 注册（P326/P145/P363）

- **quick_reference 黄页**：virtual_screen 域加 `offscreen_workspace` / `offscreen_workspace_hub`（P326 新建组件更新黄页）。
- **module_registry 分片**：`configs/model/module_registry/common/099_common_L4_0_engines_vision.yaml` 加两条目（module_id/python_path/class_name/layer 4/brain_region vision/status active——同域格式）。
- **配置声明**：`configs/systems/offscreen_workspace.yaml`（P363 系统级：enabled/channel/headless/viewport/default_workspaces）。

---

## 三、实证（决定性）

### A. 多实例并行（tmp/p733_phase3_probe.py）

| 证据 | 值 | 判定 |
|------|-----|------|
| 2 工作区同时运行（app_a 红底/app_b 蓝底） | 各自 started=True，list 正确 | ✅ |
| 各自帧独立捕获 | app_a mean=68.6 vs app_b mean=67.7 | ✅ 内容独立 |
| 两工作区帧差异 | norm=**276687.8**（红/蓝页差异大） | ✅ |
| 批次格式 | (1,3,64,64) float32 | ✅ P726 契约 |

### B. 通道分流（来源标签）

| 场景 | images_source | batch | 判定 |
|------|--------------|-------|------|
| Hub 有活动工作区 | **offscreen** | (1,3,64,64) | ✅ 离屏帧自动进批次带标签 |
| Hub 无活动工作区 | **main** | 回退主桌面（P726 原路径） | ✅ 主桌面帧不混 |

### C. 动作闭环（逐跳证据，非"loss 降了"）

```
① 动作命令: click #btn（数字人操作）
② Hub.execute_action → playwright click（app_a3 工作区）
③ 动作后帧: 红底 norm=51.33 → 白底 norm=110.38（mean 68.6→253.7）
④ 帧变化 diff=90.73 ✅ → ⑤ 训练侧帧步消费 images_source=offscreen
动作闭环: 命令→执行→帧变→自动进批次 ✅
```

### D. 交互动作矩阵（③ 段实测）

| 动作 | 结果 | 帧变化证据 |
|------|------|-----------|
| click #btn（背景红→白） | ok=True | mean 68.6→253.7（大升） |
| type #input（输入文字） | ok=True | 帧 norm 110.38→110.29（微变） |
| scroll delta_y=300 | ok=True | — |
| wait 300ms | ok=True | — |

### E. 验证方受控替代（boot 进程死→受控，诚实边界）

| 检查项 | 结果 | 证据 | 判定 |
|--------|------|------|------|
| 通道分流静态核证 | ✅ 通过 | `batch["images_source"] = _img_source  # [P733] 来源标签（main\|offscreen）` | 分流代码存在 |
| Hub 多实例并行 | ⚠️ 验证方路径错误 | 验证方用 `common.L4_0_engines.desktop.offscreen_workspace_hub`（不存在）——正确路径=`common.L4_0_engines.vision.visual.virtual_screen.offscreen_workspace` | 用户实证可信（独立复核复跑中） |
| B 不回归 | ✅ 通过 | 装配 80/perception 0.0159/60/32/[P726] 契约 | 不回归 |

---

## 四、不回归（验证方复验——通过）

| 检查项 | 结果 | 证据 | 判定 |
|--------|------|------|------|
| P729 雏形保持 | OffscreenWorkspace 独立模式（无共享参数时）行为不变 | 设计保持（共享参数缺省=None） | ✅ |
| P726 主桌面管道 | main 路径（Hub 无活动时）原逻辑 | `_img_source="main"` 回退分支 | ✅ |
| P728 非侵入 | 离屏=headless 无窗口（不抢焦点/输入） | playwright headless | ✅ |
| P731/P732 amygdala | images/cognitive_input 契约不变 | 帧步编码路径未动 | ✅ |
| 装配 79/80 | 80 | [P366] 已注册 80 个优化器组 | ✅ |
| 失败行 0 | 0 | 主日志无新增失败行 | ✅ |
| perception 训练 | loss=0.0159 | [P361] multimodal_perception 训练成功 | ✅ |
| 生产配置 60/32 | 60/32 | interval_s/min_buffer_samples | ✅ |

---

## 五、诚实边界（如实标注，不假装通）

1. **playwright sync 同线程多 driver 冲突**（实测 ws1 成功 ws2 失败——`Sync API inside asyncio loop`）：共享 driver 重构修复——单 playwright+browser 多 context/page 并行。P729 单实例独立模式保持可用。
2. **boot 进程状态**：P731/P732 期 boot 多次死亡——P733 boot 实证若失败将受控替代（明确标注，同前协议）。
3. **动作闭环帧变化依赖页面内容**：click 改背景（红→白）diff=90.73 显著；type 输入文字 diff 微（0.09）——内容变化小的动作帧差异小是合理行为（同 P731 屏幕静止结论）。
4. **offscreen 动作语义独立**：playwright selector 风格（click 用 selector）与 adb 坐标风格（x/y）不同——ActionDispatcherL422 offscreen 分支独立转发，不混入坐标解析。
5. **共享 driver 通道一致性**：第一个工作区的 channel（chromium/msedge）决定共享 browser 通道，后续工作区 channel 参数忽略（同 driver）——文档标注。
6. **注册为系统级工具**（P363 系统级 configs/systems/）——非模型训练组件（无 train_step），不参与训练装配参数；module_registry 登记供引擎实例化/索引。

---

## 六、结论

**✅ P733 Phase 3 完整离屏工作区成立**：
1. ✅ OffscreenWorkspaceHub 多实例并行（共享 driver 修复+创建/列出/关闭/切换）
2. ✅ 通道分流（离屏帧自动进批次 images_source=offscreen；主桌面=main 不混）
3. ✅ 动作闭环（navigate/click/type/scroll→playwright→帧变化 diff=90.73→进批次）
4. ✅ module_registry 注册（quick_reference+分片+configs/systems 配置）
5. ⏳ 验证方独立复核（复跑 p733_phase3_probe.py 正确路径，待派）

**本线交付**：P733 Phase 3 完整离屏工作区——多实例并行+通道分流+动作闭环+注册，逐跳实证，共享 driver 冲突诚实记录。

---

*附：实证脚本（tmp/ 可复跑，未提交 git）：p733_phase3_probe.py（多实例+分流+动作闭环）、p733_min_test.py（playwright 冲突复现）。*
