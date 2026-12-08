# GUI Agent 与光流动态感知对照专项记录

- **记录时间**：2026-08-22
- **状态**：🔵 对照分析已定稿（待评估理解层方案）
- **来源**：用户分享抖音「AI终于能看懂屏幕自己干活了」（2026-05-15，GUI Agent / Computer Use Agent 类）

---

## 一、CUA 类别分析（第三方·间接参考）

- GUI Agent / Computer Use Agent：感知（截图）→ 理解（VLM 认元素）→ 定位（坐标）→ 执行（鼠标键盘）
- 代表：Cua（近 2 万星）、OpenClaw、TuriX、Thio-Universal-Agent、OmniParser（微软）
- 关键特性：纯视觉操作界面，认语义不认像素，界面换皮可用
- 技术路线二选一：结构化感知（DOM/无障碍树）vs 纯视觉感知（截图喂 VLM）

## 二、项目对照（手有、眼睛半、理解缺）

| CUA 环节 | 项目现状 |
|---|---|
| 执行层（手） | ✅ 系统侧双端本地执行器（click/type/key）+ local_voice_agent（30 应用） |
| 感知层（眼睛） | 🟡 摄像头采集 + **光流编码器已有**（UnifiedOpticalFlow，RAFT 多算法 CPU/GPU/NPU）；屏幕截图闭环待确认 |
| 理解层（看懂屏幕） | ❌ 无 GUI 视觉理解（认按钮/坐标）。现有视觉为 yolo 目标检测 + image_decoder，非 GUI 理解 |
| 推理层（大脑） | ✅ 全脑推理（决策层） |

架构同源：CUA 感知→推理→执行 = 项目体感知→魂决策→魄执行（魂魄分工坐标图印证）。

## 三、光流 vs 截屏（用户关键问题，结论定格）

- **光流 = 变化**（帧间运动矢量：哪里动、往哪动、多快）；**截图 = 内容**（按钮文字/布局）
- ❌ 光流**不能替代**截图做 GUI 理解（认按钮/认文字是静态语义，光流看不见"没动的内容"）
- ✅ 光流**能增强**：事件检测（滚动/弹窗/加载完成/光标）、操作验证（点后变化=成功，无变化=失败）、稳定性判定（光流静止=页面就绪）、省资源（变化才取帧）
- 不截屏进模型另一路 = **结构化感知**（DOM/无障碍树），但无结构界面（游戏/Canvas/远控）失效，操作系统级无树

**组合方案**：GUI 感知 = 静态语义（截图 VLM 或结构树）+ 动态变化（光流，项目已有）——光流是增强非替代。

## 四、项目落点与待办

### 截图闭环确认（2026-08-22 执行：✅ 已存在且已实现）

| 环节 | 实现 | 位置 |
|---|---|---|
| 屏幕捕获源 | mss 桌面捕获 `ScreenSourceWrapper.capture()` | `src/common/L4_0_engines/vision/screen/source/wrapper.py` |
| 截图 | `pyautogui.screenshot()` | `infra/desktop/ai_desktop.py` |
| **理解（OCR）** | `pytesseract.image_to_string(lang='chi_sim+eng')` 屏幕→OCR 文本 | ai_desktop.py |
| **变化检测** | 前后帧差 diff（=光流简化版，"变了没变"） | ai_desktop.py |
| 执行层 | pyautogui 点击/滚动/热键/输入 全套 | ai_desktop.py |
| 架构标注 | `Screen → desktop.screenshot → OCR → Born`（设计即闭环） | ai_desktop.py 头部注释 |

**修正结论**：之前判断"理解层缺"不准确——**项目已有 OCR 文本级理解**（认文字，不含元素坐标），缺的是**元素级 GUI 理解**（认按钮+输出坐标）。变化检测已有帧差版（=光流静态简化），UnifiedOpticalFlow 是它的完整升级。

### 待办

1. ~~元素级 GUI 理解评估~~ → **已落地（2026-08-22）**：variants 补丁区新增 `infra/desktop/variants/gui_element_ocr.py`（image_to_data word 级 box：text+坐标+置信度）+ `ai_desktop.locate_text_on_screen()` 轻量接线；**真实验证 PASS**：真实桌面截屏提取 517 个元素（"编辑"@(208,45) conf=88 等），L8 不可用返回空/None 正常
2. ~~elements_hint 接线~~ → **已落地（2026-08-22，验证 PASS）**：perception_hud.translate() 加 elements_hint（vision 帧 → gui_element_ocr 前 8 高置信元素 → "文字@x,y" 注入 _hud，≤5 行 + L8 降级）；真实验证：真实桌面帧 → "D@48,44；编辑@199,45；Work@47,133；Code@195,133…" hud_active=True
3. ~~光流升级~~ → **已落地（2026-08-22，验证 ALL PASS）**：variants 区新增 `motion_event.py`（轻量运动事件检测：帧差分块+活跃区域+方向粗估，纯 numpy 秒级零配置），接入 ai_desktop ActionVerifier（保留 pixels_changed 兼容 + 新增 motion_regions/motion_direction）；验证：相同帧 False/局部变化 True+4 区域+方向/形状不符 L8/None L8 全 PASS；UnifiedOpticalFlow/RAFT 保留精确视频理解场景（GUI 高频事件用轻量级）
4. 图标级框选（后续方向，yolo GUI 数据集）
- 诚实边界：OCR 对图形界面（图标/Canvas）无效，元素级理解仍需视觉模型或结构源

## 五、手机端对照（XML Kernel 路线，2026-08-22 查证）

**手机端不走截屏传图**，走 AutoGLM XML Kernel 结构化路线（参考 Open-AutoGLM/PhoneAgent，快 10-20×、成本低 95%）：

| 环节 | 手机端实现 |
|---|---|
| 感知源 | `GuiUnderstanding.scan()`：UI 树（无障碍 XML）→ 元素列表（文本/类/坐标/可点击） |
| 坐标化 | 解析 XML bounds `[x1,y1][x2,y2]` → 中心坐标 cx,cy |
| 注入 | `screen_text()` → "文字（类名，坐标 cx,cy）" → **screen_hint**（perception_hud 已有） |
| 执行 | PhoneOperationLoop（GuiUnderstanding→全脑推理→手机动作闭环） |

**结论**：手机端已经是"坐标化元素 + 注入全脑"的完整实现，无需截屏传回服务端。与桌面端形成两条互补路线：
- **手机端**：XML Kernel 结构化（UI 树+坐标，screen_hint）——标准控件 APP
- **桌面/虚拟屏**：视觉 OCR（截图+坐标，elements_hint）——通用/无 UI 树场景
- 诚实边界：XML Kernel 只覆盖有 UI 树的标准控件 APP；游戏/自定义绘制/视频画面无 UI 树 → 才需截屏视觉兜底（gui_understanding L19）

## 六、端到端测试记录（2026-08-22，真实运行）

### AB 基准（决策层对照）
- 脚本 `scripts/verified/_tmp_verify_gui_bench.py`（真实桌面 3 任务：记事本/计算器/资源管理器）
- **A 组 Ollama qwen3.5**：1/3（仅 1 次输出 done，且为假阳性——验证器命中屏幕既有文字）；**暴露问题**：推理模型思考截断（num_predict 不足）、done 倾向（见"此电脑"就认为完成）、60-90s/次（Arc 130T iGPU ~15 token/s）
- **B 组全脑（未训练占位）**：0/3（决策缺失）——对照意义：全脑未装配 = 决策缺失，第三方可临时填补但质量差
- **教训**：用第三方替代全脑决策现阶段不实用，反证全脑训练必要性

### 本地 GGUF 权重可用性修复（重要成果）
- 根因：transformers 5.3 的 `PACKAGE_DISTRIBUTION_MAPPING` 未登记 "gguf" → fallback 读 `__version__`（gguf 无此属性 → 'N/A' → InvalidVersion）
- 修复：重装 gguf 包 dist-info（0.19.0）+ 加载前 `gguf.__version__ = "0.19.0"`（绕过 mapping bug）
- 实测：Qwen2.5-0.5B-Instruct-Q4_K_M 加载 33.5s + CPU 推理 0.9s/16token ✅ → **data/seeds 与 data/model_repo 的 GGUF 全部可用**（LlamaCppEngine 之外的第二加载通道，无需装 llama_cpp）

### 屏幕感知层实测（脚本驱动，非模型驱动）
- 坐标化元素读取 8/8 成功（"编辑@199,45" 等）；运动检测合成帧 ALL PASS
- **严谨性教训（用户指出）**：此为感知层单体测试，操控权在脚本；"模型自主操控电脑"（决策权在模型）未验证，且**GUI 实测需人在电脑旁**（远程场景不适合跑，已暂停）

### 状态
- ✅ 感知层（元素读取/运动检测/注入）：已实测
- ⏸ 模型自主操控端到端：待人在电脑旁时验证（脚本已备 `_tmp_verify_gui_bench.py`）
