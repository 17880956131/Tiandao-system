# 阶段② 小尺寸视觉模型接入 — 验证报告（qwen2.5vl:3b）

> **溯源署名（规则U）**：作者=MoA 执行子代理；生成模型=Doubao（版本不可见，不编造）；生成日期=2026-12-07；事实来源=本机实测（Ollama HTTP /api/tags·/api/ps·/api/chat、Pillow downscale、psutil 内存采样、pytest 回归）。
> **范围**：仅本阶段允许的这一次模型下载；零 pip 安装；未 git commit；除改动清单外未触碰其他未提交文件。
> **项目根**：`C:\Users\17880\Desktop\Tiandao-system`（Windows 10.0.26300，Python 3.10.10，venv `.venv`）。

---

## 一、总体结论

| 判据 | 结论 | 实测 |
|---|---|---|
| 模型已拉取并入 `/api/tags` | ✅ | `qwen2.5vl:3b`，3052.4 MB，digest `fb90415c…` |
| 适配器对 ≥2 张本地图返回非空、无崩溃 | ✅ | 3 张图全部非空、exit 0 |
| 三既有测试无回归 | ✅ | 21/21，0 失败（20.93s） |
| 回答引用可见内容、两图可区分 | ✅ | 见第三节：人像 / 双狗含文字 / 多格漫画，三类内容互不相同 |
| 内存 ≤65%（规则W） | ⚠️ **峰值超阈值，作为 caveat** | psutil 峰值 **80.8%**；最小可用 **6.04GB**（≥6GB 硬安全线），无耗尽；结束回落 59.0% / 12.89GB |
| 严禁两模型同时常驻 | ✅ | 推理前后 `/api/ps` 均为空；视觉模型 keep_alive=0，逐轮卸载 |

**一句话**：qwen2.5vl:3b 已落地，`think_with_image` 薄适配跑通本地图片场景推理；回答能落到具体可见物体/人物/文字。唯一风险是 CPU 推理峰值内存短暂越过 65%（但可用内存守住 6GB 硬线，未耗尽），与规则W 的 65% 软阈值存在边界冲突，需在使用约束上限制并发与上下文。

---

## 二、模型拉取

- 标签：`qwen2.5vl:3b`（q4_K_M，Text+Image，125K 上下文；该库无更小 tag）。
- 拉取：`ollama pull qwen2.5vl:3b`；首次下载中途网络停滞（partial 3052.3MB 后 30s 零增量），断点续传后完成，`PULL_EXIT=0`。
- `/api/tags` 确认存在，体积 3052.4MB；拉取前后 `/api/ps` 均为空（未提前驻留）。
- 拉取前已先 `keep_alive=0` 卸载 `qwen2.5:0.5b`，保证下载/推理期间不与文本模型争驻留。

## 三、视觉推理结果（真实回答 + 延迟）

适配器：`RealtimeLlmThinker.think_with_image(prompt, image_path)`，标准库 urllib POST `/api/chat`，messages 带 `images:[base64]`，`stream=false`、`think=false`，`num_ctx=4096`，`keep_alive=0`。大图 Pillow downscale 到最长边 1024 JPEG（quality 85）后再编码。

| # | 图片绝对路径 | 延迟(ms) | 回答（非空，节选/全文） |
|---|---|---|---|
| 1 | `C:\Users\17880\Desktop\Tiandao-system\services\avatar\models\face.png` | 16795.0 | 女性观感；长发带发饰；浅色传统服饰（白/浅蓝）；背景模糊可见绿色植物与建筑轮廓；脸上红色妆容、戴耳环、颈部有项链/装饰；整体古典优雅。 |
| 2 | `C:\Users\17880\Desktop\Tiandao-system\data\datasets\benchmarks\images\intr.png` | 14388.2 | 两只狗，左肌肉发达、右瘦弱；上方文字 “II-Bench”；左下 “HUMAN”、右下 “MLLM”。 |
| 3 | `C:\Users\17880\Desktop\Tiandao-system\data\datasets\benchmarks\images\II-bench-sample.jpg`（6260×4644，已 downscale） | 17697.0 | 多格漫画：男人在河边钓鱼；逐格加入心形图案、心形内小人、小人持鱼竿；末句被 max_tokens 截断。 |

- **可区分性**：图 1 为人像描述、图 2 为双狗对比 + 界面文字、图 3 为多格漫画叙事，三类答案内容互不相同，非模板套话。
- **视觉证据强度**：图 2 准确读出画面文字 “II-Bench / HUMAN / MLLM”，属强视觉识别信号，非先验猜测。
- 延迟说明：每轮 `keep_alive=0` 卸载，下一轮冷加载 3B 视觉模型，单轮 14.4–17.7s（CPU 推理，含模型加载 + 编码 + 生成）；非热驻留速度。

## 四、内存（规则W，31.4GB 焊死）

| 测点 | psutil 已用% | 可用 GB | 备注 |
|---|---|---|---|
| 基线（推理前） | 59.0% | 12.90 | WMI 同口径 58.9–59.6%，free 12.7–12.9GB |
| **推理峰值** | **80.8%** | **最小可用 6.04** | 0.5s 间隔采样；硬安全线 ≥6GB，守住 |
| 推理结束（卸载后） | 59.0% | 12.89 | `/api/ps` 为空，回落基线 |

- **判定**：峰值已用 **80.8% > 65% 软阈值（caveat，未伪装通过）**；但全程最小可用内存 **6.04GB ≥ 6GB 硬安全线**，无耗尽、无交换崩溃。
- 增量来源：3B 量化权重 + 视觉编码器 + 4096 上下文在 CPU 内存展开；基线本身已约 59%（其他常驻进程），叠加模型后越过 65%。
- 约束建议：视觉推理时不同时跑语音闭环/SER/音频编码器；保持 `num_ctx=4096`；单模型驻留、用完即卸载。若后续要求峰值 ≤65%，需更小视觉模型或 GPU/NPU 卸载（本期零下载范围内不可达）。

> 采样口径备注：峰值已用% 与最小可用 GB 来自 psutil 0.5s 采样；WMI 口径基线/结束点已用 Get-CimInstance 复核。`/api/ps` 在调用返回瞬间采样为空（模型 keep_alive=0 随即卸载，CPU 驻留未在 ps 列出），内存峰值与非空回答佐证模型已真实加载。

## 五、回归测试

命令：`python -m pytest tests\test_realtime_avatar.py tests\test_realtime_lip_sync.py tests\test_tts_viseme.py -q`（offscreen）

- **21 passed / 0 failed**，20.93s，exit 0。
- L8 软失败实测：缺图 → `""`；空 prompt → `""`；不抛异常。配置读取：`vision_model=qwen2.5vl:3b`、`vision_num_ctx=4096`。

## 六、代码改动清单（共 2 个文件）

| 文件 | 类型 | 改动与原因 |
|---|---|---|
| `configs\services\realtime_llm.yaml` | 修改 | `realtime_llm` 段新增 `vision_model: "qwen2.5vl:3b"`、`vision_num_ctx: 4096`；配置驱动，不硬编码。 |
| `src\common\L4_0_engines\cognitive\realtime_llm_thinker.py` | 修改 | `_DEFAULTS` 增 vision_model/vision_num_ctx；`__init__` 读取两键；新增公共方法 `think_with_image(prompt, image_path)`：urllib 直连 `/api/chat`，messages 带 images base64，stream=false/think=false，options num_ctx=4096，keep_alive=0；缺图/空提示/任何异常 L8 返回 `""`。不新建模块、不复用不支持 images 的 OllamaReasoner 链路。 |

- 未 pip 安装、未下载除 `qwen2.5vl:3b` 外的任何模型；未改 IL 标签；未 git commit；除上述两文件外未改 `src/`、`configs/` 其他内容。
- 调试探针 `tmp\b2_vision_probe.py` 与 downscale 临时 JPEG（曾因 TEMP 回退落到项目根）已清理。

## 七、仍存在的局限

1. **峰值内存超 65%**：CPU 跑 3B 视觉模型峰值 80.8%，仅靠 6GB 可用线兜底；不可与重任务并发。
2. **单轮延迟高**：冷加载 14.4–17.7s/张，不满足实时对话；如需实时需热驻留（与规则W 内存约束冲突）或 GPU/NPU 卸载。
3. **生成截断**：`max_tokens=128` 下长漫画描述末句被截断；如需完整描述需上调 tokens（再增内存）。
4. **身份/对齐**：视觉链路复用文本 system_prompt，未单独验证视觉场景下的身份锚定与幻觉控制。

## 八、证据文件绝对路径

目录：`C:\Users\17880\Desktop\Tiandao-system\docs\validation\evidence\vision_qwen25vl\`

| 文件 | 说明 |
|---|---|
| `vision_inference_result.json` | 每图路径/prompt/回答/延迟、内存基线/峰值/结束、驻留清单、L8 实测输入 |
| `stage2_视觉接入报告.md` | 本报告 |
