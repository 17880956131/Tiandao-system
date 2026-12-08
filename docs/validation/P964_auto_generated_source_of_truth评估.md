# P964 auto_generated source_of_truth 落定评估

> 作者：天道系统 AI 助手（SubAgent，完全访问模式）
> 生成日期：2026-10-31；模型版本不可见（规则 U）
> 承接：P963 消歧正解=生成脚本输出 source_of_truth。

## 实查（推翻 P963 假设）
- 全库扫描 scripts/ + src/ 引用 `auto_generated_components` 者：仅 `src/systems/tiandao/__main__.py`（仅引用 yaml 路径，**非生成逻辑**）。
- **无活跃生成脚本**：auto_generated_components.yaml 是一次性生成后已提交的静态文件，生成它的脚本在 tmp/（已清理）。
- 故 P963"手改会被重生成覆盖"的前提**不成立**——没有重生成器。

## 结论（边界登记）
- 无脚本可改"加 source_of_truth 字段"；要加须手改静态 yaml 中全部条目（2790 条）=大批量配置改动，超出本项安全范围。
- 替代登记：消歧正解若要落地，需先重建生成脚本（输入权威分片→输出带 source_of_truth）——属新工具脚本，登记待拍板。
- 当前 auto_generated 静态文件不擅改（零破坏加载链）。

## 回退锚点
- 无改动=无需回退。
