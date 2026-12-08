# 案例：种子模型归位与自动扫描注册（补丁19）

> ⚠️ **历史文档标记**
> 本文档为历史验证记录，其中描述的`data/seeds/`目录结构已失效。
> 当前模型文件已统一存储在`data/models/`下，GGUF模型在`data/models/gguf/`。
> 详见 [DOCUMENT_STATUS.md](../DOCUMENT_STATUS.md) 和 [P311_数据目录治理专项方案.md](P311_数据目录治理专项方案.md)。


日期：2026-08-04 ｜ 状态：✅ 完成 ｜ 验证：V1-V6 全过 + 种子解析 9/9

## 1. 背景

用户发现项目根目录散落 5 个已量化模型（约 5.1GB）参数未接入，并追问"为什么没有自动扫描注册机制"。

## 2. 根因（为什么没有自动扫描注册）

调查实锤"发现→登记断链"：

| 环节 | 现状 | 断链点 |
|---|---|---|
| 发现 | `pretrained_scan.py::scan_pretrained_models()` 已能发现 .gguf/.pt/.safetensors | 只返回列表，不写回注册表 |
| 调用 | `bootstrap_core.py` 仅 hybrid 模式调用扫描做权重注入 | 扫描结果只用一次，不回流 |
| 登记 | `weight_registry.py` scan_order 由**已登记 sources** 推导 | 新文件不手工登记就永远不被 resolve |
| 模块扫描 | `auto_scan.yaml` 只扫代码模块（src/tiandao → module_integration.yaml） | 权重文件不在扫描范围 |

本质：权重注册表是"登记驱动"而非"发现驱动"；扫描函数是"被动工具"。

## 3. 实施

- **P0 归位**：根目录 5 个 GGUF → data/seeds/。4 个独有模型移动（Ministral-3B 2047MB / DeepSeek-R1-1.5B 1066MB / mmproj-Ministral 801MB / mmproj-gemma 941MB）；embeddinggemma 经 MD5 确认与 seeds/embedding 完全重复（81150269...8BE2）→ 删根目录副本。
- **P0 登记**：weight_registry.yaml seed_models sources 追加 5 条（priority 5-9）+ scan_order 列表 + description 更新。
- **P0 验证**：gguf 库解析 9/9（架构/参数量/量化类型/采样张量可读），报告 data/reports/seed_models_verify_report.json。
- **P1 补链**：新建 `src/common/L2_0_tools/seeds/seed_auto_register.py`（扫描→diff→行级写回→报告）+ auto_scan.yaml weights 段 + bootstrap_core.py hybrid 扫描后挂接（L8 降级）。

## 4. 验证实证（V1-V6）

| 项 | 结果 |
|---|---|
| V1 扫描发现 | 9/9（含 embedding 子目录递归） |
| V2 diff 幂等 | 已登记 9 → 新增 0 |
| V3 写回保留注释 | 注释行数 0 变化 |
| V4 写回可解析 | sources 9→10，yaml.safe_load 通过 |
| V5 L8 降级 | 目录缺失不崩溃，found=0 |
| V6 报告落盘 | seed_auto_register_report.json |

## 5. 经验教训

1. **scan_pretrained_models 不递归子目录**（glob 顶层）：embedding/ 种子漏发现 → rglob 递归补漏并去重。
2. **weight_registry 有两个 seed_models 顶层键**（models 段 + components 段），且文件尾部有列表项 `- weight_component: seed_models` 干扰锚点定位 → 排除 `- ` 列表项 + 冒号匹配 + 从后往前取 components 段。
3. **写回禁止 yaml.dump 全量重写**（丢注释）→ 行级插入 + 写前备份 .bak + 写后 yaml.safe_load 语法校验。
4. **扫描 RAM 自适应截断**：scan_pretrained_models 的 max_models=None 时按 RAM 截断，2GB 级大模型可能被砍 → 显式传大值。

## 6. 衔接与预引

- 衔接：补丁17（配置治理方法论）→ 本周期用自动机制防手工漏登；补丁18（智能核心压缩）→ 新种子可进压缩对象池。
- 预引：三版本叠加链（pretrained.yaml）可扩展新角色；种子自动注册报告可纳入健康度门。
