# Scripts — 天道系统工具脚本

> **运行方式**：所有脚本从项目根目录执行，如 `python scripts/verify_integration.py`

## 🔴 验证类（每次修改后必跑）

| 脚本 | 说明 |
|------|------|
| `verify_integration.py` ★ | 架构集成验证：C4系统导入 + 工具脚本存在性 + 基础架构检查 |
| `check_orphan_classes.py` ★ | 孤儿类扫描：未继承 foundation 基类检测（支持 `--strict` CI模式） |
| `check_duplicate_signatures.py` ★ | 函数签名级重复实现检测（支持 `--min-files N`） |
| `detect_lazy_imports.py` ★ | 延迟导入检测：函数/方法内 tiandao 模块导入（AST级） |
| `detect_import_side_effects.py` ★ | 导入副作用检测：import 时 `os.makedirs` 等 I/O 操作 |
| `detect_circular_deps.py` | 循环依赖 AST 检测（简化版） |
| `verify_circular_imports.py` ★ | 循环导入全量验证：AST 依赖图 + 豁免表 + 死文件检测（环境门禁[6]数据源） |
| `verify_dead_references.py` ★ | 死引用全量验证：文档/配置中对已删对象的引用扫描（环境门禁[5]数据源） |
| `detect_similar_concepts.py` | 概念相似度检测与聚类（四道查重第2关：`--threshold 0.5`） |
| `check_function_mapping.py` ★ | 功能映射查询（四道查重第1关：`-q "关键词"`） |
| `check_duplicate_functions.py` | 重复功能检查（函数级重复扫描） |
| `check_directory_naming.py` | 根目录命名白名单合规检查 |
| `check_module_id_registration.py` | 模块ID注册验证 |
| `check_rule_sync.py` ★ | 规则分发一致性自检与同步（真源 → `.cursor`/`.workbuddy` 镜像，支持 `--fix`） |
| `find_hardcoded_data_paths.py` | 硬编码数据路径扫描 |
| `final_audit.py` | 初始化+训练+关闭后产出文件审计 |

## 🟡 合规类

| 脚本 | 说明 |
|------|------|
| `test_seed_compliance.py` ★ | 种子模型加载 + 许可证合规 + 来源追溯（完整流程模拟） |
| `lint_precommit.py` ★ | Pre-commit 自动护栏：裸吞异常、硬编码路径/端口、线程安全等6类规则 |

## 🟢 工具类

| 脚本 | 说明 |
|------|------|
| `start.py` ★ | 统一启动入口（10子命令） |
| `tiandao_boot.py` | 系统引导启动 |
| `data_integrity_tool.py` | 数据完整性校验与恢复（防云盘损坏） |
| `cloud_sync_diagnostic.py` | 云盘同步状态诊断 |
| `clean_storage.py` | 存储清理 |
| `clean_empty_dirs.py` | 空目录清理 |
| `cleanup_core_shells.py` | core/ 空壳文件引用验证 + 安全删除 |
| `stats_engines.py` | 引擎统计 |

## 🔵 训练类

| 脚本 | 说明 |
|------|------|
| `train_e2e.py` | 端到端训练 |
| `train_meditation_os.py` | 冥想OS训练 |
| `train_dual_track_encoding.py` | 双轨编码训练 |
| `online_train_multimodal.py` | 在线多模态训练 |
| `run_autonomous_training.py` | 自主训练入口 |
| `run_auto_learning.py` | 自动学习 |

## ⚪ 演示 / 运行时 / 测试

`demo_*.py` — 可视化演示（四头注意力/基因/社会注意力矩阵）
`test_*.py` — 功能模块专项测试（80+ 个，按模块名定位）
`*_watch*.py` / `awakening.py` / `born_curiosity.py` — 电影/视频感知运行时脚本

## ⚠️ 历史遗留（已完成使命）

| 脚本 | 说明 |
|------|------|
| `run_phase1_merge.py` ~ `run_phase5_final.py` (5个) | 一次性模块合并脚本（已完成） |
| `find_duplicates.py` | 与 `check_duplicate_functions.py` 功能重叠 |
| `ai_ai_dialogue_v2.py` / `tiandao_watch_movie_v2.py` | `_v2` 后缀违反规则G |
| `test_e2e_debug3.py` / `test_e2e_debug4.py` | `_debug` 后缀暗示临时调试 |
| `_*` 下划线前缀 (11个) | 内部/一次性诊断脚本 |

> ★ 星标 = 推荐常用
