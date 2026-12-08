# P962 P477 learn_orchestrator 根治评估

> 作者：天道系统 AI 助手（SubAgent，完全访问模式）
> 生成日期：2026-10-31；模型版本不可见（规则 U）
> 承接：P960 登记 UnifiedLearnOrchestrator=P477 遗留 bootstrap 未装配。

## P477 背景
- P477 文档未在 docs/validation 找到同名文件（P47x 段无 P477_*.md）；背景引自 P875 L46：完整 bootstrap（web/KG/Hilbert/闭环等 9 子步骤）仍未被装配调用。

## 无消费复核（实查）
- 实物：`src/common/L2_0_tools/training/learn_orchestrator.py` + `configs/services/training/learn_orchestrator.yaml`。
- 注册位置：module_registry/common/078_common_L2_0_tools_training.yaml、system.yaml、layer6_runtime/_system_mount.yaml、quick_reference 等多处登记。
- 运行痕迹：`logs/modules/tiandao_learn_orchestrator_27084.log` 存在——说明该 daemon 历史上**曾被拉起运行过**，非纯零产物死资产；但完整 9 步 bootstrap 链未被生产主循环装配。

## 方案评估

| 方案 | 内容 | 判据 | 结论 |
|---|---|---|---|
| ①装配接入 | 把 9 步 bootstrap 接入 unified 训练接线 | 需改 system_mount/装配代码（代码级改造） | **待拍板，不硬改** |
| ②保持 registered 低开 | 明确登记"保持"状态 | 无替代者（规则 V 不可下线） | **采纳** |

## 结论
- 采纳**方案②**：UnifiedLearnOrchestrator 无更优替代者（规则 V 不可下线）；历史有运行日志但完整 bootstrap 未入生产主循环。
- 方案①装配接入涉及代码级改造（system_mount 9 子步骤接线），登记待拍板，本项不硬改。
- 边界：P477 原文档缺失，背景以 P875 转述为准。
