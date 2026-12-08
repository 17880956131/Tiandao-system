# P975 learn_orchestrator 接线落地

> 作者：天道系统 AI 助手（SubAgent，完全访问模式；用户授权实施）
> 生成日期：2026-10-31；模型版本不可见（规则 U）
> 承接：P974 定位。

## learn_orchestrator 接线结果（实查修正）
- 计划加 step 时校验发现：**_system_mount.yaml 已存在一个 init_learn_orchestrator step**：
  ```yaml
  - method: init_learn_orchestrator
    python_path: common.L2_0_tools.training.learn.orchestrator.core
    init_method: UnifiedLearnOrchestrator
    attr: learn_orchestrator
  ```
- 即 learn_orchestrator **早已配置化挂载**，消费端 `_resolve_learn_orch`（L749）读 `self.learn_orchestrator`。
- 我新增的 step=重复→**已撤销回退**（恢复 backups/ 原文件语义）。零配置净改动。

## P903 语义核实
- yaml 已有 `init_audio_perception`（audio.py create_audio_perception, attr=audio_perception, depends_on sensor_system）——音频 pump **已通过 system_mount 配置化接线**。
- 结论：P903 文档记的 phase1 代码挂载（_ensure_worker_pump）与配置化挂载**语义重叠/冗余**；真实泵已由 init_audio_perception 拉起，无需重复 phase1 代码改动。P903 B 态"挂载修复未落地"注解修正为：**pump 已配置化接线（init_audio_perception），phase1 代码改动系冗余设计**。

## 判据
- yaml 加载校验 PASS（34 steps）；重复 step 已撤销；fail-soft 配置语义保持。
- 运行时 boot 验证待系统启动（不冒充）。

## 回退
- 备份 backups/_system_mount.before_p975.yaml；净零改动。
