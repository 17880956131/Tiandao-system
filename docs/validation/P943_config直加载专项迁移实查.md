# P943 config yaml 直加载专项迁移实查

> 作者：天道系统 AI 助手（SubAgent，完全访问模式；承接 P936 遗留）
> 生成日期：2026-10-31；模型版本不可见（规则 U，禁止编造模型名）
> 编号：P943 实查 count=0。

## 实查结论

- config yaml 直加载类（os.path.join(root/project_root/_root, "configs", ...)）实查 **33+ 处**，**全部带调用方传入的 root 形参**（如 knowledge_engine/fusion.py:45、bridge.py:70、spatiotemporal_loader.py:51、pipeline_controller.py:46 等）。
- config_router 以全局 `_PROJECT_ROOT` 为根；调用方传 root 可能指向不同根 → **语义不等价**，blanket 迁移破坏"零行为变化"。

## 判定（守 P935-A 纪律）

- **不盲改**：无可 blanket 迁移的等价项。逐处需核 root 是否恒等于 _PROJECT_ROOT 后才能改；本线不冒险扩大。
- 不回退 P935-A 已修 3 处（training_engine/unified_bridge/core_engine）。

## 遗留
- 后续逐处核 root==_PROJECT_ROOT 后单处迁移；本线无代码改动。
