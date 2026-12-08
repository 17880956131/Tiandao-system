# Tiandao 算法插件目录
# 每个 plugin_*.py 文件会自动被发现和注册到主循环
#
# 使用方法:
#   1. 在此目录创建 plugin_xxx.py
#   2. 继承 AlgorithmPlugin 实现需要的钩子
#   3. 重启服务 → 自动生效
#
# 钩子函数:
#   on_perceive(perception, ctx) → 修改感知数据
#   on_verify_output(report, action, ctx) → 修改验证报告
#   on_learn(output_vr, cognitive, action, ctx) → 触发学习
#   on_post_action(result, ctx) → 动作后处理
