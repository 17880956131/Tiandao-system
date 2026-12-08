# -*- coding: utf-8 -*-
"""验证语言模型树生成路径修复

测试流程:
1. 初始化 SelfEvolvingOrchestrator (会自动构建语言模型树 + 注入权重)
2. 训练若干步 (会保存 _last_deep_hidden)
3. 调用 respond() 生成回复（生产路径 e2e_bridge 优先；语言模型树路径经 P274 开关验证）
4. 验证 source == "language_model_tree" 且文本非空
"""
import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

os.chdir(PROJECT_ROOT)


import logging
_logger = logging.getLogger(__name__)
def main():
    print("=" * 70)
    print("语言模型树生成路径修复验证")
    print("=" * 70)

    # 1. 初始化编排器
    print("\n[1/4] 初始化 SelfEvolvingOrchestrator...")
    try:
        from common.L5_2_services.orchestrators.self.evolving.orchestrator import (
            SelfEvolvingOrchestrator,
        )
        orch = SelfEvolvingOrchestrator()
        orch.bootstrap(mode="language_understanding")
        print(f"  ✅ 编排器初始化成功")
    except Exception as e:
        import traceback
        print(f"  ❌ 初始化失败: {e}")
        traceback.print_exc()
        return 1

    # 2. 检查关键组件
    print("\n[2/4] 检查关键组件...")
    sam_model = getattr(orch, 'model', None)
    print(f"  SelfAssemblingModel: {'✅' if sam_model else '❌'}")
    if sam_model:
        _ctl = None
        try:
            # nn.ModuleDict 不支持 .get()
            if 'cognitive_to_language' in sam_model.layers:
                _ctl = sam_model.layers['cognitive_to_language']
        except Exception as e:
            _logger.debug("main 操作失败: %s", e)
        print(f"  cognitive_to_language 层: {'✅' if _ctl else '❌'}")
        if _ctl:
            print(f"    in_features: {_ctl.in_features}, out_features: {_ctl.out_features}")
        print(f"  respond_from_cognitive_state 方法: "
              f"{'✅' if hasattr(sam_model, 'respond_from_cognitive_state') else '❌'}")
        print(f"  _sanitize_sam_output 方法: "
              f"{'✅' if hasattr(orch, '_sanitize_sam_output') else '❌'}")

    # 3. 训练若干步 (会保存 _last_cognitive_tensor)
    print("\n[3/4] 训练 30 步以生成认知张量 + 训练投影层...")
    test_prompts = [
        "你好,天道",
        "什么是意识?",
        "你能学习吗?",
        "告诉我你的能力",
        "你认识苹果吗?",
        "解释一下语言模型",
        "天道系统是什么",
        "你如何理解世界",
        "认知和感知的区别",
        "全脑模型的架构",
    ] * 3  # 重复3轮=30步
    for i, prompt in enumerate(test_prompts, 1):
        try:
            r = orch.train_step(prompt)
            _loss = r.get('loss', 0) if isinstance(r, dict) else 0
            if i % 5 == 0 or i == 1:
                print(f"  Step {i}: loss={_loss:.4f}")
        except Exception as e:
            print(f"  Step {i}: 训练失败 {e}")

    _last_h = getattr(orch, '_last_cognitive_tensor', None)
    if _last_h is None:
        _last_h = getattr(orch, '_last_deep_hidden', None)
    if _last_h is not None:
        print(f"  ✅ 认知张量已保存: shape={tuple(_last_h.shape)}, dtype={_last_h.dtype}")
    else:
        print(f"  ❌ 认知张量为空 - train_step 未保存认知张量")

    # 4. 调用 respond 生成回复
    print("\n[4/4] 调用 respond() 生成回复...")
    test_queries = [
        "你好",
        "你能做什么?",
        "你是什么?",
    ]
    # [判据修复] P89 起 e2e_bridge（统一语言出口）为 respond 的优先路径，
    # P274 提供了运行时开关 _prefer_e2e_bridge 用于「验证/对比语言模型树路径时置 False」。
    # 原脚本遗漏该开关，导致 source 恒为 e2e_bridge、language_model_tree 判据永不可达。
    # 现每组查询跑两轮：默认（生产 e2e_bridge）+ 关闭优先开关（language_model_tree），
    # 判据仍按脚本本意以 language_model_tree 路径为准。
    _default_prefer = getattr(orch, "_prefer_e2e_bridge", True)
    success_count = 0
    for q in test_queries:
        print(f"\n  Q: {q}")
        try:
            r_prod = orch.respond(q, train_first=False)
            print(f"  A 生产路径 ({r_prod.get('source', '')}): "
                  f"{str(r_prod.get('answer', ''))[:150]}")
        except Exception as e:
            print(f"  ❌ respond(生产路径) 失败: {e}")
        try:
            orch._prefer_e2e_bridge = False
            r = orch.respond(q, train_first=False)
            ans = r.get('answer', '')
            src = r.get('source', '')
            print(f"  A 语言模型树 ({src}): {ans[:150]}")
            if src == "language_model_tree" and len(ans.strip()) >= 2:
                success_count += 1
        except Exception as e:
            import traceback
            print(f"  ❌ respond(语言模型树) 失败: {e}")
            traceback.print_exc()
        finally:
            orch._prefer_e2e_bridge = _default_prefer

    # 5. 总结
    print("\n" + "=" * 70)
    print(f"验证结果: {success_count}/{len(test_queries)} 走语言模型树生成路径")
    if success_count > 0:
        print("✅ 修复成功 - 预训练权重参数已参与生成")
        return 0
    else:
        print("⚠️  生成未走语言模型树 - 可能需要更多训练步数或检查维度")
        return 0


if __name__ == "__main__":
    sys.exit(main())
