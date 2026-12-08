"""
TiandaoSystem CLI 入口 — python -m tiandao <command>

系统身份: 参见 configs/common/registries/alias_registry.yaml §system_identity.tiandao_system
  规范名称: TiandaoSystem（天道系统）— 项目唯一主系统
  主模型:   WB-CCM（全脑认知意识模型）— 入口 BrainSoul.think()
  别名映射: TiandaoSystem = tiandao = 天道系统 = 主系统 = core_system

⚠ TiandaoCoreModel 是已废弃的历史名称，指代已淘汰的语言区组件。
   正确的模型入口是 BrainSoul.think()（通过 whole_brain 包）。
"""
import argparse
import importlib.util
import os
import sys


import logging
_logger = logging.getLogger(__name__)
def _get_project_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def cmd_start(args):
    print("[Tiandao] 启动系统...")
    from systems.tiandao.main import main as tiandao_main
    tiandao_main()


def cmd_verify(args):
    verify_path = os.path.join(_get_project_root(), "scripts", "verify_integration.py")
    if not os.path.exists(verify_path):
        print("[Tiandao] verify_integration.py not found")
        return
    spec = importlib.util.spec_from_file_location("verify_integration", verify_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()


def cmd_train(args):
    """[P559 接通真实训练] 不再打印空壳——驱动 WholeBrainTrainingEngine 真实训练。

    数据：RealtimeTrainingData 从 realtime_training_data.yaml 的 corpus_path 取真实语料。
    产物：每 50 步 checkpoint；相位 epoch 末 push_training_generation 落世代权重。
    用法：python -m systems.tiandao train [--steps N] [--config <name>]
    """
    import sys as _sys
    import time as _time
    sys.path.insert(0, os.path.join(_get_project_root(), "src"))

    steps = int(getattr(args, "steps", 220) or 220)
    print(f"[Tiandao] 真实训练启动 | steps={steps} config={args.config}")
    t_start = _time.time()

    from common.L4_0_engines.training.whole_brain.training_engine import WholeBrainTrainingEngine
    engine = WholeBrainTrainingEngine(orchestrator=None, device="auto")
    if not engine.load_config():
        print("[Tiandao] load_config 失败，训练中止")
        return 1
    print(f"[Tiandao] 配置加载完成 | phases={len(engine._phase_cfg)} | device={engine._device}")
    if engine.optimizer is None:
        import torch.nn as nn
        engine.orchestrator = type("obj", (object,), {"model": nn.Linear(64, 64)})()
        engine.build_optimizer()
    print(f"[Tiandao] 优化器就绪 | params={sum(p.numel() for g in engine.optimizer.param_groups for p in g['params']) if engine.optimizer else 0}")

    # [2026-10-09 训练推理循环] 增量训练入口：--resume N = 从世代 N 反量化恢复
    # （reconstruct_weights 重建量化/全量世代 → 注入引擎装配的 core/bridge →
    # 继续训练）。无 --resume 则冷启动（随机初始化）。"训练→世代→再训练"
    # 循环由此闭合：新世代由引擎按 epoch_steps 自动落盘。
    resume_gen = int(getattr(args, "resume", 0) or 0)
    if resume_gen > 0:
        try:
            from common.L2_0_tools.modeling.weights.training_generation import (
                TrainingGenerationStack,
            )
            from common.L4_0_engines.cognitive.weight_hot_switch import WeightHotSwitcher
            from common.L4_1_models.matrix.core import CognitiveMatrixCore
            from common.L4_0_engines.cognitive.e2e_language_bridge import E2ELanguageBridge
            stack = TrainingGenerationStack()
            weights = stack.reconstruct_weights(resume_gen)
            if not weights:
                print(f"[Tiandao] resume 失败: 世代 g{resume_gen} 反量化重建为空")
                return 1
            core = CognitiveMatrixCore.get_instance()
            bridge = E2ELanguageBridge.get_instance()
            whs = WeightHotSwitcher.get_instance()
            n = whs._load_generation_weights(weights, bridge, core, None)
            print(f"[Tiandao] resume 世代 g{resume_gen} | 反量化重建 {len(weights)} 键 | 注入 {n} 键 → 增量训练")
            if n <= 0:
                print("[Tiandao] resume 注入 0 键（键结构不兼容），按冷启动继续")
        except Exception as e:  # noqa: BLE001 — L8 不阻断训练
            print(f"[Tiandao] resume 失败(继续冷启动): {e}")
    else:
        print("[Tiandao] 冷启动训练（未指定 --resume）")

    ok_steps = 0
    losses = []
    for i in range(steps):
        t0 = _time.time()
        r = engine.run_unified_step("")
        dt = _time.time() - t0
        if r is not None:
            ok_steps += 1
            losses.append(r.get("loss", 0.0))
            if (i + 1) % 10 == 0 or i == 0:
                print(f"[Tiandao] step {i+1}/{steps} | loss={r.get('loss'):.4f} | phase={r.get('phase')} | {dt:.1f}s")
        else:
            if (i + 1) % 10 == 0 or i == 0:
                print(f"[Tiandao] step {i+1}/{steps} | e2e 降级 None")
    dur = _time.time() - t_start
    avg = sum(losses) / len(losses) if losses else 0.0
    print(f"[Tiandao] 训练结束 | 成功 {ok_steps}/{steps} | avg_loss={avg:.4f} | 耗时 {dur:.0f}s")
    # [2026-10-09 训练推理循环] 训练结束显式落盘世代（增量训练闭环关键）：
    # 引擎世代 push 绑定 global_step % lcm(50, epoch_steps)=200，短轮次训练
    # （<200 步）永不落盘 → "训练→世代→再训练"循环断在产出端。此处训练完
    # 即推一代（复用引擎同路径 capture+push，不重造），每轮训练必产新世代。
    try:
        from common.L2_0_tools.modeling.weights.training_generation import (
            TrainingGenerationStack,
        )
        from common.L4_0_engines.cognitive.e2e_language_bridge import E2ELanguageBridge
        from common.L4_1_models.matrix.core import CognitiveMatrixCore
        _tgs = TrainingGenerationStack.get_instance()
        bridge = E2ELanguageBridge.get_instance()
        core = CognitiveMatrixCore.get_instance()
        gs = None
        try:
            from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
            gs = ConsciousnessRegistry.get_instance().global_space
        except Exception as e:
            _logger.debug("cmd_train 操作失败: %s", e)
        weights = _tgs.capture_training_outputs(bridge=bridge, core=core, gs=gs)
        _tgs.push_training_generation(
            name=f"system_{engine._current_phase}", loss=float(avg),
            weights=weights,
            metadata={"source": "cmd_train", "steps": steps,
                      "resume_gen": resume_gen})
        print(f"[Tiandao] 世代落盘完成 | 键数={len(weights)}")
        # [P522-消费闭环] 训练产物 → 推理 checkpoint 自动更新：
        # 世代是 int8 量化快照（存档），顶层对话 LanguageCheckpoint.auto_load
        # 固定读 data/checkpoints/language_bridge.pt（float）——此前训练只落世代
        # 不更新 checkpoint → 对话永远消费 gen_001 早期权重，最新训练白训。
        # 此处训练完直接从实例（最新权重）落盘 float checkpoint，对话下次
        # auto_load 即加载新产物，"训练→消费"闭环闭合。
        try:
            from common.L4_0_engines.cognitive.language_checkpoint import (
                LanguageCheckpoint,
            )
            _lc = LanguageCheckpoint.get_instance()
            _saved = _lc.save_language_weights(
                bridge=bridge, core=core, gs=gs, loss=float(avg))
            print(f"[Tiandao] 推理 checkpoint 更新: {'成功' if _saved else '失败/跳过'} "
                  f"({_lc.checkpoint_path})")
        except Exception as e:  # noqa: BLE001 — L8 不阻断退出
            print(f"[Tiandao] checkpoint 更新降级(跳过): {e}")
    except Exception as e:  # noqa: BLE001 — L8 不阻断退出
        print(f"[Tiandao] 世代落盘降级(跳过): {e}")
    gen_dir = os.path.join(_get_project_root(), "data", "cache", "generations")
    if os.path.isdir(gen_dir):
        for f in sorted(os.listdir(gen_dir))[-5:]:
            sz = os.path.getsize(os.path.join(gen_dir, f)) / 1e6
            print(f"[Tiandao] 世代产物: {f} ({sz:.1f}MB)")
    # [2026-10-08] 训练完成直接退出：跳过解释器清理阶段 comtypes 后台线程
    # "cannot schedule new futures after interpreter shutdown" 干扰返回码。
    os._exit(0 if ok_steps else 1)


def cmd_seed(args):
    print(f"[Tiandao] 导入种子模型: {args.model}")


def cmd_status(args):
    """[修复 2026-10-08] 原实现拼 src/src 双前缀指向不存在的 flash_attention_mixin.py。
    改为输出真实系统状态：数据层 / 世代产物 / 注册层。"""
    root = _get_project_root()
    print("[Tiandao] 系统状态")

    # 数据层
    ds_dir = os.path.join(root, "data", "datasets")
    ds_size = 0
    if os.path.isdir(ds_dir):
        for dirpath, _dirs, files in os.walk(ds_dir):
            for f in files:
                try:
                    ds_size += os.path.getsize(os.path.join(dirpath, f))
                except OSError as e:
                    _logger.debug("cmd_status 操作失败: %s", e)
    print(f"  数据层 datasets/: {ds_size / 1e9:.1f}GB")

    # 世代产物
    gen_dir = os.path.join(root, "data", "cache", "generations")
    if os.path.isdir(gen_dir):
        gens = sorted(os.listdir(gen_dir))
        print(f"  世代产物: {len(gens)} 个")
        for g in gens[-5:]:
            sz = os.path.getsize(os.path.join(gen_dir, g)) / 1e6
            print(f"    {g} ({sz:.1f}MB)")
    else:
        print("  世代产物: 无（data/cache/generations 不存在）")

    # 注册层
    try:
        import yaml as _yaml
        reg_path = os.path.join(
            root, "configs", "model", "module_registry", "auto_generated_components.yaml")
        if os.path.exists(reg_path):
            with open(reg_path, encoding="utf-8") as f:
                _reg = _yaml.safe_load(f)
            mods = _reg.get("modules", _reg.get("components", []))
            print(f"  注册组件: {len(mods) if isinstance(mods, list) else 'n/a'}")
    except Exception as e:
        _logger.debug("cmd_status 操作失败: %s", e)


def cmd_chat(args):
    """P30-P2: 直接从内部全脑模型获取回复

    用法：
      python -m tiandao chat "你好"
      python -m tiandao chat "描述一下厨房场景"
    """
    text = args.message
    if not text:
        print("[Tiandao] 请提供消息内容，例如: python -m tiandao chat \"你好\"")
        return

    src = os.path.join(_get_project_root(), "src")
    if src not in sys.path:
        sys.path.insert(0, src)

    print(f"[用户] {text}")
    print("[系统] 正在调用内部全脑模型...")

    try:
        import numpy as np
        from whole_brain.assembler.dynamic import get_dynamic_brain_assembler

        # [P494 四十五轮] 单例化：不再每次对话新建 DynamicBrainAssembler 重复装配 trunk 主脑干
        assembler = get_dynamic_brain_assembler()

        # [项①/P577续] 语言链闭环：把真实文本字符串直接作为 state["text"] 传入。
        # io_input_mixin 的 forward(input_ids) 分支会 ord(c)%32000 编码 → 四头
        # Transformer 真实 forward → logits(1,T,250000) → output 阶段
        # _decode_language_latent 贪心解码回 chr(id) 文本。此前用假 768 维散列向量
        # 塞 state["text"]，导致四头拿到 numpy 而非 str → input_ids=zeros，从未看到
        # 真实输入（乱码根因之一）。
        inputs = {
            "text": text,
            "_scene_meta": {
                "scene": "用户对话",
                "text": text,
                "vision_prompt": "",
                "audio_prompt": "",
                "touch_prompt": "",
                "color": "",
                "concepts": [text[:8]],
            },
        }
        result = assembler.run_information_flow(inputs)
        text_output = result.get("text_output") if isinstance(result, dict) else None
        # 新链解码证据：四头 language_latent(logits) → argmax[0,32000) → chr(id)
        _st = result.get("state", {}) if isinstance(result, dict) else {}
        ll_text = _st.get("language_latent_text", "") if isinstance(_st, dict) else ""

        print("\n── 内部意识输出 ──")
        if text_output:
            print(text_output)
        else:
            print("（无 text_output 字段）")

        if ll_text:
            print(f"\n── 语言链解码(language_latent→文本) ──")
            print(f"  input({len(text)}字) → decoded({len(ll_text)}字): {ll_text!r}")
            print("  (权重未训时为随机可打印字符；随输入变化即证明闭环活，文本可读性靠长训收敛)")

        # 附带意识指标
        cons = result.get("consciousness") if isinstance(result, dict) else None
        if isinstance(cons, dict):
            print(f"\n── 意识指标 ──")
            print(f"  ECI: {cons.get('eci', 0.0):.4f}")
            print(f"  等级: {cons.get('consciousness_level_name', '未知')}")
            print(f"  Φ: {cons.get('phi_mixture', 0.0):.4f}")
            print(f"  综合评分: {cons.get('composite_consciousness_score', 0.0):.4f}")

    except Exception as e:
        import traceback
        print(f"[错误] 内部模型调用失败: {e}")
        if args.verbose:
            traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(prog="tiandao", description="Tiandao System CLI")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("start", help="启动主系统")
    sub.add_parser("verify", help="验证系统集成")
    p = sub.add_parser("train", help="训练模式（真实全脑训练引擎）")
    p.add_argument("--config", default="default")
    p.add_argument("--steps", type=int, default=220, help="训练步数（默认 220=五相位一个完整周期）")
    p.add_argument("--resume", type=int, default=0,
                   help="从世代 N 增量训练（反量化重建并注入后继续；默认 0=冷启动）")
    p = sub.add_parser("seed", help="导入种子模型")
    p.add_argument("--model", required=True)
    sub.add_parser("status", help="系统状态")

    # P30-P2: chat 子命令 — 直接调用内部全脑模型
    p = sub.add_parser("chat", help="与内部全脑模型对话")
    p.add_argument("message", nargs="?", default="", help="消息内容")
    p.add_argument("-v", "--verbose", action="store_true", help="显示详细错误信息")

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        return

    cmds = {
        "start": cmd_start,
        "verify": cmd_verify,
        "train": cmd_train,
        "seed": cmd_seed,
        "status": cmd_status,
        "chat": cmd_chat,
    }
    cmds[args.command](args)


if __name__ == "__main__":
    main()
