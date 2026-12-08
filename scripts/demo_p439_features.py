# -*- coding: utf-8 -*-
"""[P439] 音意双通输入法功能演示入口（用户可见运行示例）

把 P439 已落地的四条能力在真实代码链路上跑一遍，输出到控制台：
  [A] O6 权重动态探针      —— 权重加载链路实际行为（Qwen GGUF 三段指纹）
  [B] O3/O4 场景拼音       —— 缩写场景消歧 / 多音字定音 / 带调标注
  [C] 路径1 STT 字音规范化  —— 音频引擎 normalize_stt_text（含场景消歧）
  [D] O1 OOV 生成器        —— 液态突触推理期词向量生成（维度/调制）

运行：
  .\.venv\Scripts\python.exe scripts\demo_p439_features.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)  # 兼容 src.common.* 导入（unified_audio_engine 内部使用）

LINE = "=" * 62


def demo_o6_probe():
    print(LINE)
    print("[A] O6 权重动态探针 —— 真实加载链路行为（模型加载时自动执行）")
    from common.L2_0_tools.modeling.weights.unified_weight_loader import (
        UnifiedWeightLoader)
    loader = UnifiedWeightLoader()
    real = os.path.join(
        ROOT, "data/models/gguf/qwen/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf")
    if not os.path.exists(real):
        print("    Qwen GGUF 不存在，跳过（探针仅对登记模型生效）")
        return
    r = loader.verify_weight_probe(real)
    checked = r.get("checked") if isinstance(r.get("checked"), list) else []
    print("    文件:", os.path.basename(real))
    print("    探针结果:", r["status"], "| 校验段:", len(checked), "| 原因:", r.get("reason"))
    print("    加载钩子放行:", loader._verify_or_skip(real))
    print("    => 模型加载时自动执行；探针表当前仅登记此模型（其余模型 unknown 放行，零回归）")


def demo_pinyin():
    print(LINE)
    print("[B] O3/O4 场景拼音 —— 缩写消歧 / 多音字定音 / 带调标注")
    from common.L4_0_engines.language.pinyin import (
        abbreviate_to_full, annotate_tone, resolve_polyphone)
    print("    缩写 bhys [chat]   ->", abbreviate_to_full("bhys", scene="chat"))
    print("    缩写 bhys [office] ->", abbreviate_to_full("bhys", scene="office"))
    print('    多音字"行"[office]  ->', resolve_polyphone("行", scene="office")[0]["tone"])
    print('    多音字"还"[office]  ->', resolve_polyphone("还", scene="office")[0]["tone"])
    print('    带调标注"你好"      ->', [t["tone"] for t in annotate_tone("你好", scene="chat")])


def demo_stt_normalize():
    print(LINE)
    print("[C] 路径1 STT 字音规范化 —— 音频引擎旁路（默认关，开关 stt_pinyin_normalize）")
    from common.L4_0_engines.audio.audio_types import AudioEngineConfig
    from common.L4_0_engines.audio.unified_audio_engine import UnifiedAudioEngine
    import types
    cfg = AudioEngineConfig()
    cfg.stt_scene = "office"
    stub = types.SimpleNamespace(config=cfg)
    result = UnifiedAudioEngine.normalize_stt_text(stub, "这个方案很行，文件还得交")
    if result:
        print("    文本:", result["text"], "| 场景:", result["scene"])
        print("    多音字:", [(p["char"], p["readings"][0]["tone"])
                              for p in result["polyphone"]])
    print("    配置默认:", AudioEngineConfig().stt_pinyin_normalize,
          "(False=零侵入，置 True 后音频交互时自动发出 stt_normalized 事件)")


def demo_oov():
    print(LINE)
    print("[D] O1 OOV 生成器 —— 液态突触推理期词向量生成")
    import torch
    from common.L4_1_models.liquid.oov_generator import LiquidOovGenerator
    gen = LiquidOovGenerator(embed_dim=128)
    seed, ctx = torch.randn(128), torch.randn(128)
    v = gen.generate(seed, ctx)
    if v is None:
        print("    生成器未启用（model_liquid_oov enabled=false），返回 None 回退 UNK")
        return
    rel = (v - seed).norm().item() / seed.norm().item()
    print("    启用:", gen.enabled, "| 输出维度:", tuple(v.shape),
          "| 语境调制相对幅度:", round(rel, 4))
    print("    复现性:", torch.allclose(v, gen.generate(seed, ctx), atol=1e-6))
    print("    => 生成器已注册进认知矩阵装配（BR6 语言区 oov_liquid_generator），矩阵 encode 可消费")


def demo_matrix_consume():
    print(LINE)
    print("[E] 脑区协调 —— P439 功能被认知意识矩阵消费（BR6 语言区装配注册）")
    import torch
    from common.L4_1_models.matrix.core import CognitiveMatrixCore
    from common.L4_0_engines.language.pinyin import PinyinSceneEncoder
    from common.L4_1_models.liquid.oov_generator import LiquidOovGenerator
    core = CognitiveMatrixCore()
    core.register_encoder("pinyin", PinyinSceneEncoder(embed_dim=128), "language")
    core.register_encoder("text", PinyinSceneEncoder(embed_dim=128), "language")
    core.register_encoder("oov_liquid", LiquidOovGenerator(embed_dim=128), "language")
    text = "这个方案很行，文件还得交"
    vo = core.encode(text, encoder_name="pinyin", scene="office")
    vc = core.encode(text, encoder_name="pinyin", scene="chat")
    seed = torch.randn(128)
    voov = core.encode(seed, encoder_name="oov_liquid")
    print("    矩阵 encode('pinyin', office):", tuple(vo.shape), "| 非零:", bool(vo.abs().sum() > 0))
    print("    场景敏感(office≠chat):", bool((vo - vc).abs().sum() > 0))
    print("    矩阵 encode('oov_liquid'):", tuple(voov.shape), "| 非零:", bool(voov.abs().sum() > 0))
    print("    => 装配注册路径：configs/model/cognitive/cognitive_matrix_assembly.yaml language_system 区")


def demo_o1_route():
    print(LINE)
    print("[F] O1 双路分流 —— 热词直查 → OOV 液态生成（词嵌入查询路径，最后一公里）")
    import numpy as np
    from common.L4_0_engines.infra.unified.vocabulary.manager import (
        UnifiedVocabularyManager)
    # 热词直查：词表注册高频词
    m = UnifiedVocabularyManager(max_vocab=200, embed_dim=128, liquid_oov=True)
    m.dynamic_extend("深度学习", np.ones(128, dtype=np.float32) * 0.5)
    hit = m.get_embedding("深度学习")
    print("    ① 热词直查命中:", bool(hit is not None), "| 首分量:", round(float(hit[0]), 4))
    # OOV 生成：未登录词走液态兜底（与 UNK 区分、可复现）
    v1 = m._infer_embedding("量子纠缠场")
    v2 = m._infer_embedding("量子纠缠场")
    unk = m.get_embedding(m.encode("<UNK>"))
    print("    ② OOV 液态生成:", tuple(v1.shape), "| 非零:", bool(np.abs(v1).sum() > 0),
          "| 与UNK区分:", bool(np.abs(v1 - unk).sum() > 0))
    print("    ③ 可复现:", bool(np.abs(v1 - v2).sum() == 0))
    # 默认关零回归
    m0 = UnifiedVocabularyManager(max_vocab=200, embed_dim=128)
    v0 = m0._infer_embedding("量子纠缠场")
    print("    ④ 默认关(liquid_oov=False)零回归:", m0._liquid_oov_gen is None,
          "| 原逻辑输出:", tuple(v0.shape))
    print("    => 接线点：vocabulary/manager.py _infer_embedding → LiquidOovGenerator.resolve")


if __name__ == "__main__":
    print("P439 音意双通输入法落地功能演示（2026-10-01）")
    demo_o6_probe()
    demo_pinyin()
    demo_stt_normalize()
    demo_oov()
    demo_matrix_consume()
    demo_o1_route()
    print(LINE)
    print("全部演示完成")
