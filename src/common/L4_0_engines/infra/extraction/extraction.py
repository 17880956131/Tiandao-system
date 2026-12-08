from common.L1_0_definitions.types.extraction_types import *  # noqa: F401, F403
from common.L3_0_base.base.feature.extraction_base import *  # noqa: F401, F403
from common.L4_0_engines.infra.extraction.hf import *  # noqa: F401, F403
from common.L2_0_tools.training.extraction_other_extractors import *  # noqa: F401, F403
from common.L4_0_engines.infra.extraction.extraction_detector import *  # noqa: F401, F403
from common.L4_0_engines.infra.extraction.extraction_factory import *  # noqa: F401, F403
from common.L4_0_engines.infra.extraction.extraction_manager import *  # noqa: F401, F403

import json
import logging
import os
from common.L4_0_engines.infra.unified.vocabulary.manager import UnifiedVocabularyManager
_logger = logging.getLogger(__name__)


def demo_extraction():
    print("""
╔══════════════════════════════════════════════════════╗
║   🧩 统一预训练模型分离提取处理器 Demo                  ║
║                                                      ║
║   ① Detector: 自动识别模型类型+框架+文件结构              ║
║   ② ExtractorFactory: 插件式提取器分发                   ║
║   ③ IntegrationManager: detect→extract→integrate        ║
╚══════════════════════════════════════════════════════╝
""")

    def section(t):
        return print(f"\n─ {t} ─")

    section("① ModelDetector: 识别四种框架")

    import tempfile
    tmpd = tempfile.mkdtemp(prefix="td_extract_")

    # HF model
    hf_dir = os.path.join(tmpd, "hf_model")
    os.makedirs(hf_dir, exist_ok=True)
    with open(os.path.join(hf_dir, "config.json"), "w") as f:
        json.dump({"hidden_size": 768, "vocab_size": 21128}, f)
    open(os.path.join(hf_dir, "pytorch_model.bin"), "w").close()
    open(os.path.join(hf_dir, "tokenizer.json"), "w").write("{}")

    # LLaMA model
    llama_dir = os.path.join(tmpd, "llama_model")
    os.makedirs(llama_dir, exist_ok=True)
    with open(os.path.join(llama_dir, "params.json"), "w") as f:
        json.dump({"dim": 4096, "n_layers": 32}, f)
    open(os.path.join(llama_dir, "tokenizer.model"), "w").close()
    open(os.path.join(llama_dir, "consolidated.00.pth"), "w").close()

    # PyTorch model
    pt_dir = os.path.join(tmpd, "pt_model")
    os.makedirs(pt_dir, exist_ok=True)
    open(os.path.join(pt_dir, "model.pt"), "w").close()

    # TF model
    tf_dir = os.path.join(tmpd, "tf_model")
    os.makedirs(os.path.join(tf_dir, "variables"), exist_ok=True)
    open(os.path.join(tf_dir, "saved_model.pb"), "w").close()

    detector = ModelDetector()
    for label, path in [("HF", hf_dir), ("LLaMA", llama_dir),
                         ("PyTorch", pt_dir), ("TF", tf_dir)]:
        identity = detector.detect(path)
        print(f"  {label:8s} → {identity.framework.value:15s} "
              f"confidence={identity.confidence:.2f} "
              f"weights={len(identity.weight_paths)} "
              f"vocab={len(identity.vocab_paths)}")

    unknown = detector.detect(os.path.join(tmpd, "empty_dir"))
    print(f"  空目录  → {unknown.framework.value} (confidence={unknown.confidence:.0f})")

    section("② ExtractorFactory: 插件注册+分发")

    factory = ExtractorFactory()
    print(f"  已注册: {factory.supported_frameworks()}")

    # Create HF extractor
    identity_hf = detector.detect(hf_dir)
    extractor = factory.create(identity_hf, hf_dir)
    print(f"  HF extractor: {type(extractor).__name__}")

    # Create LLaMA extractor
    identity_llama = detector.detect(llama_dir)
    extractor_llama = factory.create(identity_llama, llama_dir)
    print(f"  LLaMA extractor: {type(extractor_llama).__name__}")

    # Create fallback for unknown
    identity_unk = ModelIdentity(framework=ModelFramework.UNKNOWN, confidence=0)
    fallback = factory.create_or_fallback(identity_unk, tmpd)
    print(f"  未知fallback: {type(fallback).__name__}")

    section("③ HFExtractor: 实际提取")

    # Setup real HF-compatible directory
    real_hf = os.path.join(tmpd, "real_hf")
    os.makedirs(real_hf)
    with open(os.path.join(real_hf, "config.json"), "w") as f:
        json.dump({
            "hidden_size": 256, "num_hidden_layers": 4,
            "num_attention_heads": 4, "vocab_size": 5000,
            "model_type": "bert",
        }, f)
    with open(os.path.join(real_hf, "tokenizer.json"), "w") as f:
        json.dump({
            "model": {
                "vocab": {"[PAD]": 0, "[UNK]": 1, "hello": 2, "world": 3,
                           "transformer": 4, "attention": 5,
                           "deep": 6, "learning": 7}
            }
        }, f)

    # Create fake .bin weight file
    try:
        import torch
        fake_state = {
            "embeddings.word_embeddings.weight": torch.randn(5000, 256),
            "encoder.layer.0.attention.self.query.weight": torch.randn(256, 256),
            "encoder.layer.0.attention.self.key.weight": torch.randn(256, 256),
        }
        torch.save(fake_state, os.path.join(real_hf, "pytorch_model.bin"))
    except ImportError as e:
        _logger.debug("demo_extraction 执行失败: %s", e)

    id_real = detector.detect(real_hf)
    print(f"  检测: {id_real.framework.value} conf={id_real.confidence:.2f}")

    extr_real = factory.create(id_real, real_hf)
    extract_result = extr_real.extract_all()

    print(f"  提取: success={extract_result.success} "
          f"weights={len(extract_result.weights)} "
          f"vocab={len(extract_result.vocab)} "
          f"config_keys={list(extract_result.params.keys())[:6]}")
    print(f"  errors={extract_result.errors} warnings={extract_result.warnings}")

    section("④ IntegrationManager: 完整链路")

    im = IntegrationManager()
    print(f"  支持框架: {im.get_supported_frameworks()}")

    # Simulate vocabulary manager
    uvm = UnifiedVocabularyManager(max_vocab=10000, embed_dim=128)

    integ_result = im.process_and_integrate(
        real_hf,
        target_arch="language_decoder",
        label="demo_hf_integration",
        auto_promote=True,
        vocab_manager=uvm,
        weight_manager=None,
        model_registry=None)

    print(f"  集成: success={integ_result.success} "
          f"stage={integ_result.stage}")
    print(f"  weights_imported={integ_result.weights_imported} "
          f"vocab_merged={integ_result.vocab_merged}")
    print(f"  errors={integ_result.errors}")

    section("⑤ LLaMA 提取测试")

    id_llama2 = detector.detect(llama_dir)
    extr_llama = factory.create(id_llama2, llama_dir)
    llama_result = extr_llama.extract_all()
    print(f"  LLaMA: success={llama_result.success} "
          f"weights={len(llama_result.weights)} "
          f"vocab={len(llama_result.vocab)}")

    stats = im.get_stats()
    print(f"\n  IntegrationManager 统计: {stats}")
    print(f"  历史: {len(im.get_integration_history())} 条")

    import shutil
    shutil.rmtree(tmpd, ignore_errors=True)

    print("\n✅ 统一提取处理器 Demo 完成")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    demo_extraction()
