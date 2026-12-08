# -*- coding: utf-8 -*-
"""
P294-补2 端到端验证 — 真实 GGUF 种子的「反量化 → 适配 → 注入」

对应问题：data/seeds/ 里 9 个真实 .gguf 种子，第三方语言模型权重到底能不能
真正落进 SelfAssemblingModel（即"第三方权重为何没发挥作用"的实测闭环）。

验证命题:
  A 阶段（真实种子指纹 / GGUF 头部，不加载全量）：
  A1  data/seeds/ 下发现 9 个 .gguf
  A2  6 个语言种子全部被识别为已知架构(qwen/mistral/gemma)，conf>=0.9，need_confirm=False
  A3  3 个 mmproj 视觉投影被正确判为 unknown/need_confirm=True（不应走语言注入）
  A4  每个 GGUF 头部可读：tensor 数 > 0、量化类型存在

  B 阶段（真实端到端反量化注入，选最小语言种子 Qwen2.5-0.5B）：
  B1  从种子提取 specs（d_model / n_layers > 0）
  B2  构建 SelfAssemblingModel 并记录基线参数
  B3  gguf_to_state_dict 真反量化：tensor 数 > 0、dtype=float32、数值有限
  B4  inject_pretrained_weights 报告的 loaded/adapted/mapped 命中 > 0
  B5  注入后确有模型参数被真实覆盖（值发生变化）
  B6  被覆盖参数数值有限（无 NaN/Inf）
  B7  need_confirm 门实测：unknown 架构(mmproj) → loaded_count=0 且给出 skipped_reason

运行: .venv\\Scripts\\python.exe scripts\\verify_gguf_injection_e2e.py
"""
import os
import sys
import glob
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from common.L1_0_definitions.types.self.evolving.types import HardwareProfile  # noqa: E402
from common.L2_0_tools.seeds.arch_fingerprint import (  # noqa: E402
    identify_architecture,
    ArchitectureFingerprint,
)
from common.L2_0_tools.seeds.pretrained_inject import (  # noqa: E402
    gguf_to_state_dict,
    extract_model_spec,
    inject_pretrained_weights,
)
from common.L4_0_engines.modeling.self.assembling.model import (  # noqa: E402
    SelfAssemblingModel,
)

PASS = 0
FAIL = 0
KNOWN_ARCHS = {"qwen", "llama", "mistral", "gemma", "phi", "gpt2"}

SEED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "seeds"))
E2E_SEED = os.path.join(SEED_DIR, "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf")
MMPROJ_SEED = os.path.join(SEED_DIR, "mmproj-Qwen_Qwen3.5-0.8B-f16.gguf")


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name} {detail}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name} {detail}")


def _hw():
    hw = HardwareProfile()
    hw.cpu_cores = 8
    hw.ram_mb = 8192
    hw.gpu_type = "none"
    hw.gpu_mem_mb = 0
    hw.npu_available = False
    hw.camera_available = False
    hw.mic_available = False
    return hw


def _gguf_header(path):
    """仅读 GGUF 头部：tensor 数 + 前若干量化类型（不反量化）。"""
    from gguf import GGUFReader
    reader = GGUFReader(str(path))
    tensors = list(reader.tensors)
    qtypes = sorted({str(t.tensor_type).split(".")[-1] for t in tensors})
    return len(tensors), qtypes


def phase_a(seeds):
    print("\n═══ A 阶段：真实种子指纹与 GGUF 头部 ═══")
    check("A1 发现 9 个 .gguf", len(seeds) == 9, f"(实际 {len(seeds)})")

    lang_ok = 0
    lang_total = 0
    mmproj_unknown = 0
    for s in seeds:
        base = os.path.basename(s)
        is_mmproj = base.lower().startswith("mmproj")
        try:
            fp = identify_architecture(gguf_path=s)
        except Exception as e:
            check(f"A 指纹 {base}", False, f"ERR {type(e).__name__}: {e}")
            continue
        if is_mmproj:
            if fp["arch_family"] == "unknown" and fp["user_confirmation_required"]:
                mmproj_unknown += 1
        else:
            lang_total += 1
            if (fp["arch_family"] in KNOWN_ARCHS and fp["confidence"] >= 0.90
                    and not fp["user_confirmation_required"]):
                lang_ok += 1
        # 头部可读性
        try:
            n_t, qtypes = _gguf_header(s)
            check(f"A4 头部 {base[:38]}",
                  n_t > 0 and len(qtypes) > 0,
                  f"tensors={n_t} quant={qtypes[:3]}")
        except Exception as e:
            check(f"A4 头部 {base[:38]}", False, f"ERR {e}")

    check("A2 语言种子全部识别为已知架构", lang_ok == lang_total and lang_total == 6,
          f"({lang_ok}/{lang_total})")
    check("A3 mmproj 判为 unknown/需确认", mmproj_unknown == 3, f"({mmproj_unknown}/3)")


def phase_b():
    print("\n═══ B 阶段：真实 GGUF 端到端反量化注入 ═══")
    assert os.path.exists(E2E_SEED), f"种子不存在: {E2E_SEED}"
    print(f"  种子: {os.path.basename(E2E_SEED)} "
          f"({os.path.getsize(E2E_SEED)/1e6:.1f} MB)")

    # B1 提取 specs
    spec_raw = extract_model_spec(E2E_SEED, format_hint="gguf")
    fp = identify_architecture(gguf_path=E2E_SEED)
    print(f"  提取 specs: {spec_raw}")
    check("B1 specs 提取 (d_model,n_layers>0)",
          spec_raw.get("d_model", 0) > 0 and spec_raw.get("n_layers", 0) > 0,
          f"d_model={spec_raw.get('d_model')} n_layers={spec_raw.get('n_layers')}")

    model_spec = {
        "attention_type": "standard",
        "arch_family": fp["arch_family"],
        "source": fp["source"],
        "d_model": int(fp["hidden_dim"]),
        "n_heads": int(fp["num_heads"]),
        "num_kv_heads": int(fp["num_kv_heads"]),
        "n_layers": int(fp["num_layers"]),
        "vocab_size": 2048,
        "feed_forward_length": int(fp["hidden_dim"]) * 4,
    }
    print(f"  模型 spec: d_model={model_spec['d_model']} n_heads={model_spec['n_heads']} "
          f"n_layers={model_spec['n_layers']}")

    model = SelfAssemblingModel(hardware=_hw(), task="language_understanding",
                                model_spec=model_spec).to("cpu").eval()

    # B2 基线
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    base_params = sum(p.numel() for p in model.parameters())
    print(f"  模型参数量(基线)={base_params:,}  实际层数={len(model.layers['core_encoder'])}")
    check("B2 模型构建成功", base_params > 0, f"params={base_params:,}")

    # B3 真反量化
    sd, cfg, vocab, quant_fmt, fp2 = gguf_to_state_dict(E2E_SEED, max_tensors=0)
    n_tensors = len(sd)
    n_param = sum(int(np.prod(v.shape)) for v in sd.values()) if sd else 0
    n_f32 = sum(1 for v in sd.values() if np.asarray(v).dtype == np.float32)
    finite = all(np.isfinite(np.asarray(v)).all() for v in list(sd.values())[:200]) if sd else False
    print(f"  反量化: tensors={n_tensors} params={n_param:,} dtype_f32={n_f32}/{n_tensors} "
          f"quant={quant_fmt} vocab={len(vocab)}")
    check("B3 真反量化产出 float32 且有限",
          n_tensors > 0 and n_f32 == n_tensors and finite,
          f"tensors={n_tensors} f32={n_f32} finite={finite}")

    # B4 注入
    rep = inject_pretrained_weights(model, E2E_SEED, format_hint="gguf", max_tensors=0)
    print("  注入报告: " + ", ".join(
        f"{k}={rep.get(k)}" for k in
        ("success", "quant_format", "tensor_count", "mapped_count",
         "loaded_count", "adapted_count", "skipped_reason")
        if k in rep))
    check("B4 注入命中 (loaded/adapted/mapped>0)",
          rep.get("loaded_count", 0) > 0 or rep.get("mapped_count", 0) > 0
          or rep.get("adapted_count", 0) > 0,
          f"loaded={rep.get('loaded_count')} mapped={rep.get('mapped_count')} "
          f"adapted={rep.get('adapted_count')}")

    # B5 参数确实被覆盖
    changed = 0
    changed_names = []
    for n, p in model.named_parameters():
        if n in before and before[n].shape == p.shape:
            if not torch.equal(before[n], p.detach()):
                changed += 1
                if len(changed_names) < 6:
                    changed_names.append(n)
    print(f"  被覆盖参数: {changed} 个；示例: {changed_names}")
    check("B5 注入真实覆盖模型参数", changed > 0, f"changed={changed}")

    # B6 覆盖后数值有限
    bad = 0
    for n, p in model.named_parameters():
        if n in before and before[n].shape == p.shape and not torch.equal(before[n], p.detach()):
            if not torch.isfinite(p.detach()).all():
                bad += 1
    check("B6 覆盖后数值有限(无NaN/Inf)", bad == 0, f"bad={bad}")

    # B7 need_confirm 门实测（unknown 架构 → 跳过注入）
    if os.path.exists(MMPROJ_SEED):
        rep2 = inject_pretrained_weights(model, MMPROJ_SEED, format_hint="gguf")
        skipped = rep2.get("skipped_reason") == "unknown_arch_or_low_confidence"
        check("B7 need_confirm 门拦截 unknown 架构",
              skipped and rep2.get("loaded_count", 0) == 0,
              f"skipped_reason={rep2.get('skipped_reason')} loaded={rep2.get('loaded_count')}")
    else:
        check("B7 need_confirm 门拦截 unknown 架构", False, "mmproj 种子不存在")


def main():
    print("=" * 74)
    print("P294-补2 真实 GGUF 端到端反量化注入验证")
    print("=" * 74)
    seeds = sorted(glob.glob(os.path.join(SEED_DIR, "**", "*.gguf"), recursive=True))
    phase_a(seeds)
    phase_b()
    print("\n" + "=" * 74)
    print(f"结果: PASS={PASS}  FAIL={FAIL}")
    print("=" * 74)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
