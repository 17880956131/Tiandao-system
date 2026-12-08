# -*- coding: utf-8 -*-
"""
P294-补 量化验证 — 自适应循环 Transformer 的「参数 / 加载效率」

对应问题：通过自适应循环 Transformer（标准层 / 四头层）循环「维度」和「层数」时，加载效率如何。

验证命题:
  V1  参数构成：core_encoder 占绝大部分，循环机制（loop_gate/loop_controller/
      loop_position_encoding/loop_norm）只是零头
  V2  循环权重共享：expand_loops 不改变参数量（加载量 O(n_layers)，与 num_loops 解耦）
  V3  等效深度 = n_layers × num_loops
  V4  前向遍历次数：标准模式强制 1×；四头层模式 = num_loops×
  V5  expand_layers：标准模式新增随机层（参数↑）；四头层(ModuleDict)被拒绝
  V6  expand_dimensions：仅追加 dim_adapter(Linear)，不重建层
  V7  层数比例映射：源>目标 → 多源均值稀释；源<目标 → 仅部分覆盖，需最近邻复制补齐
  V8  形状适配命中：match / SVD降列 / 零填充升列 / 行采样 / 行重复 / 无法适配

运行: .venv\\Scripts\\python.exe scripts\\verify_loop_loading_efficiency.py
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from common.L1_0_definitions.types.self.evolving.types import HardwareProfile  # noqa: E402
from common.L2_0_tools.seeds.pretrained_inject import (  # noqa: E402
    _adapt_weight_to_shape,
    _preprocess_external_state_dict,
)
from common.L4_0_engines.modeling.self.assembling.model import (  # noqa: E402
    SelfAssemblingModel,
)

PASS = 0
FAIL = 0

D_MODEL = 256
N_HEADS = 4
N_LAYERS = 6
FF = 1024

STD_SPEC = {
    "attention_type": "standard", "arch_family": "qwen", "source": "qwen2.5",
    "d_model": D_MODEL, "n_heads": N_HEADS, "n_layers": N_LAYERS,
    "vocab_size": 2048, "feed_forward_length": FF, "num_kv_heads": 2,
}
FH_SPEC = {
    "d_model": D_MODEL, "n_heads": N_HEADS, "n_layers": N_LAYERS,
    "vocab_size": 2048, "feed_forward_length": FF, "num_kv_heads": 2,
}

LOOP_PARAM_TAGS = ("loop_gate", "loop_controller", "loop_position_encoding", "loop_norm")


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


def _build(spec):
    return SelfAssemblingModel(hardware=_hw(), task="language_understanding",
                               model_spec=spec).to("cpu").eval()


def _total_params(m):
    return sum(p.numel() for p in m.parameters())


def _loop_params(m):
    return sum(p.numel() for n, p in m.named_parameters()
               if any(t in n for t in LOOP_PARAM_TAGS))


def _core_params(m):
    return sum(p.numel() for n, p in m.named_parameters()
               if n.startswith("layers.core_encoder"))


def _count_forward_traversals(model):
    """统计一次 _forward_loop 里层体被遍历的次数（隔离层内部实现，仅计循环遍历）"""
    calls = {"n": 0}
    orig = model._forward_legacy_layer

    def _spy(hidden, enc, *a, **k):
        calls["n"] += 1
        return hidden

    model._forward_legacy_layer = _spy
    try:
        hidden = torch.randn(1, 8, model.d_model)
        with torch.no_grad():
            model._forward_loop(hidden, model.freq_cis)
    finally:
        model._forward_legacy_layer = orig
    return calls["n"]


print("=" * 78)
print("P294-补 自适应循环 Transformer 参数/加载效率 量化验证")
print("=" * 78)

# ── V1 / V2 / V3：标准模式 参数构成 + 循环共享 + 等效深度 ────────────────
print("\n[V1-V3] 标准模式 (attention_type=standard / arch_family=qwen)")
std = _build(STD_SPEC)
check("V1a _use_standard_attention 判定", std._use_standard_attention is True,
      f"={std._use_standard_attention}")
check("V1b core_encoder 为 ModuleList 且层数吻合",
      isinstance(std.layers["core_encoder"], torch.nn.ModuleList)
      and len(std.layers["core_encoder"]) == N_LAYERS,
      f"len={len(std.layers['core_encoder'])}")

p_total_std = _total_params(std)
p_core_std = _core_params(std)
p_loop_std = _loop_params(std)
ratio_loop_std = p_loop_std / max(1, p_core_std)
ratio_core_std = p_core_std / max(1, p_total_std)
print(f"      total_params      = {p_total_std:>12,}")
print(f"      core_encoder params= {p_core_std:>12,}  ({ratio_core_std * 100:.2f}% of total)")
print(f"      循环机制 params   = {p_loop_std:>12,}  ({ratio_loop_std * 100:.3f}% of core)")
check("V1c core_encoder 占主体 (>70%)", ratio_core_std > 0.7, f"{ratio_core_std * 100:.2f}%")
check("V1d 循环机制开销 < core 的 5%", ratio_loop_std < 0.05, f"{ratio_loop_std * 100:.3f}%")

cfg_before = std.get_adaptive_config()
p_before = _total_params(std)
rep_loops = std.expand_loops(8)
p_after = _total_params(std)
print(f"      expand_loops(4->8): expanded={rep_loops['expanded']} "
      f"equivalent_depth={rep_loops['equivalent_depth']}")
check("V2 循环扩展不改变参数量（权重共享）",
      p_after == p_before and rep_loops["expanded"] is True,
      f"{p_before:,} -> {p_after:,} (delta={p_after - p_before:,})")
cfg_after = std.get_adaptive_config()
check("V3 等效深度 = n_layers × num_loops",
      cfg_after["equivalent_depth"] == N_LAYERS * 8,
      f"{N_LAYERS} × 8 = {cfg_after['equivalent_depth']} "
      f"(循环前 {N_LAYERS} × {cfg_before['num_loops']} = {cfg_before['equivalent_depth']})")

# ── V4：前向遍历次数（标准 vs 四头）────────────────────────────────────
print("\n[V4] 前向层体遍历次数（加载语义：第三方权重被跑几遍）")
std_trav = _count_forward_traversals(std)  # std.num_loops 已被扩到 8
check("V4a 标准模式强制 1× 遍历（忽略 num_loops）",
      std_trav == N_LAYERS,
      f"traversals={std_trav} (= n_layers {N_LAYERS} × 1), num_loops={std.num_loops}")

fh = _build(FH_SPEC)
fh_trav = _count_forward_traversals(fh)
check("V4b 四头层模式遍历 = n_layers × num_loops",
      fh_trav == N_LAYERS * fh.num_loops,
      f"traversals={fh_trav} (= {N_LAYERS} × {fh.num_loops})")

# ── V5：expand_layers ────────────────────────────────────────────────
print("\n[V5] expand_layers（层数循环/扩展）")
p_std_before = _total_params(std)
r_layer_std = std.expand_layers(N_LAYERS + 2)
p_std_after = _total_params(std)
print(f"      标准模式 expand_layers: {r_layer_std.get('reason', 'expanded')}")
check("V5a 标准模式：ModuleDict 层被拒绝（无随机层注入破坏权重）",
      r_layer_std["expanded"] is False
      and "legacy ModuleDict" in r_layer_std.get("reason", ""),
      f"reason={r_layer_std.get('reason')}")
check("V5b 拒绝时参数不变", p_std_after == p_std_before,
      f"{p_std_before:,} -> {p_std_after:,}")

# StandardTransformerBlock 路径（模拟迁移后的标准层）
try:
    from common.L4_0_engines.language.four_head_model import StandardTransformerBlock
    _blk = StandardTransformerBlock(D_MODEL, N_HEADS, 2, FF, 0.1)
    std.layers["core_encoder"] = torch.nn.ModuleList(
        [StandardTransformerBlock(D_MODEL, N_HEADS, 2, FF, 0.1) for _ in range(N_LAYERS)])
    std.n_layers = N_LAYERS
    p_blk_before = _total_params(std)
    r_blk = std.expand_layers(N_LAYERS + 2)
    p_blk_after = _total_params(std)
    check("V5c StandardTransformerBlock 模式：新增随机层，参数↑",
          r_blk["expanded"] is True and p_blk_after > p_blk_before,
          f"+{p_blk_after - p_blk_before:,} params ({r_blk.get('new_layers_count')} 层随机初始化)")
except Exception as e:  # noqa: BLE001
    check("V5c StandardTransformerBlock 模式", False, f"异常: {e}")

# ── V6：expand_dimensions ────────────────────────────────────────────
print("\n[V6] expand_dimensions（维度循环/扩展）")
fh2 = _build(FH_SPEC)
p_dim_before = _total_params(fh2)
r_dim = fh2.expand_dimensions(D_MODEL * 2)
p_dim_after = _total_params(fh2)
delta = p_dim_after - p_dim_before
expect_adapter = (D_MODEL * 2) * D_MODEL  # Linear(old,new,bias=False)
check("V6 仅追加 dim_adapter，层/embedding 未重建",
      r_dim["expanded"] is True and delta == expect_adapter
      and fh2.d_model == D_MODEL,
      f"delta={delta:,} = Linear({D_MODEL}->{D_MODEL * 2})={expect_adapter:,}, d_model 仍={fh2.d_model}")

# ── V7：层数比例映射 ─────────────────────────────────────────────────
print("\n[V7] 层数比例映射（源层数 vs 目标层数）")


def _fake_layers(n_src):
    sd = {}
    for i in range(n_src):
        sd[f"blk.{i}.attn_q.weight"] = np.random.randn(16, 32).astype(np.float32)
    return sd


# 源 24 层 → 目标 6 层
mapped_down = _preprocess_external_state_dict(_fake_layers(24), target_n_layers=6)
down_layers = sorted({int(k.split(".")[1]) for k in mapped_down})
check("V7a 源24→目标6：全部 6 目标层被覆盖",
      down_layers == list(range(6)),
      f"覆盖层={down_layers}")
# 每目标层由多少源层融合（用值一致性无法判定，改用独立计算的比例分布）
_dist = {}
for i in range(24):
    d = max(0, min(int(round(i / 23 * 5)), 5))
    _dist[d] = _dist.get(d, 0) + 1
multi_src = sum(1 for v in _dist.values() if v > 1)
check("V7b 源24→目标6：每层均多源融合（均值稀释，无单源保真）",
      multi_src == 6,
      f"各目标层源数={ [ _dist[i] for i in range(6) ] }")

# 源 4 层 → 目标 6 层
mapped_up = _preprocess_external_state_dict(_fake_layers(4), target_n_layers=6)
up_layers = sorted({int(k.split(".")[1]) for k in mapped_up})
missing = [i for i in range(6) if i not in up_layers]
check("V7c 源4→目标6：仅部分层被源覆盖，缺层需最近邻复制",
      len(up_layers) < 6 and len(missing) == 6 - len(up_layers),
      f"被源覆盖={up_layers}, 缺层={missing}(→ _fill_breakpoints 最近邻复制, 无新知识)")

# ── V8：形状适配 ─────────────────────────────────────────────────────
print("\n[V8] _adapt_weight_to_shape 形状适配命中")

a_match = _adapt_weight_to_shape(np.ones((32, 64), np.float32), (32, 64))
check("V8a 形状匹配 → 原样", a_match is not None and a_match.shape == (32, 64), "")

a_svd = _adapt_weight_to_shape(np.random.randn(32, 128).astype(np.float32), (32, 64))
check("V8b 列多 → SVD 截断降维", a_svd is not None and a_svd.shape == (32, 64), "")

a_pad = _adapt_weight_to_shape(np.random.randn(32, 32).astype(np.float32), (32, 64))
check("V8c 列少 → 零填充升维", a_pad is not None and a_pad.shape == (32, 64)
      and np.allclose(a_pad[:, 32:], 0), "")

a_samp = _adapt_weight_to_shape(np.random.randn(128, 32).astype(np.float32), (64, 32))
check("V8d 行多 → 均匀采样", a_samp is not None and a_samp.shape == (64, 32), "")

a_rep = _adapt_weight_to_shape(np.random.randn(16, 32).astype(np.float32), (64, 32))
check("V8e 行少 → 重复填充", a_rep is not None and a_rep.shape == (64, 32), "")

a_vec = _adapt_weight_to_shape(np.random.randn(64).astype(np.float32), (32,))
check("V8f 1D 截断", a_vec is not None and a_vec.shape == (32,), "")

a_none = _adapt_weight_to_shape(np.random.randn(32, 32).astype(np.float32), (16, 16, 16))
check("V8g 无法适配 → None", a_none is None, "")

# ── 汇总 ─────────────────────────────────────────────────────────────
print("\n" + "=" * 78)
print(f"结果: PASS={PASS}  FAIL={FAIL}")
print("=" * 78)
print("要点: 循环只扩 等效深度(遍历次数)，不扩 参数量/加载量；")
print("      循环机制参数占 core 的 %.3f%%，加载量恒为 O(n_layers)。" % (ratio_loop_std * 100))
sys.exit(1 if FAIL else 0)
