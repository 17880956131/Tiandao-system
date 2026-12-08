# -*- coding: utf-8 -*-
"""CNP 阶段0：神经数据流图 IR 构建/序列化 + CAL neuromorphic 后端预留

覆盖：
    1. 配置驱动的全脑 IR 装配（脑区/脉冲编码器/神经原语 + 边）
    2. IR 序列化往返（to_dict/from_dict、save/load）与指纹一致
    3. 原语分类规则
    4. 后端占位 compile() 的静态映射规划
    5. CAL 预留后端注册且不参与 torch 选择（沿用「检测≠可用」不变量）
"""
import os
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "src"))

from common.L4_0_engines.hardware.neuromorphic import (
    NeuralDataflowGraph,
    build_whole_brain_graph,
    classify_primitive,
    get_backend,
)
from common.L4_0_engines.hardware.neuromorphic.neural_graph_ir import (
    NODE_ADAPTIVE_LIF,
    NODE_LIF,
    NODE_LIQUID,
    NODE_SPIKE_ENCODER,
    NODE_SPIKING_MODEL,
    NODE_STDP,
)
from common.L4_0_engines.hardware.compute_abstraction import (
    ComputeAbstractionLayer,
    list_reserved_backends,
)


def test_build_whole_brain_graph_has_nodes_and_edges():
    g = build_whole_brain_graph()
    stats = g.stats()
    assert stats["node_count"] > 0, "应至少装配出脑区节点"
    assert stats["edge_count"] > 0, "应至少装配出连接边"
    assert stats["region_count"] > 0
    assert stats["primitive_count"] > 0, "应识别出神经原语节点"
    kinds = stats["nodes_by_kind"]
    assert kinds.get("region", 0) > 0
    assert kinds.get(NODE_SPIKE_ENCODER, 0) > 0, "应有脉冲编码器节点"


def test_build_whole_brain_graph_validates():
    g = build_whole_brain_graph()
    report = g.validate()
    assert report["ok"] is True, report["errors"]
    assert report["dangling_edges"] == 0, "不应存在悬空边"


def test_build_graph_is_deterministic():
    """同一配置两次构建应得到相同指纹（配置驱动、无随机）。"""
    a = build_whole_brain_graph()
    b = build_whole_brain_graph()
    assert a.fingerprint() == b.fingerprint()


def test_ir_dict_round_trip_preserves_fingerprint():
    g = build_whole_brain_graph()
    cloned = NeuralDataflowGraph.from_dict(g.to_dict())
    assert cloned.fingerprint() == g.fingerprint()
    assert cloned.stats()["node_count"] == g.stats()["node_count"]
    assert cloned.stats()["edge_count"] == g.stats()["edge_count"]


def test_ir_save_load_round_trip(tmp_path):
    g = build_whole_brain_graph()
    path = os.path.join(str(tmp_path), "whole_brain_ir.json")
    assert g.save(path) is True
    loaded = NeuralDataflowGraph.load(path)
    assert loaded is not None
    assert loaded.fingerprint() == g.fingerprint()
    assert NeuralDataflowGraph.load(os.path.join(str(tmp_path), "missing.json")) is None


def test_to_instructions_shape():
    """指令形状须对齐 ArchitectureDecoder：{op, target, sources, params}。"""
    g = build_whole_brain_graph()
    instructions = g.to_instructions()
    assert len(instructions) == g.stats()["node_count"]
    for ins in instructions:
        assert set(ins.keys()) == {"op", "target", "sources", "params"}
        assert isinstance(ins["sources"], list)


def test_classify_primitive_rules():
    assert classify_primitive("BaseLIFNeuron") == NODE_LIF
    assert classify_primitive("AdaptiveLIFNeuron") == NODE_ADAPTIVE_LIF
    assert classify_primitive("VisualSpikeTrain") == NODE_SPIKE_ENCODER
    assert classify_primitive("SpikingCNN") == NODE_SPIKING_MODEL
    assert classify_primitive("STDPLearningRule") == NODE_STDP
    assert classify_primitive("LiquidNeuronPopulationTorch") == NODE_LIQUID
    assert classify_primitive("FourHeadTransformer") is None
    assert classify_primitive("") is None


def test_backend_compile_placeholder_plan():
    g = build_whole_brain_graph()
    backend = get_backend()
    caps = backend.capabilities()
    assert caps["backend"] == "neuromorphic"
    assert caps["implemented"] is False
    plan = backend.compile(g)
    assert plan is not None
    assert plan["graph_id"] == g.graph_id
    assert plan["fingerprint"] == g.fingerprint()
    assert plan["validate_ok"] is True
    assert plan["unsupported_kinds"] == [], "占位后端应支持全部神经原语"
    assert backend.compile(None) is None
    assert backend.run({"anything": 1}) is None


def test_cal_registers_neuromorphic_as_reserved_non_active():
    """预留后端须被注册，且绝不 active（CAL 为 torch 调度层，不变量）。"""
    cal = ComputeAbstractionLayer()
    reserved = {d["backend"]: d for d in cal.list_reserved_backends()}
    assert "neuromorphic" in reserved
    assert reserved["neuromorphic"]["status"] != "active"

    device_names = {d["name"] for d in cal.list_devices()}
    assert "cnp_neuromorphic" in device_names
    for d in cal.list_devices():
        if d["backend"] == "neuromorphic":
            assert d["status"] != "active"

    module_level = {d["backend"] for d in list_reserved_backends()}
    assert "neuromorphic" in module_level


def test_cal_snn_ops_fall_back_to_torch_device():
    """请求脉冲算子不应返回非 torch 设备（回退到 xpu/cpu）。"""
    cal = ComputeAbstractionLayer()
    for op in ("lif_step", "stdp_update", "snn_forward"):
        dev = cal.get_best_device(op)
        assert dev is not None
        assert dev.backend in ("xpu", "cuda", "mps", "cpu")
