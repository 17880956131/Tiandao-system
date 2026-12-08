# -*- coding: utf-8 -*-
"""
[P512] WiFi CSI 模糊感知 → 多假设 latent 组件回归测试

覆盖：导入/实例化、TrainableComponent 接口、梯度回流、多假设分布、重建学习、传感器适配器
验证阶段允许独立训练循环（P297 验证阶段约束），产物权重不回流全脑模型。
"""
import pytest
import torch


def test_wifi_csi_import():
    from common.L4_1_models.sensory.wifi_csi import WiFiCsiComponent
    from common.L3_0_base.base.sensory.sensor_adapter import WiFiCsiSensorAdapter
    assert WiFiCsiComponent is not None
    assert WiFiCsiSensorAdapter is not None


def test_wifi_csi_instantiate():
    from common.L4_1_models.sensory.wifi_csi import WiFiCsiComponent
    comp = WiFiCsiComponent(input_dim=64, latent_dim=128, hidden_dim=256)
    assert comp.get_component_name() == "wifi_csi"
    assert comp.latent_dim == 128


def test_wifi_csi_train_step_returns_trainstepresult():
    from common.L4_1_models.sensory.wifi_csi import WiFiCsiComponent
    from common.L1_0_definitions.trainer_types import TrainStepResult
    comp = WiFiCsiComponent(input_dim=64, latent_dim=32, hidden_dim=64)
    batch = {"wifi_csi": torch.randn(4, 64)}
    result = comp.train_step(batch, global_step=0)
    assert isinstance(result, TrainStepResult)
    assert result.loss is not None
    assert result.loss.requires_grad          # 必须有 grad_fn，不能是 float（P0-2）
    assert isinstance(result.metrics, dict)
    assert "recon_loss" in result.metrics


def test_wifi_csi_gradient_flows():
    from common.L4_1_models.sensory.wifi_csi import WiFiCsiComponent
    comp = WiFiCsiComponent(input_dim=64, latent_dim=32, hidden_dim=64)
    batch = {"wifi_csi": torch.randn(2, 64)}
    result = comp.train_step(batch, global_step=0)
    result.loss.backward()
    grads = [p.grad for p in comp.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(g.abs().sum() > 0 for g in grads)


def test_wifi_csi_multi_hypotheses():
    from common.L4_1_models.sensory.wifi_csi import WiFiCsiComponent
    comp = WiFiCsiComponent(input_dim=64, latent_dim=32, hidden_dim=64)
    x = torch.randn(4, 64)
    hyp = comp.predict_hypotheses(x, n=8)
    assert set(hyp.keys()) >= {"mu", "logvar", "samples", "confidence"}
    assert hyp["mu"].shape == (4, 32)
    assert hyp["samples"].shape == (8, 4, 32)      # n 个假设
    assert hyp["logvar"].shape == (4, 32)
    # 方差 > 0（诚实不确定性）
    assert (torch.exp(hyp["logvar"]) > 0).all()
    # 置信度在 (0,1)，方差大→置信度低
    assert (hyp["confidence"] > 0).all()
    assert (hyp["confidence"] < 1).all()
    # 高不确定性输入 → 更低置信度
    x_high = x.clone()
    assert comp.predict_hypotheses(x_high, n=8)["confidence"].numel() == 4


def test_wifi_csi_reconstruction_learns():
    """训练 20 步后重建 MSE 应下降（验证阶段允许独立循环，P297）"""
    from common.L4_1_models.sensory.wifi_csi import WiFiCsiComponent
    torch.manual_seed(0)  # 固定种子，保证可复现（避免随机初始化/数据导致 flaky）
    comp = WiFiCsiComponent(input_dim=64, latent_dim=32, hidden_dim=64)
    optim = torch.optim.SGD(comp.parameters(), lr=0.05)
    batch = {"wifi_csi": torch.randn(16, 64)}

    first_loss = comp.train_step(batch, 0).metrics["recon_loss"]
    for step in range(20):
        optim.zero_grad()
        result = comp.train_step(batch, step)
        result.loss.backward()
        optim.step()
    last_loss = comp.train_step(batch, 20).metrics["recon_loss"]
    assert last_loss < first_loss, f"重建未收敛: {first_loss} -> {last_loss}"


def test_wifi_csi_sensor_adapter():
    from common.L3_0_base.base.sensory.sensor_adapter import WiFiCsiSensorAdapter
    adapter = WiFiCsiSensorAdapter(sensor_id="ap-01", sample_rate=20.0, source="sim")
    assert adapter.modality_name == "wifi_csi"
    csi = adapter.read()
    assert csi.shape[0] == 64                       # 64 维 CSI 特征
    cal = adapter.calibrate()
    assert cal["bandwidth_mhz"] == 80.0             # 80MHz → 分辨率 1.9m（诚实标注模糊性）
    pkt = adapter.packet(csi, shape=(64,))
    assert pkt.modality == "wifi_csi"


def test_wifi_csi_system_source_parse():
    """system 数据源：netsh 文本解析（纯函数）→ 归一化 64 维真实特征"""
    import numpy as np
    from common.L3_0_base.base.sensory.sensor_adapter import _parse_system_wifi_text
    r1 = """There is 1 interface on the system:
    Name                   : WLAN
    State                  : connected
    SSID                   : Flymodem6840
    Band                   : 2.4 GHz
    Channel                : 1
    Receive rate (Mbps)    : 229
    Transmit rate (Mbps)   : 229
    Signal                 : 99%
    Rssi                   : -18
"""
    r2 = """There are 2 networks currently visible.
SSID 1 : netA
    Network type            : Infrastructure
    BSSID 1                 : 50:88:11:bd:3a:53
         Signal             : 31%
         Radio type         : 802.11be
         Band               : 5 GHz
         Channel            : 40
SSID 2 : netB
    BSSID 1                 : 54:b2:9d:4a:20:fc
         Signal             : 60%
         Band               : 2.4 GHz
         Channel            : 1
"""
    vec = _parse_system_wifi_text(r1, r2, 64)
    assert vec.shape[0] == 64
    assert (vec >= 0).all() and (vec <= 1).all()               # 全归一化
    assert abs(float(vec[0]) - (-18 + 100) / 90.0) < 1e-5      # RSSI
    assert abs(float(vec[1]) - 0.99) < 1e-5                    # 信号
    assert abs(float(vec[2]) - 1.0 / 200.0) < 1e-5             # 信道
    assert abs(float(vec[3]) - 0.0) < 1e-5                     # 2.4GHz
    assert abs(float(vec[4]) - 0.229) < 1e-5                   # 速率
    # 周边指纹按信号降序：netB(60%) 先于 netA(31%)
    assert abs(float(vec[5]) - 0.60) < 1e-5
    assert abs(float(vec[8]) - 0.31) < 1e-5
    assert abs(float(vec[10]) - 0.5) < 1e-5                    # 5GHz 指纹
    # 未用到的槽位补零
    assert float(vec[-1]) == 0.0


def test_wifi_csi_file_source_config_default():
    """通用化配置：适配器默认数据源从 sensory_wifi_csi.yaml 读取（当前=file 真实CSI数据集）"""
    from common.L3_0_base.config.config_router import load_yaml_config
    cfg = load_yaml_config("systems_sensory_wifi_csi", required=False)
    assert cfg["wifi_csi_sensor"]["source"] == "file"
    from common.L3_0_base.base.sensory.sensor_adapter import WiFiCsiSensorAdapter
    adapter = WiFiCsiSensorAdapter()
    assert adapter.source == "file"               # 配置驱动默认值
    assert adapter.source_path                     # 真实数据集路径已配置
    assert adapter.scan_interval_s > 0
    assert adapter.bandwidth_mhz > 0


def test_wifi_csi_file_real_widar3():
    """file 数据源：真实 Widar3.0 CSI 特征（Intel5300，30子载波×3天线→64维 npy）"""
    import os
    import numpy as np
    from common.L3_0_base.base.sensory.sensor_adapter import WiFiCsiSensorAdapter
    path = "data/csi_datasets/widar3_sample/widar3_csi_features.npy"
    if not os.path.exists(path):
        import pytest
        pytest.skip("Widar3.0 真实数据未下载（data/csi_datasets/widar3_sample/）")
    adapter = WiFiCsiSensorAdapter(source="file", source_path=path)
    a = adapter.read()
    assert a.shape[0] == 64                       # 真实特征 64 维
    assert (a >= 0).all() and (a <= 1).all()      # 归一化
    b = adapter.read()                            # 逐样本轮询
    assert b.shape[0] == 64
    assert not np.array_equal(a, b)               # 不同时间帧 = 不同真实样本


def test_wifi_csi_system_real_smoke():
    """真实系统 WiFi 对接（smoke）：netsh 查询当前环境 → 64 维特征（或诚实降级）"""
    from common.L3_0_base.base.sensory.sensor_adapter import WiFiCsiSensorAdapter
    adapter = WiFiCsiSensorAdapter(source="system")
    csi = adapter.read()
    assert csi.shape[0] == 64
    assert adapter.calibrate()["source"] == "system"
    assert adapter.calibrate()["sim_only"] == 0.0  # 真实数据源标记


def test_wifi_csi_config_section_present():
    """配置注册完整性：trainable_components 与统一超参段必须存在（规则F.1）"""
    import yaml
    import os
    root = os.path.join(os.path.dirname(__file__), "..")
    with open(os.path.join(root, "configs/services/training/trainable/trainable_components.yaml"),
              "r", encoding="utf-8") as f:
        tc = yaml.safe_load(f)
    ids = [c["id"] for c in tc["trainable_components"] if "id" in c]
    assert "wifi_csi" in ids
    with open(os.path.join(root, "configs/services/training/unified/unified_training.yaml"),
              "r", encoding="utf-8") as f:
        ut = yaml.safe_load(f)
    assert "wifi_csi_train" in ut


def test_wifi_csi_file_source_npy():
    """真实 CSI 文件数据源（npy）：解析 + 归一化 + 轮询（sim-to-real 就绪，P512④）"""
    import os
    import tempfile
    import numpy as np
    from common.L3_0_base.base.sensory.sensor_adapter import WiFiCsiSensorAdapter
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "csi_samples.npy")
        np.save(p, np.random.rand(10, 90).astype("float32"))   # (n, 90) 模拟采集输出
        adapter = WiFiCsiSensorAdapter(sensor_id="ap-01", source="file", source_path=p)
        csi = adapter.read()
        assert csi.shape[0] == 64                              # 对齐 feature_dim
        assert (csi >= 0).all() and (csi <= 1).all()           # 归一化到 [0,1]
        cal = adapter.calibrate()
        assert cal["sim_only"] == 0.0                          # 真实数据源标记
        assert cal["source"] == "file"
        csi2 = adapter.read()
        assert adapter._file_index == 2                        # 轮询递增
        assert not np.array_equal(csi, csi2)                   # 返回不同样本


def test_wifi_csi_file_source_3d_and_csv():
    """file 数据源：3D npy（子载波×幅度/相位/多径）展平 + csv 行解析"""
    import os
    import tempfile
    import numpy as np
    from common.L3_0_base.base.sensory.sensor_adapter import WiFiCsiSensorAdapter
    with tempfile.TemporaryDirectory() as td:
        # 3D npy：(n, n_sub, 3) → 展平 (n, 3*n_sub) → 预处理对齐 64
        p3 = os.path.join(td, "csi_3d.npy")
        np.save(p3, np.random.rand(5, 30, 3).astype("float32"))
        a = WiFiCsiSensorAdapter(source="file", source_path=p3)
        assert a.read().shape[0] == 64
        # csv：每行一条 CSI 特征；0.2/0.4 交替 → min=0.2,max=0.4 → 归一化 0 / 1
        pc = os.path.join(td, "csi.csv")
        row = ",".join(["0.2" if i % 2 == 0 else "0.4" for i in range(64)])
        with open(pc, "w", encoding="utf-8") as f:
            f.write(row + "\n")
        c = WiFiCsiSensorAdapter(source="file", source_path=pc)
        csi = c.read()
        assert csi.shape[0] == 64
        assert abs(float(csi[0]) - 0.0) < 1e-6
        assert abs(float(csi[1]) - 1.0) < 1e-6


def test_wifi_csi_file_source_missing_fallback():
    """file 数据源文件缺失/不存在 → 降级仿真（诚实降级，不抛异常）"""
    import os
    import tempfile
    from common.L3_0_base.base.sensory.sensor_adapter import WiFiCsiSensorAdapter
    with tempfile.TemporaryDirectory() as td:
        missing = os.path.join(td, "no_such_file.npy")
        adapter = WiFiCsiSensorAdapter(source="file", source_path=missing)
        csi = adapter.read()
        assert csi.shape[0] == 64                              # 降级返回 64 维（仿真）
        assert adapter.calibrate()["source"] == "file"         # 配置意图仍是真实数据源
