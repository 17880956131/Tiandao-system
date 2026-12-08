"""
unified_separated_architecture.py
模型与系统一体，权重/参数/数据全分离
使用 LoadableModule + CognitiveKernel 实现
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import json
import numpy as np
from pathlib import Path
from common.L2_0_tools.importer.dynamic import resolve, inject_locals, init

# [dynamic] from .cognitive_kernel import CognitiveKernel
inject_locals(globals(), "core.cognitive_kernel", "CognitiveKernel")


class CognitiveSystem(BaseModule):
    """
    统一的认知系统
    模型与系统一体，权重/参数/数据全分离
    """

    def __init__(self, storage_path: str = "./data"):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)

        self.kernel = CognitiveKernel(storage_path)
        self.version = self.kernel.params.get('version', '1.0.0')

        print("=" * 60)
        print("🧠 认知系统启动")
        print(f"   版本: {self.version}")
        print(f"   存储路径: {storage_path}")
        print("=" * 60)

    def process(self, observation: np.ndarray) -> dict:
        """处理观察"""
        action, explanation = self.kernel.forward(observation)
        return {
            'action': action,
            'explanation': explanation,
            'state': self.kernel.export_state()
        }

    def learn(self, reward: float, feedback: dict = None):
        """从反馈学习"""
        self.kernel.learn(reward, feedback or {})

    def set_target(self, concept: str, sample: np.ndarray = None):
        """设置目标（用于两端对齐）"""
        self.kernel.set_target(concept, sample)

    def update_execution(self, canvas_state: np.ndarray):
        """更新执行状态"""
        self.kernel.update_execution(canvas_state)

    def get_gap(self) -> float:
        """获取目标与执行的差距"""
        return self.kernel.compute_gap()

    def align_two_ends(self) -> bool:
        """
        执行两端对齐
        目标向执行靠近，执行向目标靠近
        """
        gap = self.kernel.compute_gap()
        if gap < self.kernel.params.get('two_ends_alignment', {}).get('gap_threshold', 0.05):
            return True

        target = self.kernel.weights.get('target_state')
        execution = self.kernel.weights.get('execution_state')

        if target is not None and execution is not None:
            gap_vector = execution - target
            self.kernel.adjust_target(gap_vector, self.kernel.weights.get('cognitive_state'))

        return False

    def save_snapshot(self, name: str = None) -> str:
        """保存快照"""
        name = name or f"snapshot_{int(self.kernel.state.step_count)}"
        snapshot_dir = self.storage_path / "snapshots" / name
        snapshot_dir.mkdir(parents=True, exist_ok=True)

        snapshot_data = {
            'weights': {},
            'params': {'cognitive_config': self.kernel.params},
            'data': {'knowledge_base': self.kernel.knowledge}
        }

        weights_dir = snapshot_dir / "weights"
        weights_dir.mkdir(exist_ok=True)
        for w_name, w_data in self.kernel.weights.items():
            if isinstance(w_data, np.ndarray):
                w_file = weights_dir / f"{w_name}.npy"
                np.save(w_file, w_data)
                snapshot_data['weights'][w_name] = {
                    'path': str(w_file),
                    'shape': list(w_data.shape)
                }

        params_dir = snapshot_dir / "params"
        params_dir.mkdir(exist_ok=True)
        with open(params_dir / "cognitive_config.json", 'w', encoding='utf-8') as f:
            json.dump(self.kernel.params, f, indent=2, ensure_ascii=False)

        data_dir = snapshot_dir / "data"
        data_dir.mkdir(exist_ok=True)
        with open(data_dir / "knowledge_base.json", 'w', encoding='utf-8') as f:
            json.dump(self.kernel.knowledge, f, indent=2, ensure_ascii=False)

        with open(snapshot_dir / "info.json", 'w', encoding='utf-8') as f:
            json.dump(snapshot_data, f, indent=2, ensure_ascii=False)

        print(f"📸 快照已保存: {name}")
        return name

    def load_snapshot(self, name: str):
        """加载快照"""
        snapshot_dir = self.storage_path / "snapshots" / name
        if not snapshot_dir.exists():
            print(f"⚠️ 快照不存在: {name}")
            return False

        weights_dir = snapshot_dir / "weights"
        if weights_dir.exists():
            for w_file in weights_dir.glob("*.npy"):
                w_name = w_file.stem
                self.kernel.weights[w_name] = np.load(w_file, allow_pickle=True)
                np.save(self.storage_path / "weights" / f"{w_name}.npy", self.kernel.weights[w_name])

        params_file = snapshot_dir / "params" / "cognitive_config.json"
        if params_file.exists():
            with open(params_file, 'r', encoding='utf-8') as f:
                self.kernel.params = json.load(f)

        knowledge_file = snapshot_dir / "data" / "knowledge_base.json"
        if knowledge_file.exists():
            with open(knowledge_file, 'r', encoding='utf-8') as f:
                self.kernel.knowledge = json.load(f)

        print(f"📀 快照已加载: {name}")
        return True

    def list_snapshots(self) -> list:
        """列出所有快照"""
        snapshots = []
        snapshots_dir = self.storage_path / "snapshots"
        if not snapshots_dir.exists():
            return snapshots

        for snapshot_dir in snapshots_dir.iterdir():
            if snapshot_dir.is_dir():
                info_file = snapshot_dir / "info.json"
                if info_file.exists():
                    with open(info_file, 'r', encoding='utf-8') as f:
                        info = json.load(f)
                        snapshots.append(info)
        return sorted(snapshots, key=lambda x: x.get('timestamp', 0), reverse=True)

    def get_system_info(self) -> dict:
        """获取系统信息"""
        return {
            'version': self.version,
            'kernel_state': self.kernel.export_state(),
            'knowledge_count': len(self.kernel.knowledge)
        }


def demo_separated_architecture():
    """演示分离架构"""
    print("=" * 70)
    print("🧠 认知系统 - 模型与系统一体，权重/参数/数据全分离")
    print("=" * 70)

    print("\n1️⃣ 创建认知系统")
    system = CognitiveSystem(storage_path="data/demo_snapshots")

    print("\n2️⃣ 处理观察")
    observation = np.random.randn(256)
    result = system.process(observation)
    print(f"动作: {result['action']}")
    print(f"认知范数: {result['state']['cognitive_norm']:.4f}")

    print("\n3️⃣ 学习")
    system.learn(reward=1.0, feedback={'new_concept': '苹果', 'timestamp': 0})

    print("\n4️⃣ 设置目标")
    system.set_target("苹果")
    print(f"目标与执行差距: {system.get_gap():.4f}")

    print("\n5️⃣ 执行两端对齐")
    for i in range(5):
        system.update_execution(np.random.randn(256) * 0.5)
        converged = system.align_two_ends()
        print(f"  步骤 {i + 1}: 差距={system.get_gap():.4f}, 收敛={converged}")
        if converged:
            break

    print("\n6️⃣ 保存快照")
    system.save_snapshot("demo_snapshot")

    print("\n7️⃣ 系统信息")
    info = system.get_system_info()
    print(f"版本: {info['version']}")
    print(f"权重数量: {len(info['kernel_state']['weights_info'])}")
    print(f"知识条目: {info['knowledge_count']}")

    print("\n" + "=" * 70)
    print("✅ 演示完成！")
    print("=" * 70)


if __name__ == "__main__":
    demo_separated_architecture()
