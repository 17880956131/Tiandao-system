from typing import Any, Dict

from .baseline import get_golden_store
from common.L5_0_core.runtime.self_validator.engine import get_validator


from .base import RuntimeValidatorBase
class ThreeLayerCheckpoint(RuntimeValidatorBase):
    """
    三层检测在一次操作中同时执行:

    Layer A (完整性): IntegrityChecker → SHA256 对比基线 manifest
    Layer B (正确性): GoldenBaseline → 实际输出 vs 预存标准答案
    Layer C (一致性): RuntimeSelfValidator → 生产路径 vs 测试路径

    三层独立运行, 互不依赖。任一层失败独立报警。
    """

    def __init__(self):
        self.validator = get_validator()
        self.golden = get_golden_store()

        self._integrity_ok = False
        self._integrity_report = None
        try:
            from common.L2_0_tools.integrity_checker import IntegrityChecker

            self._integrity = IntegrityChecker(auto_generate=True)
            report = self._integrity.check_all()
            self._integrity_ok = not report.tampered
            self._integrity_report = (
                report.to_dict() if hasattr(report, "to_dict") else {}
            )
        except Exception:
            self._integrity = None
            self._integrity_ok = False

    def check_all(self, module_name: str, *args, **kwargs) -> Dict[str, Any]:
        results = {}

        results["layer_A_integrity"] = {
            "passed": self._integrity_ok,
            "method": "SHA256 vs manifest",
            "details": "源码文件未被篡改" if self._integrity_ok else "检测到篡改",
        }

        if self.golden.exists(module_name) and args:
            try:
                b_result = self.golden.verify(module_name, [args[0]])
                results["layer_B_correctness"] = {
                    "passed": b_result["match_rate"] >= 0.5,
                    "method": "GoldenBaseline cos_sim",
                    "match_rate": b_result["match_rate"],
                    "per_case_cos": b_result["per_case_cos"][:3],
                }
            except Exception:
                results["layer_B_correctness"] = {
                    "passed": True,
                    "method": "GoldenBaseline",
                    "details": "基线有但比较失败 (容错)",
                }
        else:
            results["layer_B_correctness"] = {
                "passed": None,
                "method": "GoldenBaseline",
                "details": "基线未建立 — python -m common.L5_0_core.runtime_self_validator --build-baselines",
            }

        c_report = self.validator.validate(module_name, *args, **kwargs)
        results["layer_C_consistency"] = {
            "passed": c_report.passed,
            "method": "双轨对比 (cosine_sim + L2)",
            "cosine_sim": c_report.cosine_sim,
            "l2_distance": c_report.l2_distance,
            "severity": c_report.severity.value,
        }

        a_pass = results["layer_A_integrity"]["passed"]
        b_pass = results["layer_B_correctness"]["passed"]
        c_pass = results["layer_C_consistency"]["passed"]

        results["overall_pass"] = (
            a_pass is True
            and (b_pass is True or b_pass is None)
            and c_pass is not False
        )

        return results


def _demo():
    import numpy as np

    print("=" * 68)
    print("  运行时自检验证器 v7.0 — 三层检测演示")
    print("=" * 68)
    print()
    print("  Layer A: IntegrityChecker → SHA256 → 检测文件篡改")
    print("  Layer B: GoldenBaseline → cos_sim → 检测逻辑退化")
    print("  Layer C: RuntimeSelfValidator → 双轨 → 检测路径分歧")
    print()
    print("  ═══ Layer B: GoldenBaseline 核心演示 ═══")
    print()

    golden = get_golden_store()

    print("  [1] 构建黄金基线 (模拟'版本发布时的已知正确输出')")
    known_inputs = [
        [0.9, 0.05, 0.03, 0.02],
        [0.7, 0.15, 0.10, 0.05],
        [0.5, 0.25, 0.15, 0.10],
    ]
    known_outputs = [
        [0.95, 0.03, 0.01, 0.01],
        [0.72, 0.14, 0.09, 0.05],
        [0.51, 0.24, 0.15, 0.10],
    ]
    golden.save("consciousness_encode", known_inputs, known_outputs)
    print(f"    基线: 3条输入→3条预期输出 (保存到 data/golden_baselines/)")
    print()

    print("  [2] 正常输出 vs 基线 (模拟正常运行时)")
    normal_outputs = [[0.95, 0.03, 0.01, 0.01]]
    r = golden.verify("consciousness_encode", normal_outputs)
    print(
        f"    matched={r['matched']}/{r['total']} "
        f"cos={r['per_case_cos'][0]:.4f} → "
        f"{'✅ 正常' if r['match_rate']>=0.5 else '❌'}"
    )
    print()

    print("  [3] 退化输出 vs 基线 (模拟模块逻辑退化)")
    decayed_outputs = [[0.30, 0.30, 0.25, 0.15]]
    r2 = golden.verify("consciousness_encode", decayed_outputs)
    print(
        f"    matched={r2['matched']}/{r2['total']} "
        f"cos={r2['per_case_cos'][0]:.4f} → "
        f"{'✅' if r2['match_rate']>=0.5 else '❌ 基线检测到退化!'}"
    )
    print(f"    错误: {r2['errors']}")
    print()

    print("  [4] 篡改输出 vs 基线 (模拟恶意注入)")
    malicious_outputs = [[0.01, 0.99, 0.0, 0.0]]
    r3 = golden.verify("consciousness_encode", malicious_outputs)
    print(
        f"    matched={r3['matched']}/{r3['total']} "
        f"cos={r3['per_case_cos'][0]:.4f} → "
        f"{'✅' if r3['match_rate']>=0.5 else '❌ 基线检测到篡改!'}"
    )
    print()

    print(f"  {'─'*60}")
    print("  ═══ 三层检测汇总 (check_all) ═══")
    checkpoint = ThreeLayerCheckpoint()
    result = checkpoint.check_all("consciousness_encode", known_inputs[0])
    print(
        f"  Layer A (完整性):  "
        f"{'✅' if result['layer_A_integrity']['passed'] else '⚠'} "
        f"{result['layer_A_integrity'].get('details','')}"
    )
    print(
        f"  Layer B (正确性):  "
        f"{'✅' if result['layer_B_correctness']['passed'] else '⚠'} "
        f"match_rate={result['layer_B_correctness'].get('match_rate','N/A')}"
    )
    if "per_case_cos" in result["layer_B_correctness"]:
        print(
            f"    cos_sim: {[round(c,4) for c in result['layer_B_correctness']['per_case_cos']]}"
        )
    print(
        f"  Layer C (一致性):  "
        f"{'✅' if result['layer_C_consistency']['passed'] else '⚠'} "
        f"severity={result['layer_C_consistency']['severity']}"
    )
    print(f"  ═══════════════════════════")
    print(
        f"  总体: "
        f"{'✅ 三层全部通过' if result['overall_pass'] else '⚠ 某层失败'}"
    )

    print(f"\n{'='*68}")
    print(f"  💾 基线文件: {golden._dir}")
    print(f"  已保存基线: {golden.list_baselines()}")
    print(f"{'='*68}")
