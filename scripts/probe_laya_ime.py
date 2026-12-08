# -*- coding: utf-8 -*-
"""[P439] Laya 介入输入法实测：加载 LayaDecisionBridge + typed-decisions 决策头
输入"缩写+场景"文本，验证 laya 双系统门控（should_think）能否做输入路由。
"""
import os
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "src" / "common"))

from common.L4_0_engines.training.learning_tree.laya_bridge import LayaDecisionBridge

SNAPSHOT = str(_ROOT / "data" / "models" / "hub" / "laya-typed-decisions")

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def main():
    t0 = time.time()
    print("加载 LayaDecisionBridge（laya-typed-decisions）...")
    bridge = LayaDecisionBridge(
        encoder_path=SNAPSHOT + r"\encoder",
        config={
            "pretrained_act_head_path": SNAPSHOT + r"\model.safetensors",
            "confidence_threshold": 0.7,
        },
    )
    bridge.eval()
    print("加载耗时: %.1fs" % (time.time() - t0))

    cases = [
        "bhys 不好意思 备份预算 场景:办公",
        "buhaoyisi 不好意思 全拼输入",
        "buxihuan 不喜欢 场景:聊天",
        "xswl 笑死我了 缩写 聊天",
        "huiyi 会议 场景:办公",
    ]
    for text in cases:
        t1 = time.time()
        r = bridge.should_think([text])
        dt = (time.time() - t1) * 1000
        act = r["quick_answer"][0]
        print("---")
        print("输入:", text)
        print("  置信度=%.3f need_thinking=%s action=%s 耗时=%.0fms" % (
            r["confidence"], r["need_thinking"], act, dt))

    # 记录一次决策反馈（奖励机制验证）
    bridge.record(["bhys 不好意思 备份预算"], 1, 1.0)
    print("\nreplay_buffer 条数:", len(bridge.replay_buffer))
    print("DONE")


if __name__ == "__main__":
    main()
