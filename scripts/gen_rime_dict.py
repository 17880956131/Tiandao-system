# -*- coding: utf-8 -*-
"""[P439] 场景词典 → Rime（小狼毫）词库生成器

把 configs/model/pinyin_scene.yaml 的场景词典转成 Rime 输入方案词库：
  - p439.dict.yaml     全拼编码词库（pinyin 去空格：buhaoyisi 不好意思）
  - p439_abbr.dict.yaml 缩写编码词库（bhys 不好意思 / 备份预算 双义并存）

Rime 侧编码不做音节拆分（词条即码），由本生成器保证码与词一一对应；
场景冲突词（同码异义，如 bhys）多行共存，Rime 按 weight 排序——
动态场景切换需后续 librime 插件（见 P439_Rime系统级输入法接入方案.md）。

用法：python scripts/gen_rime_dict.py
输出：configs/rime/p439.dict.yaml、configs/rime/p439_abbr.dict.yaml
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

OUT_DIR = os.path.join(ROOT, "configs", "rime")

HEADER_FULL = """# p439 词库（自动生成，勿手改 — 源：configs/model/pinyin_scene.yaml）
# 编码 = 词条 pinyin 去空格（全拼直接匹配）或 abbr（缩写快输），同表共存
# 同码异义词（如 bhys→不好意思/备份预算）多行并存，按 weight 排序
---
name: p439
version: "0.1"
sort: by_weight
use_preset_vocabulary: false
columns:
  - text
  - code
  - weight
...
"""

HEADER_ABBR = """# p439 缩写词库（自动生成，勿手改 — 源：configs/model/pinyin_scene.yaml）
# 编码 = 词条 abbr（bhys 等）；同码异义词多行并存，按 weight 排序
---
name: p439_abbr
version: "0.1"
sort: by_weight
use_preset_vocabulary: false
columns:
  - text
  - code
  - weight
...
"""


def main():
    from common.L4_0_engines.language.pinyin import get_scene_dict
    scenes = get_scene_dict().get("scenes") or {}
    merged, abbr_lines = {}, []
    for scene, entries in scenes.items():
        for e in entries:
            text = e.get("text")
            piny = (e.get("pinyin") or "").replace(" ", "").lower()
            abbr = (e.get("abbr") or "").lower()
            weight = int((e.get("score") or 0.5) * 1000)
            if not text or not piny:
                continue
            # 主词典：全拼 + 缩写同表（同 text+code 取最大 weight）
            for code in (piny, abbr):
                if not code:
                    continue
                key = (text, code)
                merged[key] = max(merged.get(key, 0), weight)
            if abbr:
                abbr_lines.append("%s\t%s\t%d" % (text, abbr, weight))
    os.makedirs(OUT_DIR, exist_ok=True)
    full_path = os.path.join(OUT_DIR, "p439.dict.yaml")
    abbr_path = os.path.join(OUT_DIR, "p439_abbr.dict.yaml")
    rows = sorted(merged.items(), key=lambda kv: -kv[1])
    with open(full_path, "w", encoding="utf-8") as f:
        f.write(HEADER_FULL)
        f.write("\n".join("%s\t%s\t%d" % (t, c, w) for (t, c), w in rows))
        f.write("\n")
    with open(abbr_path, "w", encoding="utf-8") as f:
        f.write(HEADER_ABBR)
        f.write("\n".join(sorted(set(abbr_lines), key=lambda x: -int(x.split("\t")[2]))))
        f.write("\n")
    print("主词典（全拼+缩写）: %d 条 → %s" % (len(rows), full_path))
    print("缩写参考表: %d 条 → %s" % (len(set(abbr_lines)), abbr_path))


if __name__ == "__main__":
    main()
