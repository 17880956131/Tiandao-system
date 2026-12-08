# -*- coding: utf-8 -*-
"""[P439] 验证 Rime 编译产物：p439.table.bin / reverse.bin 是否包含词条

WeaselDeployer 生成的二进制词典，直接扫描 UTF-8 词条文本。
"""
import os
import re
import struct

BASE = os.path.join(os.environ.get("APPDATA", ""), "Rime", "build")
EXPECT = {
    "不好意思": "全拼 buhaoyisi",
    "备份预算": "双义（bhys 第二候选）",
    "不好意思_alt": "缩写 bhys",
}

for name in ["p439.table.bin", "p439.reverse.bin"]:
    p = BASE + "\\" + name
    with open(p, "rb") as f:
        data = f.read()
    print("=== %s (%d bytes) ===" % (name, len(data)))
    for text, label in EXPECT.items():
        found = text.encode("utf-8") in data
        print("  %-12s %s" % (label, "FOUND" if found else "missing"))

# 列出 table.bin 里所有可读 UTF-8 词条（长度>=6 字节的中文串）
data = open(BASE + r"\p439.table.bin", "rb").read()
cands = set()
for m in re.finditer(rb"[\xe4-\xe9][\x80-\xbf]{2}(?:[\xe4-\xe9][\x80-\xbf]{2})+", data):
    try:
        s = m.group().decode("utf-8")
        if 2 <= len(s) <= 6:
            cands.add(s)
    except Exception as e:
        _logger.debug("模块操作失败: %s", e)
print("\n词条样本:", sorted(cands)[:20])
import logging
_logger = logging.getLogger(__name__)
