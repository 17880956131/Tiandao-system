# -*- coding: utf-8 -*-
"""反思报告生成 Mixin — Markdown 格式输出"""

import os
import time
from datetime import datetime
from typing import Dict, List

from common.L1_0_definitions.constants.path_constants import REFLECTIONS_DIR


from common.L3_0_base import BaseModule
class ReportingMixin(BaseModule):
    """Markdown 报告生成能力"""

    def reflect_to_markdown(self, error_info: Dict, root_cause: Dict,
                            reflection: Dict, affected_chain: List[str]) -> str:
        """将反思分析路径生成为 Markdown 文档内容"""
        md_lines = []
        md_lines.append("# 反思分析报告")
        md_lines.append(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        md_lines.append("")
        md_lines.append("## 1. 错误信息")
        md_lines.append(f"- **预期结果**: {error_info.get('expected')}")
        md_lines.append(f"- **实际结果**: {error_info.get('actual')}")
        md_lines.append(f"- **错误步骤 ID**: {error_info.get('step')}")
        md_lines.append("")
        md_lines.append("## 2. 执行轨迹回溯")
        md_lines.append("从错误步骤开始,反向追溯依赖链:")
        md_lines.append("```")
        for idx, step_id in enumerate(affected_chain):
            md_lines.append(f"{idx+1}. 步骤 {step_id}")
        md_lines.append("```")
        md_lines.append("")
        md_lines.append("## 3. 根因分析")
        md_lines.append(f"**假设**: {root_cause.get('hypothesis')}")
        md_lines.append(f"**置信度**: {root_cause.get('confidence')}")
        md_lines.append("")
        md_lines.append("## 4. 反思结论与建议")
        md_lines.append(f"**反思内容**: {reflection.get('suggestion')}")
        md_lines.append("")
        md_lines.append("## 5. 附加信息")
        md_lines.append(f"- **反思ID**: {reflection.get('id', 'N/A')}")
        md_lines.append(f"- **时间戳**: {reflection.get('timestamp')}")
        md_lines.append("")
        md_lines.append("---")
        md_lines.append("*此报告由系统自动生成*")
        return "\n".join(md_lines)

    def save_reflection_as_md(self, error_info: Dict, root_cause: Dict,
                              reflection: Dict, affected_chain: List[str],
                              save_dir: str = None) -> str:
        """将反思分析路径保存为 Markdown 文件"""
        if save_dir is None:
            save_dir = str(REFLECTIONS_DIR)
        os.makedirs(save_dir, exist_ok=True)
        filename = f"reflection_{int(time.time())}_{error_info.get('step', 'unknown')}.md"
        filepath = os.path.join(save_dir, filename)
        md_content = self.reflect_to_markdown(error_info, root_cause, reflection, affected_chain)
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(md_content)
        print(f"反思报告已保存: {filepath}")
        return filepath