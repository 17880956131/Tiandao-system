"""WebwrightBrowserAdapter 导航相关功能"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import hashlib
import json
import os
import time
from typing import Any, Dict, List

from common.L4_0_engines.desktop.webwright.browser.adapter import (
    WebwrightRunResult,
    WebwrightStepResult,
    _WEB_ACTION_TO_TEMPLATE,
)


class WebwrightBrowserNavigation(BaseModule):
    """导航相关功能"""

    def __init__(self, core: Any):
        self._core = core

    def plan_web_task(self, task_description: str, start_url: str = "") -> Dict[str, Any]:
        """规划网络任务"""
        actions = self._core._decompose_task(task_description, start_url)

        template_deps = set()
        for action in actions:
            tmpl = _WEB_ACTION_TO_TEMPLATE.get(action["type"], "")
            if tmpl:
                template_deps.add(tmpl)

        return {
            "task": task_description[:200],
            "start_url": start_url,
            "actions": actions,
            "n_actions": len(actions),
            "required_templates": list(template_deps),
            "estimated_steps": min(self._core.max_steps, len(actions) * 2 + 2),
        }

    def generate_playwright_script(
        self,
        actions: List[Dict],
        task_id: str = "",
        parameterized: bool = False,
    ) -> str:
        """生成 Playwright 脚本"""
        script_parts: List[str] = [
            "#!/usr/bin/env python3",
            '"""',
            f"Webwright 脚本 — {task_id or 'auto_generated'}",
            "由 Tiandao 天网 WebwrightAdapter 自动生成",
            '"""',
            "",
            "import sys",
            "import json",
            "import argparse",
            "",
            "def main(" + (
                "origin: str = 'LAX', destination: str = 'SFO', "
                "depart_date: str = '2026-06-07', "
                "return_date: str = '2026-06-14'" if parameterized else ""
            ) + "):",
            '    """',
            f'{actions[0]["desc"] if actions else "Web task"}',
            '    """',
            "    results = {}",
            "    errors = []",
            "",
        ]

        for i, action in enumerate(actions):
            action_type = action["type"]
            desc = action.get("desc", action_type)

            script_parts.append(f"    # Step {i+1}: {desc}")

            if self._core.playwright_installed:
                script_parts.extend([
                    f"    try:",
                    f"        result_{i} = run_{action_type}({json.dumps(action.get('params', {}))})",
                    f"        results['step_{i+1}'] = result_{i}",
                    f"    except Exception as e:",
                    f"        errors.append({{'step': {i+1}, 'error': str(e)}})",
                    f"        results['step_{i+1}'] = None",
                    "",
                ])
            else:
                # L6 诚实纪律: playwright 未安装 → 显式 unavailable，禁 Mock 假数据
                script_parts.extend([
                    f"    results['step_{i+1}'] = {{"
                    f"'status': 'unavailable', 'action': '{action_type}', "
                    f"'reason': 'playwright not installed'}}",
                    "",
                ])

        script_parts.extend([
            "    results['errors'] = errors",
            "    results['success'] = len(errors) == 0",
            "    return results",
            "",
        ])

        if parameterized:
            script_parts.extend([
                "if __name__ == '__main__':",
                "    parser = argparse.ArgumentParser(",
                "        description='Reusable Webwright tool',",
                "    )",
                "    parser.add_argument(",
                "        '--origin', default='LAX', help='Origin code',",
                "    )",
                "    parser.add_argument(",
                "        '--destination', default='SFO', help='Destination code',",
                "    )",
                "    parser.add_argument(",
                "        '--depart-date', default='2026-06-07', help='Departure date',",
                "    )",
                "    parser.add_argument(",
                "        '--return-date', default='2026-06-14', help='Return date',",
                "    )",
                "    args = parser.parse_args()",
                "    result = main(",
                "        origin=args.origin,",
                "        destination=args.destination,",
                "        depart_date=args.depart_date,",
                "        return_date=args.return_date,",
                "    )",
                "    print(json.dumps(result, indent=2, ensure_ascii=False))",
            ])
        else:
            script_parts.extend([
                "if __name__ == '__main__':",
                "    result = main()",
                "    print(json.dumps(result, indent=2, ensure_ascii=False))",
            ])

        return "\n".join(script_parts)

    def run(self, task_description: str, start_url: str = "", task_id: str = "") -> WebwrightRunResult:
        """执行网页任务"""
        tid = task_id or hashlib.md5(
            (task_description + str(time.time_ns())).encode(),
        ).hexdigest()[:16]
        t0 = time.time() * 1000

        plan = self.plan_web_task(task_description, start_url)
        actions = plan["actions"]

        steps: List[WebwrightStepResult] = []
        accumulated: Dict[str, Any] = {}
        logs: List[str] = [
            f"[{tid}] 开始: {task_description[:100]}",
            f"[{tid}] 计划: {len(actions)} steps, url={start_url}",
        ]

        for i, action in enumerate(actions):
            step_start = time.time() * 1000
            step_idx = i + 1
            action_type = action["type"]
            desc = action.get("desc", action_type)

            try:
                step_result = self._core._execute_web_action(
                    action, step_idx, accumulated,
                )
                if step_result:
                    accumulated[f"step_{step_idx}"] = step_result
                    logs.append(
                        f"[{tid}] Step {step_idx}: {desc} "
                        f"— {step_result.get('title', step_result.get('status', 'ok'))}"
                    )
                else:
                    logs.append(f"[{tid}] Step {step_idx}: {desc} — 无结果")

                steps.append(WebwrightStepResult(
                    step=step_idx, action=action_type,
                    code_snippet=action.get("code", "")[:200],
                    result=step_result,
                    elapsed_ms=time.time() * 1000 - step_start,
                    success=True,
                ))
            except Exception as e:
                steps.append(WebwrightStepResult(
                    step=step_idx, action=action_type,
                    code_snippet="",
                    elapsed_ms=time.time() * 1000 - step_start,
                    success=False,
                    error_message=str(e),
                ))
                logs.append(f"[{tid}] Step {step_idx}: {desc} — 失败: {e}")

        if self._core.max_steps > 0 and len(steps) >= self._core.max_steps:
            steps = steps[:self._core.max_steps]

        logs.append(f"[{tid}] 完成: {len(steps)} steps, {sum(1 for s in steps if s.success)}/{len(steps)} ok")

        final_script = self.generate_playwright_script(
            actions, task_id=tid, parameterized=False,
        )
        tool_script = self.generate_playwright_script(
            actions, task_id=tid, parameterized=True,
        )

        structured_output = {
            "task": task_description[:200],
            "actions": [a["type"] for a in actions],
            "accumulated_keys": list(accumulated.keys()),
            "n_steps": len(steps),
            "success_count": sum(1 for s in steps if s.success),
        }

        if any("extract" in a["type"] for a in actions):
            extracted = []
            for s in steps:
                if s.result and isinstance(s.result, dict):
                    for k, v in s.result.items():
                        if isinstance(v, (list, str)):
                            extracted.append({k: v if isinstance(v, str) else v[:5]})
            structured_output["extracted"] = extracted[:10]

        result = WebwrightRunResult(
            task_id=tid, task_description=task_description,
            start_url=start_url, steps=steps,
            final_script=final_script, tool_script=tool_script,
            total_ms=time.time() * 1000 - t0,
            success=sum(1 for s in steps if s.success) >= max(1, len(steps) * 0.7),
            structured_output=structured_output,
            logs=logs,
        )

        self._core._runs.append(result)
        self._save_artifacts(result)

        return result

    def _save_artifacts(self, result: WebwrightRunResult):
        """保存运行产物"""
        run_dir = os.path.join(self._core.output_dir, result.task_id)
        os.makedirs(run_dir, exist_ok=True)

        report_path = os.path.join(run_dir, "report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(result.to_report(), f, ensure_ascii=False, indent=2)

        script_path = os.path.join(run_dir, "final_script.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(result.final_script)

        tool_path = os.path.join(run_dir, "tool.py")
        with open(tool_path, "w", encoding="utf-8") as f:
            f.write(result.tool_script)

        log_path = os.path.join(run_dir, "run.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("\n".join(result.logs))

    def craft_reusable_tool(
        self,
        task_description: str,
        tool_name: str = "",
        start_url: str = "",
    ) -> Dict[str, Any]:
        """创建可复用工具"""
        import hashlib as hl

        plan = self.plan_web_task(task_description, start_url)
        tool_script = self.generate_playwright_script(
            plan["actions"], task_id=tool_name, parameterized=True,
        )
        tool_hash = hl.sha256(tool_script.encode()).hexdigest()[:16]

        self._core._tool_library[tool_name or tool_hash] = {
            "tool_name": tool_name or f"tool_{tool_hash}",
            "task": task_description[:200],
            "script": tool_script,
            "script_lines": len(tool_script.split("\n")),
            "n_actions": plan["n_actions"],
            "created_at": time.time(),
        }

        self._core._script_cache[tool_name or tool_hash] = tool_script

        return {
            "tool_name": tool_name or f"tool_{tool_hash}",
            "script": tool_script,
            "plan": plan,
            "usage": f"python {tool_name}.py --help" if tool_name else f"python {tool_hash}.py --help",
        }


__all__ = ["WebwrightBrowserNavigation"]
