
from __future__ import annotations

from common.L1_0_definitions.types.desktop.browser_state_types import BrowserState
from common.L3_0_base import BaseModule

import hashlib
import json
import logging
import os
import random
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SelfRepairContext:
    retry_count: int = 0
    max_retries: int = 3
    alternate_selectors: List[str] = field(default_factory=list)
    last_error: str = ""
    last_success_at_step: int = 0
    backoff_ms: float = 500.0
    backoff_multiplier: float = 2.0

    def next_backoff(self) -> float:
        delay = self.backoff_ms * (self.backoff_multiplier ** self.retry_count)
        return delay + random.uniform(0, delay * 0.3)


@dataclass
class AntiBlockingConfig:
    min_delay_ms: float = 200.0
    max_delay_ms: float = 800.0
    proxy_url: str = ""
    use_rotation: bool = False
    domain_whitelist: Set[str] = field(default_factory=set)
    domain_blacklist: Set[str] = field(default_factory=set)
    forbidden_paths: Set[str] = field(
        default_factory=lambda: {"/etc", "/tmp", "C:\\Windows", "C:\\System32"},
    )
    user_agents: List[str] = field(default_factory=lambda: [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/125.0.0.0 Safari/537.36",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
    ])

    def random_delay(self) -> float:
        return random.uniform(self.min_delay_ms, self.max_delay_ms)

    def random_ua(self) -> str:
        return random.choice(self.user_agents) if self.user_agents else ""

    def is_domain_allowed(self, url: str) -> bool:
        if not url:
            return True
        from urllib.parse import urlparse
        try:
            domain = urlparse(url).netloc
        except Exception as e:
            logger.warning("is_domain_allowed 执行失败: %s", e)
            return True
        if self.domain_blacklist and domain in self.domain_blacklist:
            return False
        if self.domain_whitelist and domain not in self.domain_whitelist:
            return False
        return True

    def is_path_safe(self, path: str) -> bool:
        if not path:
            return True
        return not any(p in str(path).replace("\\", "/") for p in self.forbidden_paths)


@dataclass
class WebwrightStepResult:
    step: int = 0
    action: str = ""
    code_snippet: str = ""
    result: Any = None
    screenshot_base64: str = ""
    elapsed_ms: float = 0.0
    success: bool = False
    error_message: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "step": self.step, "action": self.action[:100],
            "code": self.code_snippet[:200],
            "success": self.success,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "error": self.error_message[:100],
        }


@dataclass
class WebwrightRunResult:
    task_id: str = ""
    task_description: str = ""
    start_url: str = ""
    steps: List[WebwrightStepResult] = field(default_factory=list)
    final_script: str = ""
    tool_script: str = ""
    total_ms: float = 0.0
    success: bool = False
    structured_output: Dict[str, Any] = field(default_factory=dict)
    screenshots: List[str] = field(default_factory=list)
    logs: List[str] = field(default_factory=list)

    def to_report(self) -> Dict:
        return {
            "task_id": self.task_id,
            "task": self.task_description[:200],
            "start_url": self.start_url,
            "n_steps": len(self.steps),
            "success": self.success,
            "total_ms": round(self.total_ms, 1),
            "average_step_ms": round(
                np.mean([s.elapsed_ms for s in self.steps]) if self.steps else 0, 1,
            ),
            "output": self.structured_output,
            "final_script_lines": len(self.final_script.split("\n")),
        }


class WebwrightActionUnavailableError(RuntimeError):
    """Webwright 动作无法真实执行（依赖缺失/底层失败/实现未接入）。

    L6 诚实纪律: 失败必须显式暴露，禁回退 Mock 假数据伪装真实输出。
    run() 的步骤级 try/except 捕获本异常后记为该步失败并继续
    （L8 容错: 记日志+失败状态，不 crash 主流程）。
    """


_PLAYWRIGHT_SCRIPT_TEMPLATES: Dict[str, str] = {
    "navigate": """
from playwright.sync_api import sync_playwright

def run_navigate(url: str):
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto("{{url}}")
        title = page.title()
        content = page.content()[:2000]
        browser.close()
        return {"title": title, "content_preview": content[:500]}
""",
    "search": """
from playwright.sync_api import sync_playwright

def run_search(search_url: str, query: str):
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(search_url)
        page.fill("input[type='search'], input[name='q'], textarea[name='q']", query)
        page.keyboard.press("Enter")
        page.wait_for_load_state("networkidle", timeout=15000)
        results = page.evaluate(\"\"\"() => {
            return Array.from(document.querySelectorAll(
                'h3, h2, [class*=\"result\"], [class*=\"snippet\"]'
            )).slice(0, 10).map(el => el.innerText);
        }\"\"\")
        browser.close()
        return {"results": results[:10]}
""",
    "extract_structured": """
from playwright.sync_api import sync_playwright
import json

def run_extract(url: str, selectors: list):
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(url)
        page.wait_for_load_state("networkidle", timeout=15000)
        extracted = {}
        for sel in selectors:
            try:
                elements = page.query_selector_all(sel)
                extracted[sel] = [e.inner_text()[:200] for e in elements[:5]]
            except Exception:
                extracted[sel] = []
        browser.close()
        return {"extracted": extracted}
""",
    "form_fill": """
from playwright.sync_api import sync_playwright

def run_form_fill(url: str, fields: dict, submit_selector: str = ""):
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(url)
        for selector, value in fields.items():
            page.fill(selector, value)
        if submit_selector:
            page.click(submit_selector)
        page.wait_for_load_state("networkidle", timeout=10000)
        result_url = page.url
        result_text = page.inner_text("body")[:1000]
        browser.close()
        return {"result_url": result_url, "result_text": result_text[:500]}
""",
    "click_and_extract": """
from playwright.sync_api import sync_playwright

def run_click_extract(url: str, click_selector: str, extract_selector: str):
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(url)
        page.click(click_selector, timeout=5000)
        page.wait_for_load_state("networkidle", timeout=10000)
        text = page.inner_text(extract_selector)[:2000]
        browser.close()
        return {"result": text[:1000]}
""",
}

_WEB_ACTION_TO_TEMPLATE: Dict[str, str] = {
    "goto": "navigate",
    "navigate": "navigate",
    "search": "search",
    "extract": "extract_structured",
    "fill_form": "form_fill",
    "submit_form": "form_fill",
    "click_and_get": "click_and_extract",
    "click": "click_and_extract",
}


class WebwrightBrowserAdapter(BaseModule):

    def __init__(self, anysearch_adapter: Any = None,
                   web_scraper: Any = None,
                   spatialclaw_agent: Any = None,
                   output_dir: str = "data/webwright_outputs",
                   max_steps: int = 10,
                   max_retries: int = 3,
                   playwright_installed: bool = False,
                   anti_blocking: AntiBlockingConfig = None):
        self._anysearch = anysearch_adapter
        self._scraper = web_scraper
        self._spatial_agent = spatialclaw_agent
        self.output_dir = output_dir
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.playwright_installed = playwright_installed
        self._anti_blocking = anti_blocking or AntiBlockingConfig()

        os.makedirs(output_dir, exist_ok=True)

        self._runs: List[WebwrightRunResult] = []
        self._script_cache: Dict[str, str] = {}
        self._tool_library: Dict[str, Dict] = {}
        self._browser_state: BrowserState = BrowserState(
            session_id=hashlib.md5(str(time.time_ns()).encode()).hexdigest()[:12],
        )
        self._repair_ctx: Optional[SelfRepairContext] = None
        self._statistics: Dict[str, Any] = {}

        if self._anysearch is None:
            try:
                from common.L2_0_tools.inference.search.anysearch_adapter import AnySearchAdapter
                self._anysearch = AnySearchAdapter()
            except ImportError as e:
                logger.debug("__init__ 执行失败: %s", e)

    def plan_web_task(self, task_description: str,
                        start_url: str = "") -> Dict[str, Any]:
        actions = self._decompose_task(task_description, start_url)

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
            "estimated_steps": min(self.max_steps, len(actions) * 2 + 2),
        }

    def _decompose_task(self, task: str,
                          start_url: str = "") -> List[Dict[str, Any]]:
        task_lower = task.lower()
        actions: List[Dict[str, Any]] = []

        if start_url or "http" in task_lower:
            url = start_url or "about:blank"
            if "http" in task_lower and not start_url:
                for word in task.split():
                    if word.startswith("http"):
                        url = word
                        break
            actions.append({
                "type": "goto", "desc": f"导航到 {url[:60]}",
                "params": {"url": url},
            })

        if any(kw in task_lower for kw in [
            "search", "搜索", "find", "look up", "query",
        ]):
            actions.append({
                "type": "search", "desc": "搜索",
                "params": {"query": task[:200]},
            })

        if any(kw in task_lower for kw in [
            "extract", "提取", "scrape", "爬取", "list", "列表",
            "collect", "gather", "汇总",
        ]):
            actions.append({
                "type": "extract", "desc": "提取结构化数据",
                "params": {"selectors": ["h1", "h2", "h3", "p", ".result", ".item"]},
            })

        if any(kw in task_lower for kw in [
            "form", "表单", "fill", "填写", "submit", "提交",
            "order", "下单", "book", "预订", "register", "注册",
        ]):
            actions.append({
                "type": "fill_form", "desc": "填写表单",
                "params": {"fields": {}, "submit_selector": "button[type='submit']"},
            })

        if any(kw in task_lower for kw in [
            "click", "点击", "press", "button", "按钮",
        ]):
            actions.append({
                "type": "click_and_get", "desc": "点击并提取",
                "params": {"click_selector": "button", "extract_selector": "body"},
            })

        if not actions:
            actions.append({
                "type": "extract", "desc": "通用信息提取",
                "params": {"selectors": ["h1", "p"]},
            })

        return actions

    def generate_playwright_script(self, actions: List[Dict],
                                     task_id: str = "",
                                     parameterized: bool = False
                                     ) -> str:
        script_parts: List[str] = [
            "#!/usr/bin/env python3",
            "\"\"\"",
            f"Webwright 脚本 — {task_id or 'auto_generated'}",
            "由 Tiandao 天网 WebwrightAdapter 自动生成",
            "\"\"\"",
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
            f'    {actions[0]["desc"] if actions else "Web task"}',
            '    """',
            "    results = {}",
            "    errors = []",
            "",
        ]

        for i, action in enumerate(actions):
            action_type = action["type"]
            template_key = _WEB_ACTION_TO_TEMPLATE.get(action_type, "")
            desc = action.get("desc", action_type)

            script_parts.append(f"    # Step {i+1}: {desc}")

            if self.playwright_installed:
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

    def run(self, task_description: str,
              start_url: str = "",
              task_id: str = "") -> WebwrightRunResult:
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
                step_result = self._execute_web_action(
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

        if self.max_steps > 0 and len(steps) >= self.max_steps:
            steps = steps[:self.max_steps]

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

        self._runs.append(result)

        self._save_artifacts(result)

        return result

    def _execute_web_action(self, action: Dict,
                              step_idx: int,
                              accumulated: Dict) -> Optional[Dict]:
        action_type = action["type"]
        params = action.get("params", {})

        if action_type in ("goto", "navigate"):
            url = params.get("url", "about:blank")
            if self._scraper is None:
                raise WebwrightActionUnavailableError(
                    "navigate unavailable: web_scraper 未配置，无法真实导航")
            try:
                html = self._scraper.scrape_raw(url)
            except Exception as e:
                logger.debug("navigate scrape_raw 失败 url=%s: %s", url[:60], e)
                raise WebwrightActionUnavailableError(
                    f"navigate 失败: scrape_raw 底层错误: {e}") from e
            if not html:
                raise WebwrightActionUnavailableError(
                    f"navigate 失败: scrape_raw 返回空内容 url={url[:60]}")
            return {
                "status": "navigated",
                "url": url,
                "content_length": len(html),
                "content_preview": html[:200],
            }

        if action_type == "search":
            query = params.get("query", "")
            query = query or (list(accumulated.values())[-1] or {}).get("query", "")
            if self._anysearch is None:
                raise WebwrightActionUnavailableError(
                    "search unavailable: anysearch 适配器未配置，无法真实搜索")
            try:
                sr = [] if len(query) >= 500 else self._anysearch.search(query)[:5]
                return {"query": query, "results_count": len(sr), "results": sr[:5]}
            except Exception as e:
                logger.debug("search anysearch 失败 query=%s: %s", query[:60], e)
                raise WebwrightActionUnavailableError(
                    f"search 失败: anysearch 底层错误: {e}") from e

        if action_type == "extract":
            selectors = params.get("selectors", ["p"])
            url = params.get("url", "") or (
                list(accumulated.values())[-1] or {}).get("url", "")
            if not url:
                raise WebwrightActionUnavailableError(
                    "extract 失败: 无可用 url（需先导航获取页面地址）")
            if self._scraper is None:
                raise WebwrightActionUnavailableError(
                    "extract unavailable: web_scraper 未配置，无法真实提取")
            try:
                links = self._scraper.extract_links(url) or []
            except Exception as e:
                logger.debug("extract extract_links 失败 url=%s: %s", url[:60], e)
                raise WebwrightActionUnavailableError(
                    f"extract 失败: extract_links 底层错误: {e}") from e
            return {
                "selectors": selectors,
                "links_found": len(links),
                "items": links[:10],
            }

        if action_type in ("fill_form", "submit_form"):
            raise WebwrightActionUnavailableError(
                "fill_form unavailable: 表单填写/提交真实实现未接入"
                "（L10 显式标记，禁伪造提交结果）")

        if action_type == "click_and_get":
            raise WebwrightActionUnavailableError(
                "click_and_get unavailable: 点击提取真实实现未接入"
                "（L10 显式标记，禁伪造点击结果）")

        raise WebwrightActionUnavailableError(
            f"unavailable: 未知动作类型 {action_type} 无真实实现")

    def craft_reusable_tool(self, task_description: str,
                              tool_name: str = "",
                              start_url: str = "") -> Dict[str, Any]:
        plan = self.plan_web_task(task_description, start_url)
        tool_script = self.generate_playwright_script(
            plan["actions"], task_id=tool_name, parameterized=True,
        )
        tool_hash = hashlib.sha256(tool_script.encode()).hexdigest()[:16]

        self._tool_library[tool_name or tool_hash] = {
            "tool_name": tool_name or f"tool_{tool_hash}",
            "task": task_description[:200],
            "script": tool_script,
            "script_lines": len(tool_script.split("\n")),
            "n_actions": plan["n_actions"],
            "created_at": time.time(),
        }

        # Cache script
        self._script_cache[tool_name or tool_hash] = tool_script

        return {
            "tool_name": tool_name or f"tool_{tool_hash}",
            "script": tool_script,
            "plan": plan,
            "usage": f"python {tool_name}.py --help"
                     if tool_name
                     else f"python {tool_hash}.py --help",
        }

    def run_with_spatial_context(self, task_description: str,
                                   spatial_data: Any = None,
                                   start_url: str = "") -> WebwrightRunResult:
        if self._spatial_agent and spatial_data is not None:
            spatial_result = self._spatial_agent.run()
            if spatial_result and hasattr(spatial_result, "final_answer"):
                task_description = (
                    f"[空间上下文: {spatial_result.final_answer[:200]}] "
                    f"{task_description}"
                )

        return self.run(task_description, start_url)

    def _save_artifacts(self, result: WebwrightRunResult):
        run_dir = os.path.join(self.output_dir, result.task_id)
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

    def get_tool_library(self) -> Dict[str, Any]:
        return {
            "n_tools": len(self._tool_library),
            "tools": {k: {
                "name": v["tool_name"], "task": v["task"][:100],
                "lines": v["script_lines"], "actions": v["n_actions"],
            } for k, v in self._tool_library.items()},
        }

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_runs": len(self._runs),
            "success_rate": (
                sum(1 for r in self._runs if r.success) / max(len(self._runs), 1)
            ),
            "avg_steps_per_run": (
                np.mean([len(r.steps) for r in self._runs])
                if self._runs else 0
            ),
            "n_tools": len(self._tool_library),
            "playwright_installed": self.playwright_installed,
            "has_anysearch": self._anysearch is not None,
            "has_scraper": self._scraper is not None,
            "has_spatial_agent": self._spatial_agent is not None,
            "max_steps": self.max_steps,
        }


__all__ = [
    "WebwrightBrowserAdapter",
    "WebwrightStepResult",
    "WebwrightRunResult",
    "WebwrightActionUnavailableError",
    "_PLAYWRIGHT_SCRIPT_TEMPLATES",
]
