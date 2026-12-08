# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
r"""天道公开API知识库 — 从 public-apis README.md 解析→校验→存活检测→训练数据

public-apis (GitHub 320K+ stars) — 全球最大的公开API目录
数据格式: Markdown 5列表格 → ### Category → |Name|Desc|Auth|HTTPS|CORS|

本模块完整管线:
  1. 解析 README.md → 提取所有 API 条目 (名称/描述/Auth/HTTPS/CORS/URL)
  2. 格式校验 → 5列完整性 + 字母序 + Auth合法值 + 链接语法
  3. HTTP存活检测 → 请求测试 (Cloudflare识别/SSL/超时处理)
  4. JSON导出 → data/api_registry.json (结构化, 可被训练管线消费)
  5. 知识库工具 → API搜索/分类浏览/存活过滤 → Agent可调用

产生的价值:
  - ~1500个真实API → 知识图谱外部数据源
  - 格式校验 → 数据质量保证
  - HTTP存活检测 → 运行时可用性 (避免Agent调用死链)
  - 分类索引 → Agent按领域精准检索
"""

import os, re, sys, time, json, random, threading, itertools
import concurrent.futures
from collections import Counter, defaultdict, deque
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

# ── HTTP 请求 (无外部依赖的 urllib 方案) ──
try:
    import requests as _requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

try:
    import urllib.request
    import urllib.error
    import ssl
    HAS_URLLIB = True
except ImportError:
    HAS_URLLIB = False

from common.L1_0_definitions.constants.path_constants import resolve as _resolve
from common.L5_2_services.api.integration._types import APIEntry


import logging
_logger = logging.getLogger(__name__)
class AuthType(BaseModule):
    VALID = {'apiKey', 'OAuth', 'X-Mashape-Key', 'User-Agent', 'No', 'X-RapidAPI-Key'}


from common.L5_2_services.api_registry.utils.parser import APIMarkdownParser  # [P1-cleanup] 去重: 从 canonical 位置导入


from common.L5_2_services.api_registry.utils.parser import APIFormatValidator  # [P1-cleanup] 去重: 从 canonical 位置导入


# ═══════════════════════════════════════════════════════
# 3. HTTP 存活检测 — 移植自 scripts/validate/links.py
# ═══════════════════════════════════════════════════════
class URLChecker(BaseModule):
    """public-apis HTTP存活检测 — 真实请求验证 (urllib + requests双后端)

    移植自 scripts/validate/links.py:
      - Fake User-Agent 绕过 WAF
      - Cloudflare 保护识别 (403+cloudflare → 跳过, 非死链)
      - SSL/连接/超时错误分类
      - 跳过已知有WAF的站点 (github/spotify/google)
    """

    USER_AGENTS = [
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15',
        'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36',
    ]

    SKIP_HOSTS = {
        'github.com', 'spotify.com', 'google.com', 'googleapis.com',
        'instagram.com', 'facebook.com', 'linkedin.com', 'twitter.com',
        'x.com', 'tiktok.com', 'youtube.com', 'reddit.com',
        'api.yelp.com', 'netflix.com', 'whatsapp.com',
    }

    CLOUDFLARE_FLAGS = [
        'cloudflare', 'Cloudflare', 'Security check',
        'Checking your browser', 'cf-spinner',
        'Ray ID:', '_cf_chl',
    ]

    def __init__(self, timeout_s: float = 10.0, max_workers: int = 5,
                 sample_size: int = 0):
        self._timeout = timeout_s
        self._max_workers = max_workers
        self._sample_size = sample_size  # 0=全部检测
        self._checked = 0
        self._alive = 0
        self._dead = 0
        self._skipped = 0

    def check_batch(self, entries: List[APIEntry]) -> List[APIEntry]:
        """批量检测 — 并发HTTP请求

        Returns: entries 原地更新了 url_alive/url_status_code/url_error/url_latency_ms
        """
        to_check = entries
        if self._sample_size > 0 and len(to_check) > self._sample_size:
            rng = random.Random(42)
            to_check = rng.sample(to_check, self._sample_size)

        with concurrent.futures.ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {executor.submit(self._check_one, e): e for e in to_check}
            for future in concurrent.futures.as_completed(futures):
                try:
                    future.result(timeout=self._timeout + 5)
                except Exception as e:
                    _logger.debug("check_batch 操作失败: %s", e)

        return entries

    def _check_one(self, entry: APIEntry):
        """检测单个URL (移植自 check_if_link_is_working)"""
        self._checked += 1
        url = entry.url

        # 跳过已知WAF站点
        host = self._get_host(url)
        if any(skip in host for skip in self.SKIP_HOSTS):
            entry.url_alive = None
            entry.url_error = "SKIPPED: known WAF host"
            self._skipped += 1
            return

        t0 = time.time()

        if HAS_REQUESTS:
            result = self._check_requests(url)
        elif HAS_URLLIB:
            result = self._check_urllib(url)
        else:
            entry.url_alive = None
            entry.url_error = "SKIPPED: no HTTP library"
            self._skipped += 1
            return

        entry.url_latency_ms = (time.time() - t0) * 1000
        entry.url_alive = result[0]
        entry.url_status_code = result[1]
        entry.url_error = result[2]

        if entry.url_alive:
            self._alive += 1
        else:
            self._dead += 1

    def _check_requests(self, url: str) -> Tuple[Optional[bool], Optional[int], str]:
        try:
            resp = _requests.get(url, timeout=self._timeout, headers={
                'User-Agent': random.choice(self.USER_AGENTS),
            }, allow_redirects=True)

            code = resp.status_code
            if code >= 400:
                # Cloudflare 保护 → 不是死链
                if self._is_cloudflare(code, resp):
                    return (True, code, "")  # Cloudflare保护 = 活
                return (False, code, f"HTTP {code}")
            return (True, code, "")

        except _requests.exceptions.SSLError as e:
            return (None, None, f"SSL: {str(e)[:60]}")
        except _requests.exceptions.ConnectionError as e:
            return (False, None, f"Connection: {str(e)[:60]}")
        except _requests.exceptions.Timeout:
            return (False, None, "Timeout")
        except _requests.exceptions.TooManyRedirects:
            return (False, None, "TooManyRedirects")
        except Exception as e:
            return (None, None, f"Error: {str(e)[:60]}")

    def _check_urllib(self, url: str) -> Tuple[Optional[bool], Optional[int], str]:
        try:
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE

            req = urllib.request.Request(url, headers={
                'User-Agent': random.choice(self.USER_AGENTS),
            })
            resp = urllib.request.urlopen(req, timeout=self._timeout, context=ctx)
            code = resp.getcode()
            return (code < 400, code, "")

        except urllib.error.HTTPError as e:
            return (False, e.code, f"HTTP {e.code}")
        except urllib.error.URLError as e:
            return (False, None, f"URL: {str(e.reason)[:60]}")
        except Exception as e:
            return (None, None, f"Error: {str(e)[:60]}")

    def _is_cloudflare(self, code: int, resp) -> bool:
        if code not in (403, 503):
            return False
        server = resp.headers.get('Server', '')
        if 'cloudflare' in server.lower():
            text = resp.text[:500]
            return any(flag in text for flag in self.CLOUDFLARE_FLAGS)
        return False

    @staticmethod
    def _get_host(url: str) -> str:
        host = url.split('://', 1)[-1] if '://' in url else url
        return host.split('/')[0].split('?')[0].split('#')[0]

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "checked": self._checked,
            "alive": self._alive,
            "dead": self._dead,
            "skipped": self._skipped,
        }


from common.L5_2_services.api_registry.knowledge.knowledge import APIKnowledgeBase  # [P1-cleanup] 去重: 从 canonical 位置导入


# ═══════════════════════════════════════════════════════
# 5. 完整管线 — 解析→校验→检测→导出→索引
# ═══════════════════════════════════════════════════════
class APIKnowledgePipeline(BaseModule):
    """public-apis 完整数据管线 — 一步到位

    流程:
      1. 解析 README.md → structured entries
      2. 格式校验 → 标记无效条目
      3. HTTP存活检测 → url_alive/status/latency
      4. 导出 JSON → data/api_registry.json
      5. 构建索引 → Agent可查询
    """

    def __init__(self, readme_path: str = None):
        self._readme_path = readme_path or self._find_readme()
        self.parser = APIMarkdownParser()
        self.validator = APIFormatValidator()
        self.checker = URLChecker(timeout_s=8.0, max_workers=5)
        self.kb = APIKnowledgeBase()
        self._results: Dict[str, Any] = {}

    @staticmethod
    def _find_readme() -> str:
        """查找 public-apis README — 本地缓存 > GitHub下载"""
        # 1. 本地缓存
        current = os.path.abspath(__file__)
        for _ in range(6):
            current = os.path.dirname(current)
            local = os.path.join(current, "data", "public_apis_readme.md")
            if os.path.exists(local) and os.path.getsize(local) > 10000:
                return local
            svc = os.path.join(current, "services", "third_party", "public-apis-master", "README.md")
            if os.path.exists(svc) and os.path.getsize(svc) > 10000:
                return svc

        # 2. GitHub下载
        return APIKnowledgePipeline._download_readme(current)

    @staticmethod
    def _download_readme(project_root: str) -> str:
        """从 GitHub 下载 public-apis README.md 并缓存"""
        import urllib.request as _ur
        url = "https://raw.githubusercontent.com/public-apis/public-apis/master/README.md"
        cache_dir = _resolve("data_public_apis_readme")
        cache = str(cache_dir)
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        try:
            with _ur.urlopen(url, timeout=30) as resp:
                data = resp.read().decode('utf-8')
            with open(cache, 'w', encoding='utf-8') as f:
                f.write(data)
            return cache
        except Exception as e:
            _logger.debug("_download_readme 操作失败: %s", e)
        return ""

    def run(self, sample_size: int = 50) -> Dict[str, Any]:
        """运行完整管线

        Args:
            sample_size: HTTP检测采样数 (0=全部, 建议50-200)

        Returns: 管线统计
        """
        t0 = time.time()

        # Phase 1: 解析
        print(f"[1/4] 解析 README.md: {self._readme_path}")
        entries = self.parser.parse_file(self._readme_path)
        all_entries = self.parser.get_all_entries()
        print(f"  → {self.parser.stats['categories']} 分类, {len(all_entries)} 条目, "
              f"{self.parser.stats['errors']} 解析错误")

        # Phase 2: 校验
        print(f"[2/4] 格式校验...")
        errs = self.validator.validate(entries)
        print(f"  → {len(errs)} 格式问题 (显示前5个)")
        for e in errs[:5]:
            print(f"    - {e}")

        # Phase 3: HTTP存活检测
        print(f"[3/4] HTTP存活检测 (采样 {sample_size} 个)...")
        if sample_size > 0:
            self.checker._sample_size = sample_size
        self.checker.check_batch(all_entries)
        cs = self.checker.stats
        print(f"  → 已检测={cs['checked']}, 存活={cs['alive']}, 失效={cs['dead']}, 跳过={cs['skipped']}")

        # Phase 4: 构建知识库 + 导出
        print(f"[4/4] 构建知识库索引...")
        self.kb = APIKnowledgeBase(entries)
        alive = [e for e in all_entries if e.url_alive]
        print(f"  → 索引 {len(all_entries)} 条目, {len(alive)} 已验证存活")

        # 导出JSON
        output_dir = self._get_output_dir()
        json_path = os.path.join(output_dir, "api_registry.json")
        self.kb.save_json(json_path)
        print(f"  → JSON 已导出: {json_path}")

        self._results = {
            "total_entries": len(all_entries),
            "categories": len(entries),
            "parse_errors": len(self.parser.errors),
            "format_issues": len(errs),
            "checker": cs,
            "kb_stats": self.kb.stats,
            "json_path": json_path,
            "duration_s": round(time.time() - t0, 1),
        }
        return self._results

    def _get_output_dir(self) -> str:
        """获取输出目录"""
        api_reg = _resolve("data_api_registry")
        return str(api_reg.parent)

    @property
    def stats(self) -> Dict[str, Any]:
        return self._results


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_default_pipeline: Optional[APIKnowledgePipeline] = None
_default_kb: Optional[APIKnowledgeBase] = None


def get_api_kb() -> APIKnowledgeBase:
    """获取API知识库 (惰性加载JSON缓存)"""
    global _default_kb
    if _default_kb is None:
        _default_kb = APIKnowledgeBase()
        json_path = _find_registry_json()
        if os.path.exists(json_path):
            _default_kb.load_json(json_path)
        else:
            # 回退: 直接解析README
            pipeline = APIKnowledgePipeline()
            entries = pipeline.parser.parse_file(pipeline._readme_path)
            _default_kb = APIKnowledgeBase(entries)
    return _default_kb


def _find_registry_json() -> str:
    from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
    return str(PROJECT_ROOT / "data" / "external" / "api_registry.json")


# ═══════════════════════════════════════════════════════
# 自检
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 65)
    print("  天道公开API知识库 — public-apis 数据管线")
    print("=" * 65)

    # 管线
    pipeline = APIKnowledgePipeline()

    # 1. 解析
    entries = pipeline.parser.parse_file(pipeline._readme_path)
    all_e = pipeline.parser.get_all_entries()
    print(f"\n1. Parse:           {pipeline.parser.stats['categories']} categories, "
          f"{len(all_e)} entries, {len(pipeline.parser.errors)} errors")

    # 2. 打印前5个分类
    cats = list(entries.keys())[:5]
    print(f"2. Categories:      {cats}")
    for cat in cats[:3]:
        print(f"3. [{cat}]:         {[e.name for e in entries[cat][:3]]}...")

    # 3. 格式校验
    errs = pipeline.validator.validate(entries)
    print(f"\n4. Validate:        {len(errs)} format issues (of {len(all_e)} entries)")

    # 4. HTTP 存活检测 (采样20个)
    pipeline.checker._sample_size = 20
    pipeline.checker.check_batch(all_e)
    cs = pipeline.checker.stats
    print(f"5. HTTP Check:      checked={cs['checked']}, alive={cs['alive']}, "
          f"dead={cs['dead']}, skipped={cs['skipped']}")

    # 打印几个存活/失效的例子
    alive_ex = [e for e in all_e if e.url_alive][:3]
    dead_ex = [e for e in all_e if e.url_alive is False][:3]
    print(f"6. Alive examples:  {[(e.name, e.url_latency_ms) for e in alive_ex]}")
    print(f"7. Dead examples:   {[(e.name, e.url_error) for e in dead_ex]}")

    # 5. 知识库
    kb = APIKnowledgeBase(entries)
    # search
    results = kb.search("weather", top_k=5)
    print(f"\n8. Search 'weather': {[e.name for e in results]}")

    results2 = kb.search("cat facts", top_k=5, alive_only=True)
    print(f"9. Search 'cat':     {[e.name for e in results2]}")

    # categories
    print(f"10. Categories:      {len(kb.get_categories())} total")

    # stats
    ks = kb.stats
    print(f"11. KB Stats:        total={ks['total_entries']}, "
          f"alive_ratio={ks['aliive_ratio']}")
    print(f"12. TopCategories:   {ks['top_categories'][:5]}")
    print(f"13. AuthDist:         {ks['auth_distribution']}")

    # 6. 导出JSON
    print(f"\n14. Export JSON...")
    json_path = str(_resolve("data_api_registry"))
    kb.save_json(json_path)
    file_size = os.path.getsize(json_path) if os.path.exists(json_path) else 0
    print(f"15. JSON saved:      {json_path} ({file_size / 1024:.1f} KB)")

    # 7. 从JSON加载
    kb2 = APIKnowledgeBase()
    kb2.load_json(json_path)
    print(f"\n16. Reload from JSON: {kb2.stats['total_entries']} entries")
    assert kb2.stats['total_entries'] == kb.stats['total_entries']

    print(f"\n17. Pipeline complete: {len(all_e)} APIs → "
          f"{len(kb.get_categories())} categories → "
          f"knowledge base ready")

    print()
    print("  全部检查通过 — public-apis 数据管线就绪")
    print(f"  Agent 可调用: kb.search('weather'), kb.by_category('Animals'), kb.stats")

def get_api_registry():
    return None
