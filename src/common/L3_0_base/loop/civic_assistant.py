# -*- coding: utf-8 -*-
"""[政务助手闭环] 本地政务助手最小有效闭环（问题→假设→检索核对→带出处答案→验证后回流）。

职责边界（对应内层编排接通，禁止两套调度）：
  本引擎是模型内部统一计算图上的一个认知闭环，只负责组件内的检索-核对-回流，
  不做任务/外部能力路由（那是外层智能体编排的职责）。它继承统一认知闭环基类并真正
  实现 imagine/draw/check/correct 四阶段，且由 ask() 顺序消费，避免空 serial_stages。

范式（确定性，非生成式 LLM，如实说明）：
  imagine 生成可证伪检索词假设；draw 真实检索（权威库+已验证经验）；
  check 输出 支持/矛盾/未找到 三态；correct 按证据裁决（矛盾按最新发文，未找到老实说无依据）。

数据三层 + 验证闸门：
  权威层=政策/法规原文（frontmatter layer=authoritative，带 source_url）；
  经验层=仅被权威源或真实反馈确认（status=verified）且带权威出处的记录，才可进入检索/学习；
  原始上下文层=未验证使用台账，仅供回忆，不参与事实确认与训练；
  被证伪（falsified）记录被压下并从索引剔除。禁止拿模型自身产物当证据。

边界（规则 R / W）：纯标准库（re/json/math/pathlib），无 torch/numpy/embedding、无 randn/
合成/占位，内存近零；无可训练参数，故不需要 weight_save_contract（如实说明，不硬造模块）。
路径经 path_canon，配置经 config_router 短名解析，无源码绝对路径。
"""
from __future__ import annotations

import json
import math
import os
import re
import struct
import sys
import tempfile
import time
import uuid
import wave
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT  # noqa: E402
from common.L3_0_base.config.config_router import load_yaml_config  # noqa: E402
from common.L3_0_base.loop.cognitive import UnifiedCognitiveLoopCognitive  # noqa: E402
from common.L5_0_core.path_canon import path_canon  # noqa: E402

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[一-鿿]")
_ARTICLE_RE = re.compile(r"第[一二三四五六七八九十百零0-9]+条")
_ARTICLE_SPLIT_RE = re.compile(r"(第[一二三四五六七八九十百零0-9]+条)")
_SECTION_SPLIT_RE = re.compile(r"(?:^|\n)([一二三四五六七八九十]+、)")
_YEAR_RE = re.compile(r"(?:19|20)\d{2}")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_FM_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.S)


def tokenize(text: str) -> List[str]:
    """拉丁/数字按词、中文按字切分（确定性，无第三方）。"""
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def _parse_frontmatter(raw: str) -> Tuple[Dict[str, str], str]:
    m = _FM_RE.match(raw)
    if not m:
        return {}, raw
    meta: Dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, m.group(2)


def _chunk_body(body: str) -> List[Dict[str, str]]:
    """把正文切成带条/节标签的证据块。"""
    chunks: List[Dict[str, str]] = []
    if _ARTICLE_RE.search(body):
        parts = _ARTICLE_SPLIT_RE.split(body)
        if parts[0].strip():
            chunks.append({"label": "", "text": parts[0].strip()})
        i = 1
        while i < len(parts):
            marker = parts[i].strip()
            text = parts[i + 1] if i + 1 < len(parts) else ""
            chunks.append({"label": marker, "text": (marker + text).strip()})
            i += 2
    else:
        secs = _SECTION_SPLIT_RE.split(body)
        if len(secs) >= 3:
            if secs[0].strip():
                chunks.append({"label": "", "text": secs[0].strip()})
            i = 1
            while i < len(secs):
                marker = secs[i].strip()
                text = secs[i + 1] if i + 1 < len(secs) else ""
                chunks.append({"label": marker, "text": (marker + text).strip()})
                i += 2
        else:
            for para in [p.strip() for p in re.split(r"\n+", body) if p.strip()]:
                chunks.append({"label": "", "text": para})
    return [c for c in chunks if len(c["text"]) >= 8]


class CivicEvidenceStore:
    """权威库 + 已验证经验的 BM25 证据索引（确定性，纯标准库）。"""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        rcfg = cfg["retrieval"]
        self.k1 = float(rcfg["k1"])
        self.b = float(rcfg["b"])
        self.chunks: List[Dict[str, Any]] = []
        self._suppressed: set = set()
        self._load_authoritative()
        self._index()

    def project_path(self, rel: str) -> Path:
        return Path(PROJECT_ROOT) / path_canon.canonicalize(rel)

    def _load_authoritative(self) -> None:
        lib = self.cfg["library"]
        root = self.project_path(lib["root"])
        if not root.exists():
            raise RuntimeError(f"权威库目录不存在: {root}（禁止合成占位）")
        files = sorted(root.glob(lib["glob"]))
        if not files:
            raise RuntimeError("权威库为空，禁止合成占位")
        for fp in files:
            meta, body = _parse_frontmatter(fp.read_text(encoding="utf-8"))
            if meta.get("layer") != "authoritative":
                continue
            for ch in _chunk_body(body):
                self.chunks.append({
                    "source": "authoritative",
                    "layer": "authoritative",
                    "doc_id": meta.get("doc_id", fp.stem),
                    "title": meta.get("title", fp.stem),
                    "doc_number": meta.get("doc_number", ""),
                    "issued": meta.get("issued", ""),
                    "article": ch["label"],
                    "source_url": meta.get("source_url", ""),
                    "text": ch["text"],
                    "record_id": "",
                })

    def _index(self) -> None:
        self._tfs: List[Dict[str, int]] = []
        df: Dict[str, int] = {}
        for c in self.chunks:
            toks = tokenize(c["text"])
            c["tokens"] = toks
            tf: Dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            self._tfs.append(tf)
            for t in tf:
                df[t] = df.get(t, 0) + 1
        n = len(self.chunks)
        self._idf = {t: math.log(1.0 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        total = sum(len(c["tokens"]) for c in self.chunks)
        self._avgdl = (total / n) if n else 0.0

    def add_experience(self, entry: Dict[str, Any]) -> None:
        """仅接受 verified 且带权威 source_url 的经验记录。"""
        if entry.get("status") != "verified" or not entry.get("source_url"):
            return
        if any(c.get("record_id") == entry.get("record_id") for c in self.chunks):
            return
        self.chunks.append({
            "source": "experience",
            "layer": "experience",
            "doc_id": entry.get("doc_id", ""),
            "title": entry.get("title", "已验证经验"),
            "doc_number": entry.get("doc_number", ""),
            "issued": entry.get("issued", ""),
            "article": entry.get("article", ""),
            "source_url": entry["source_url"],
            "text": entry["text"],
            "record_id": entry.get("record_id", ""),
        })
        self._index()

    def suppress(self, record_id: str) -> None:
        if not record_id:
            return
        self._suppressed.add(record_id)
        kept = [c for c in self.chunks if c.get("record_id") != record_id]
        if len(kept) != len(self.chunks):
            self.chunks = kept
            self._index()

    def _score(self, qterms: Sequence[str]) -> List[Tuple[float, int]]:
        out: List[Tuple[float, int]] = []
        for i, tf in enumerate(self._tfs):
            if self.chunks[i].get("record_id") in self._suppressed:
                continue
            dl = len(self.chunks[i]["tokens"])
            s = 0.0
            for t in qterms:
                f = tf.get(t)
                if not f:
                    continue
                idf = self._idf.get(t, 0.0)
                norm = self.b * (dl / self._avgdl) if self._avgdl else 0.0
                denom = f + self.k1 * (1 - self.b + norm)
                s += idf * (f * (self.k1 + 1) / denom)
            if s > 0:
                out.append((s, i))
        out.sort(key=lambda x: x[0], reverse=True)
        return out

    def retrieve(
        self,
        question: str,
        top_k: int,
        layers: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        allowed = set(layers) if layers else None
        scored = self._score(tokenize(question))
        if allowed is not None:
            scored = [(s, i) for s, i in scored if self.chunks[i].get("layer") in allowed]
        scored = scored[:top_k]
        res: List[Dict[str, Any]] = []
        for s, i in scored:
            c = dict(self.chunks[i])
            c["score"] = round(s, 4)
            res.append(c)
        return res


class CivicAssistantLoop(UnifiedCognitiveLoopCognitive):
    """政务助手最小有效闭环（继承统一认知闭环基类，四阶段真实接通）。"""

    def __init__(
        self,
        config_name: str = "civic_assistant",
        ledger_dir: Optional[str] = None,
    ) -> None:
        super().__init__(name="CivicAssistantLoop")
        self.config_name = config_name
        self.cfg = load_yaml_config(config_name)["civic"]
        self.store = CivicEvidenceStore(self.cfg)
        led = self.cfg["ledger"]
        if ledger_dir is not None:
            base = Path(ledger_dir)
            base.mkdir(parents=True, exist_ok=True)
            self.raw_path = base / "usage_raw.jsonl"
            self.exp_path = base / "experience_verified.jsonl"
            self.fals_path = base / "falsified.jsonl"
        else:
            self.raw_path = self._proj(led["raw_path"])
            self.exp_path = self._proj(led["experience_path"])
            self.fals_path = self._proj(led["falsified_path"])
        for p in (self.raw_path, self.exp_path, self.fals_path):
            p.parent.mkdir(parents=True, exist_ok=True)
        self._falsified_ids = self._load_falsified()
        self._load_experience()

    def _proj(self, rel: str) -> Path:
        return Path(PROJECT_ROOT) / path_canon.canonicalize(rel)

    @staticmethod
    def _read_jsonl(p: Path) -> List[Dict[str, Any]]:
        if not p.exists():
            return []
        rows = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows

    def _write_jsonl(self, p: Path, row: Dict[str, Any]) -> None:
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()

    def _load_falsified(self) -> set:
        return {r.get("record_id") for r in self._read_jsonl(self.fals_path) if r.get("record_id")}

    def _load_experience(self) -> None:
        for r in self._read_jsonl(self.exp_path):
            if r.get("record_id") not in self._falsified_ids:
                self.store.add_experience(r)

    # ── 统一认知闭环四阶段 ──
    def imagine(self, question: str) -> Dict[str, Any]:  # type: ignore[override]
        """生成假设：抽取可证伪检索词，不读取任何答案。"""
        return {"question": question, "terms": tokenize(question), "ts": round(time.time(), 4)}

    def draw(self, intent: Dict[str, Any]) -> List[Dict[str, Any]]:  # type: ignore[override]
        """执行：只检索权威层原文作为事实证据。

        经验层（模型自身历史产物）不得用于事实确认，从证据集合中排除，
        从结构上禁止自证与错误回流。
        """
        top_k = int(self.cfg["retrieval"]["top_k"])
        return self.store.retrieve(intent["question"], top_k, layers=("authoritative",))

    def check(self, expected: Dict[str, Any], actual: List[Dict[str, Any]]) -> Dict[str, Any]:  # type: ignore[override]
        """核对：支持 / 矛盾 / 未找到 三态（仅以权威层为准）。"""
        rcfg = self.cfg["retrieval"]
        min_score = float(rcfg["min_score"])
        min_coverage = float(rcfg["min_coverage"])
        qset = set(expected["terms"])
        if not actual or float(actual[0]["score"]) < min_score:
            return {"verdict": "not_found", "evidence": actual, "conflicts": []}

        def coverage(c: Dict[str, Any]) -> float:
            return len(qset & set(c["tokens"])) / len(qset) if qset else 0.0

        if coverage(actual[0]) < min_coverage:
            return {"verdict": "not_found", "evidence": actual, "conflicts": []}
        question = expected["question"]
        if self._is_value_seeking(question) and not self._has_answer_value(question, actual[0]):
            return {"verdict": "not_found", "evidence": actual, "conflicts": []}
        top = float(actual[0]["score"])
        ratio = float(rcfg["support_ratio"])
        relevant = [
            c for c in actual
            if float(c["score"]) >= top * ratio and coverage(c) >= min_coverage
        ]
        conflicts = self._detect_conflicts(question, relevant)
        verdict = "contradict" if conflicts else "support"
        return {"verdict": verdict, "evidence": relevant, "conflicts": conflicts}

    def _is_value_seeking(self, question: str) -> bool:
        units = self.cfg.get("quantity_units", {})
        if any(key in question for key in units):
            return True
        return any(cue in question for cue in self.cfg.get("value_seeking", []))

    def _has_answer_value(self, question: str, chunk: Dict[str, Any]) -> bool:
        """数值答案闸门：定量问题的权威块必须含数字，且（若有明确单位）含对应单位。"""
        text = chunk["text"]
        if not _NUM_RE.search(text):
            return False
        units = self.cfg.get("quantity_units", {})
        for key, synonyms in units.items():
            if key in question:
                return any(syn in text for syn in synonyms)
        return True  # 无明确单位、仅追问数值：块内含数字即通过

    def correct(self, deviation: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
        """纠正：未找到老实说无依据；矛盾按最新发文裁决；支持引用原文。"""
        verdict = deviation["verdict"]
        ev = deviation["evidence"]
        if verdict == "not_found":
            return {"answer": self.cfg["no_evidence_text"], "citations": [], "polarity": "none"}
        if verdict == "contradict":
            return self._resolve_contradiction(ev)
        top = ev[0]
        prohib = [m for m in self.cfg["prohibition_markers"] if m in top["text"]]
        return {
            "answer": top["text"],
            "citations": [self._citation(c) for c in ev],
            "polarity": "prohibition" if prohib else "affirmative",
        }

    def _detect_conflicts(self, question: str, relevant: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not any(cue in question for cue in self.cfg["quantity_cues"]):
            return []
        doc_years: Dict[str, Dict[str, Any]] = {}
        for c in relevant:
            years = set(_YEAR_RE.findall(c["text"]))
            if not years:
                continue
            info = doc_years.setdefault(c["doc_id"], {"years": set(), "chunk": c})
            info["years"] |= years
            info["chunk"] = c
        if len(doc_years) < 2:
            return []
        union = set()
        for info in doc_years.values():
            union |= info["years"]
        if len(union) < 2:
            return []
        return [
            {
                "doc_id": doc_id,
                "years": sorted(info["years"]),
                "issued": info["chunk"]["issued"],
                "citation": self._citation(info["chunk"]),
            }
            for doc_id, info in doc_years.items()
        ]

    def _resolve_contradiction(self, ev: List[Dict[str, Any]]) -> Dict[str, Any]:
        latest = sorted(ev, key=lambda c: c.get("issued", ""), reverse=True)[0]
        answer = (
            "检索到不同时期文件存在版本差异，已按最新发文裁决。\n"
            f"最新依据（{latest.get('doc_number', '')}）：{latest['text']}\n"
            "请以最新文件为准；历史文件相关条款已被新政策衔接或替代。"
        )
        return {
            "answer": answer,
            "citations": [self._citation(c) for c in ev],
            "polarity": "version_conflict",
            "resolved_doc_id": latest["doc_id"],
        }

    @staticmethod
    def _citation(c: Dict[str, Any]) -> Dict[str, str]:
        return {
            "doc_id": c["doc_id"],
            "title": c["title"],
            "doc_number": c["doc_number"],
            "article": c.get("article", ""),
            "source_url": c["source_url"],
            "layer": c.get("layer", ""),
        }

    # ── 对外入口与验证闸门 ──
    def ask(self, question: str) -> Dict[str, Any]:
        hypothesis = self.imagine(question)
        evidence = self.draw(hypothesis)
        verdict_pack = self.check(hypothesis, evidence)
        final = self.correct(verdict_pack)
        record_id = uuid.uuid4().hex
        verdict = verdict_pack["verdict"]
        authoritative = [c for c in verdict_pack["evidence"] if c.get("layer") == "authoritative"]
        record = {
            "record_id": record_id,
            "ts": hypothesis["ts"],
            "question": question,
            "hypothesis_terms": hypothesis["terms"],
            "verdict": verdict,
            "answer": final["answer"],
            "polarity": final.get("polarity", "none"),
            "citations": final["citations"],
            "grounded": verdict in ("support", "contradict"),
            "status": "unverified",
        }
        if "resolved_doc_id" in final:
            record["resolved_doc_id"] = final["resolved_doc_id"]
        self._write_jsonl(self.raw_path, record)  # 原始层先落盘（回流前）
        if record["verdict"] == "support" and authoritative:
            self._promote(record, authoritative[0])  # 权威源确认 → 验证后才回流
        return record

    def _promote(self, record: Dict[str, Any], source_chunk: Dict[str, Any]) -> None:
        record["status"] = "verified"
        exp = {
            "record_id": record["record_id"],
            "status": "verified",
            "doc_id": source_chunk["doc_id"],
            "title": source_chunk["title"],
            "doc_number": source_chunk["doc_number"],
            "issued": source_chunk["issued"],
            "article": source_chunk.get("article", ""),
            "source_url": source_chunk["source_url"],
            "text": f"问：{record['question']}\n答：{record['answer']}",
        }
        self._write_jsonl(self.exp_path, exp)
        self.store.add_experience(exp)

    def apply_feedback(self, record_id: str, confirmed: bool, reason: str = "") -> Dict[str, Any]:
        target = next((r for r in self._read_jsonl(self.raw_path) if r["record_id"] == record_id), None)
        if target is None:
            raise KeyError(f"未找到记录 {record_id}")
        fb = {"record_id": record_id, "confirmed": confirmed, "reason": reason, "ts": round(time.time(), 4)}
        if confirmed:
            auth = [c for c in target.get("citations", []) if c.get("layer") == "authoritative"]
            if not auth:
                fb["outcome"] = "rejected_no_authoritative_source"
                return fb
            c0 = auth[0]
            if not any(e.get("record_id") == record_id for e in self._read_jsonl(self.exp_path)):
                exp_row = {
                    "record_id": record_id,
                    "status": "verified",
                    "doc_id": c0["doc_id"],
                    "title": c0["title"],
                    "doc_number": c0["doc_number"],
                    "issued": "",
                    "article": c0.get("article", ""),
                    "source_url": c0["source_url"],
                    "text": f"问：{target['question']}\n答：{target['answer']}",
                }
                self._write_jsonl(self.exp_path, exp_row)
                self.store.add_experience(exp_row)
            fb["outcome"] = "verified"
        else:
            self._write_jsonl(self.fals_path, {
                "record_id": record_id,
                "status": "falsified",
                "reason": reason,
                "ts": fb["ts"],
            })
            self._falsified_ids.add(record_id)
            self.store.suppress(record_id)
            fb["outcome"] = "falsified_suppressed"
        return fb

    def run(self, questions: Sequence[str]) -> Dict[str, Any]:
        records = [self.ask(q) for q in questions]
        return {"records": records, "summary": self._summarize(records)}

    @staticmethod
    def _summarize(records: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(records)

        def cnt(v: str) -> int:
            return sum(1 for r in records if r["verdict"] == v)

        grounded = sum(1 for r in records if r["grounded"])
        with_url = sum(1 for r in records if any(c.get("source_url") for c in r["citations"]))
        verified = sum(1 for r in records if r["status"] == "verified")
        return {
            "n": n,
            "support": cnt("support"),
            "contradict": cnt("contradict"),
            "not_found": cnt("not_found"),
            "grounded_records": grounded,
            "grounded_rate": (grounded / n) if n else 0.0,
            "verified_promoted": verified,
            "citations_with_source_url": with_url,
            "naive_no_retrieval_baseline": {
                "grounded_rate": 0.0,
                "citation_coverage": 0.0,
                "can_detect_not_found": False,
                "can_detect_contradiction": False,
            },
            "this_loop": {
                "grounded_rate": (grounded / n) if n else 0.0,
                "citation_coverage": (with_url / n) if n else 0.0,
                "can_detect_not_found": cnt("not_found") > 0,
                "can_detect_contradiction": cnt("contradict") > 0,
            },
        }


_DEMO_QUESTIONS = [
    "农村危房改造补助资金支付到农户的什么账户？",
    "补助资金能不能用来单纯提升住房品质？",
    "危房改造补助资金的实施期限到哪一年？",
    "城乡居民医保住院报销比例是多少？",
]


# ── 对外能力入口（可编程 + CLI + 统一 Agent 工具注册表适配）──
_DEFAULT_LOOP: Optional["CivicAssistantLoop"] = None


def get_default_loop() -> "CivicAssistantLoop":
    """默认配置/台账的进程内单例，供外层多次调用复用，避免重复建索引。"""
    global _DEFAULT_LOOP
    if _DEFAULT_LOOP is None:
        _DEFAULT_LOOP = CivicAssistantLoop()
    return _DEFAULT_LOOP


def answer(
    question: str,
    *,
    config_name: str = "civic_assistant",
    ledger_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """能力主入口：问题 → 带出处/三态/无依据的结构化结果。

    默认（默认 config_name 且不传 ledger_dir）复用进程内单例引擎；传入 ledger_dir 时
    使用独立台账（测试/隔离场景），不污染默认运行时。
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question 必须是非空字符串")
    if ledger_dir is None and config_name == "civic_assistant":
        loop = get_default_loop()
    else:
        loop = CivicAssistantLoop(config_name=config_name, ledger_dir=ledger_dir)
    return loop.ask(question)


def _civic_tool_handler(args: Dict[str, Any]) -> Dict[str, Any]:
    """适配统一 Agent 工具注册表的 handler 契约（入参/出参均为可 JSON 化 dict）。"""
    if not isinstance(args, dict) or "question" not in args:
        raise KeyError("调用参数必须包含 question")
    return answer(
        args["question"],
        config_name=args.get("config_name", "civic_assistant"),
        ledger_dir=args.get("ledger_dir"),
    )


def build_tool_def():
    """返回符合 L2AgentToolRegistry 契约的能力定义，供外层注册后 call_tool 路由。"""
    from common.L1_0_definitions.types.tools.tool_types import ToolCategory
    from common.L2_0_tools.agent.tool.registry import ToolDef

    return ToolDef(
        name="civic_policy_answer",
        toolset="civic",
        description="本地政务政策问答：输入政务问题，返回带权威出处的支持/矛盾/未找到三态结构化结果",
        schema={
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "政务问题原文"},
                "ledger_dir": {"type": "string", "description": "可选，隔离运行时台账目录"},
            },
            "required": ["question"],
        },
        handler=_civic_tool_handler,
        check_fn=lambda: True,
        category=ToolCategory.KNOWLEDGE,
        enabled=True,
    )


# ── 语音入口：真实 wav/麦克风 → 本地 ASR → 三态核对（组合复用，不另造 ASR）──
class CivicVoiceEntry:
    """组合现有 WhisperASRBridge 与 answer()；ASR 引擎懒加载、仅注入引用，不持有重复权重。"""

    def __init__(self, config_name: str = "civic_assistant") -> None:
        self.config_name = config_name
        self.cfg = load_yaml_config(config_name)["civic"]
        self._bridge = None

    def _get_bridge(self):
        if self._bridge is None:
            from common.L4_1_models.integrations.whisper_asr_bridge import WhisperASRBridge
            v = self.cfg["voice"]
            self._bridge = WhisperASRBridge(
                model_dir=v["model_dir"],
                device=v["device"],
                compute_type=v["compute_type"],
                language=v["language"],
            )
        return self._bridge

    def _resolve_audio(self, audio_path: str):
        p = Path(audio_path)
        if not p.is_absolute():
            p = Path(PROJECT_ROOT) / path_canon.canonicalize(str(audio_path))
        return p if p.is_file() else None

    @staticmethod
    def _iter_samples(audio):
        """鸭子类型展平 soundfile 数组（单声道/多声道），纯标准库实现。"""
        try:
            for item in audio:
                if hasattr(item, "__iter__"):  # 嵌套声道数组继续展平
                    yield from CivicVoiceEntry._iter_samples(item)
                else:                          # 数值标量
                    yield float(item)
        except TypeError:                      # 不可迭代 → 当作单个标量
            yield float(audio)

    @staticmethod
    def _is_silent(path, peak_threshold):
        try:
            import soundfile as sf
            audio, _sr = sf.read(str(path))
        except Exception:  # noqa: BLE001 — 真实损坏/不可解析文件走降级
            return None
        try:
            peak = 0.0
            for value in CivicVoiceEntry._iter_samples(audio):
                magnitude = abs(value)
                if magnitude > peak:
                    peak = magnitude
            return peak < peak_threshold
        except Exception:  # noqa: BLE001
            return True

    def _degrade(self, text: str, reason: str, asr_available: bool, *, error=None) -> Dict[str, Any]:
        return {
            "verdict": "no_speech",
            "reason": reason,
            "answer": text,
            "question": "",
            "transcript": "",
            "citations": [],
            "grounded": False,
            "status": "no_speech",
            "polarity": "none",
            "asr_available": bool(asr_available),
            "error": error,
        }

    def answer_voice(self, audio_path: str, *, ledger_dir: Optional[str] = None) -> Dict[str, Any]:
        v = self.cfg["voice"]
        if not v.get("enabled", True):
            return self._degrade(v.get("asr_unavailable_text", ""), "voice_disabled", False)
        path = self._resolve_audio(audio_path)
        if path is None:
            return self._degrade("音频文件不存在或不可读，请确认路径后重试。", "audio_missing", False)
        silent = self._is_silent(path, float(v["silence_peak"]))
        if silent is None:
            return self._degrade("音频文件无法解析，请使用可读取的 wav 文件。", "audio_unreadable", False)
        if silent:
            return self._degrade(v["no_speech_text"], "no_speech", self._bridge_available())
        bridge = self._get_bridge()
        result = bridge.transcribe(str(path))
        text = (result.get("text") or "").strip()
        if not text:
            if bridge.available:
                return self._degrade(v["no_speech_text"], "no_speech", True,
                                     error=result.get("error"))
            return self._degrade(v["asr_unavailable_text"], "asr_unavailable", False,
                                 error=result.get("error", "ASR 不可用"))
        record = answer(text, config_name=self.config_name, ledger_dir=ledger_dir)
        record["transcript"] = text
        record["asr_available"] = True
        return record

    def _bridge_available(self) -> bool:
        try:
            return bool(self._get_bridge().available)
        except Exception:  # noqa: BLE001
            return False

    # ── 麦克风采集层（参数全部来自 microphone 配置；后端可选延迟导入）──
    @staticmethod
    def _rms(block) -> float:
        n = len(block)
        if not n:
            return 0.0
        return math.sqrt(sum(float(x) * float(x) for x in block) / n)

    def _open_mic_stream(self, mcfg: Dict[str, Any]):
        backend = str(mcfg.get("backend", "sounddevice"))
        sr = int(mcfg["sample_rate"])
        channels = int(mcfg["channels"])
        block_size = int(mcfg["block_size"])
        device = mcfg.get("device")
        if backend == "pyaudio":
            return _PyAudioBlockStream(sr, channels, block_size, device)
        return _SoundDeviceBlockStream(sr, channels, block_size, device)

    def _record_fixed(self, stream, mcfg: Dict[str, Any]) -> List[float]:
        sr = int(mcfg["sample_rate"])
        block_size = int(mcfg["block_size"])
        need = max(1, math.ceil(float(mcfg["fixed_duration"]) * sr / block_size))
        samples: List[float] = []
        for _ in range(need):
            samples.extend(stream.next_block())
        return samples

    def _detect_utterance(self, stream, mcfg: Dict[str, Any]) -> Optional[List[float]]:
        """能量端点检测状态机（纯标准库）：等待开口→收录→尾静音自动断句。"""
        sr = int(mcfg["sample_rate"])
        block_size = int(mcfg["block_size"])
        threshold = float(mcfg["energy_threshold"])
        silence_need = max(1, round(float(mcfg["silence_seconds"]) * sr / block_size))
        start_need = max(1, round(float(mcfg["start_timeout"]) * sr / block_size))
        max_blocks = max(1, round(float(mcfg["max_duration"]) * sr / block_size))
        speaking = False
        collected: List[float] = []
        silence_run = 0
        waited = 0
        while True:
            try:
                block = stream.next_block()
            except StopIteration:
                break
            loud = self._rms(block) >= threshold
            if not speaking:
                waited += 1
                if loud:
                    speaking = True
                    collected.extend(block)
                    silence_run = 0
                elif waited >= start_need:
                    return None
                continue
            collected.extend(block)
            silence_run = 0 if loud else silence_run + 1
            if silence_run >= silence_need or len(collected) >= max_blocks * block_size:
                break
        return collected if speaking else None

    @staticmethod
    def _write_wav_pcm(samples: List[float], sample_rate: int, wav_path: str) -> None:
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            frames = bytearray()
            for x in samples:
                v = int(max(-1.0, min(1.0, float(x))) * 32767)
                frames += struct.pack("<h", v)
            wf.writeframes(frames)

    def answer_microphone(
        self,
        *,
        ledger_dir: Optional[str] = None,
        stream=None,
        work_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """麦克风能力主入口：实时采集 → 临时 wav → 复用 answer_voice 三态核对。

        stream/ work_dir 用于无设备的确定性单测（注入内存块流）；生产调用均不传，
        由配置打开真实麦克风。
        """
        mcfg = self.cfg["microphone"]
        if not mcfg.get("enabled", True):
            return self._degrade(mcfg["microphone_disabled_text"], "microphone_disabled", False)
        own_stream = stream is None
        created_dir = None
        if work_dir is None:
            created_dir = tempfile.mkdtemp(prefix="civic_mic_")
            work_dir = created_dir
        wav_path = os.path.join(work_dir, "mic_utterance.wav")
        real_stream = None
        try:
            if own_stream:
                real_stream = self._open_mic_stream(mcfg)
                real_stream.start()
                active = real_stream
            else:
                active = stream
            if float(mcfg.get("fixed_duration", 0)) > 0:
                samples = self._record_fixed(active, mcfg)
            else:
                samples = self._detect_utterance(active, mcfg)
            if not samples:
                return self._degrade(
                    self.cfg["voice"]["no_speech_text"], "no_speech", self._bridge_available())
            self._write_wav_pcm(samples, int(mcfg["sample_rate"]), wav_path)
        except Exception as e:  # noqa: BLE001 — 无设备/占用/PortAudio 错误诚实降级
            return self._degrade(
                mcfg["device_unavailable_text"], "device_unavailable", False, error=str(e)
            )
        finally:
            if real_stream is not None:
                real_stream.close()
        return self.answer_voice(wav_path, ledger_dir=ledger_dir)


_DEFAULT_VOICE_ENTRY: Optional[CivicVoiceEntry] = None


def get_default_voice_entry() -> CivicVoiceEntry:
    """语音入口进程内单例，复用同一 ASR 桥接与配置。"""
    global _DEFAULT_VOICE_ENTRY
    if _DEFAULT_VOICE_ENTRY is None:
        _DEFAULT_VOICE_ENTRY = CivicVoiceEntry()
    return _DEFAULT_VOICE_ENTRY


def answer_voice(audio_path: str, *, ledger_dir: Optional[str] = None) -> Dict[str, Any]:
    """语音能力主入口：真实 wav → 本地 ASR 转写 → 带出处三态结构化结果。"""
    if not isinstance(audio_path, str) or not audio_path.strip():
        raise ValueError("audio_path 必须是非空字符串")
    return get_default_voice_entry().answer_voice(audio_path, ledger_dir=ledger_dir)


def _civic_voice_tool_handler(args: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(args, dict) or "audio_path" not in args:
        raise KeyError("调用参数必须包含 audio_path")
    return answer_voice(args["audio_path"], ledger_dir=args.get("ledger_dir"))


def build_voice_tool_def():
    """语音能力定义，供外层 L2AgentToolRegistry 注册后以 call_tool 路由音频问答。"""
    from common.L1_0_definitions.types.tools.tool_types import ToolCategory
    from common.L2_0_tools.agent.tool.registry import ToolDef

    return ToolDef(
        name="civic_policy_answer_voice",
        toolset="civic",
        description="本地政务语音问答：输入 wav 音频路径，本地离线转写后返回带权威出处的三态结果",
        schema={
            "type": "object",
            "properties": {
                "audio_path": {"type": "string", "description": "wav 音频文件路径"},
                "ledger_dir": {"type": "string", "description": "可选，隔离运行时台账目录"},
            },
            "required": ["audio_path"],
        },
        handler=_civic_voice_tool_handler,
        check_fn=lambda: True,
        category=ToolCategory.KNOWLEDGE,
        enabled=True,
    )


# ── 麦克风块流（后端可选延迟导入；引擎自身不 import 第三方）──
class _SoundDeviceBlockStream:
    """sounddevice 输入块流：回调块经队列按需读取，close 即停。"""

    def __init__(self, sample_rate, channels, block_size, device) -> None:
        import queue
        self._sr = sample_rate
        self._channels = channels
        self._block_size = block_size
        self._device = device
        self._q: "queue.Queue" = queue.Queue()
        self._stream = None

    def start(self) -> None:
        import sounddevice as sd

        def callback(indata, frames, time_info, status):  # noqa: ARG001
            self._q.put([float(v) for v in indata.ravel().tolist()])

        self._stream = sd.InputStream(
            samplerate=self._sr, channels=self._channels, dtype="float32",
            blocksize=self._block_size, device=self._device, callback=callback,
        )
        self._stream.start()

    def next_block(self):
        return self._q.get(timeout=max(2.0, self._block_size / self._sr * 8))

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None


class _PyAudioBlockStream:
    """pyaudio 输入块流（备选后端）：int16 块转 float。"""

    def __init__(self, sample_rate, channels, block_size, device) -> None:
        self._sr = sample_rate
        self._channels = channels
        self._block_size = block_size
        self._device = device
        self._pa = None
        self._stream = None

    def start(self) -> None:
        import pyaudio
        self._pa = pyaudio.PyAudio()
        kwargs = dict(rate=self._sr, channels=self._channels, format=pyaudio.paInt16,
                      input=True, frames_per_buffer=self._block_size)
        if isinstance(self._device, int):
            kwargs["input_device_index"] = self._device
        self._stream = self._pa.open(**kwargs)

    def next_block(self):
        import array
        raw = self._stream.read(self._block_size, exception_on_overflow=False)
        vals = array.array("h")
        vals.frombytes(raw)
        return [v / 32768.0 for v in vals]

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop_stream()
            self._stream.close()
        if self._pa is not None:
            self._pa.terminate()


class _ListBlockStream:
    """测试用确定性块流：从内存块列表按需供块，无设备、无第三方。"""

    def __init__(self, blocks) -> None:
        self._blocks = list(blocks)
        self._i = 0

    def start(self) -> None:
        pass

    def next_block(self):
        if self._i >= len(self._blocks):
            raise StopIteration
        block = self._blocks[self._i]
        self._i += 1
        return list(block)

    def close(self) -> None:
        pass


def answer_microphone(*, ledger_dir: Optional[str] = None) -> Dict[str, Any]:
    """麦克风能力主入口：实时采集 → 本地 ASR → 带出处三态结构化结果。"""
    return get_default_voice_entry().answer_microphone(ledger_dir=ledger_dir)


def _civic_microphone_tool_handler(args: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(args, dict):
        raise KeyError("调用参数必须是 dict")
    return get_default_voice_entry().answer_microphone(ledger_dir=args.get("ledger_dir"))


def build_microphone_tool_def():
    """麦克风能力定义，供外层注册后 call_tool 路由实时语音问答。"""
    from common.L1_0_definitions.types.tools.tool_types import ToolCategory
    from common.L2_0_tools.agent.tool.registry import ToolDef

    return ToolDef(
        name="civic_policy_answer_microphone",
        toolset="civic",
        description="本地政务麦克风问答：实时采集用户语音，本地离线转写后返回带权威出处的三态结果",
        schema={
            "type": "object",
            "properties": {
                "ledger_dir": {"type": "string", "description": "可选，隔离运行时台账目录"},
            },
        },
        handler=_civic_microphone_tool_handler,
        check_fn=lambda: True,
        category=ToolCategory.KNOWLEDGE,
        enabled=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="本地政务助手：问题/语音/麦克风 → 带出处三态结构化结果")
    parser.add_argument("question", nargs="?", help="政务问题；省略则运行内置演示批次")
    parser.add_argument("--demo", action="store_true", help="运行内置演示批次")
    parser.add_argument("--voice", metavar="WAV", help="语音入口：对指定 wav 离线转写后问答")
    parser.add_argument("--microphone", action="store_true", help="麦克风入口：实时采集后问答")
    ns = parser.parse_args()
    if ns.microphone:
        print(json.dumps(answer_microphone(), ensure_ascii=False, indent=2))
    elif ns.voice:
        print(json.dumps(answer_voice(ns.voice), ensure_ascii=False, indent=2))
    elif ns.question and not ns.demo:
        print(json.dumps(answer(ns.question), ensure_ascii=False, indent=2))
    else:
        _loop = get_default_loop()
        _result = _loop.run(_DEMO_QUESTIONS)
        for _r in _result["records"]:
            print("=" * 64)
            print("Q:", _r["question"])
            print("verdict:", _r["verdict"], "| status:", _r["status"], "| grounded:", _r["grounded"])
            print("A:", _r["answer"][:220])
            for _c in _r["citations"][:2]:
                print("  cite:", _c["doc_number"], _c["article"], _c["source_url"])
        print("=" * 64)
        print("SUMMARY:", json.dumps(_result["summary"], ensure_ascii=False, indent=2))
