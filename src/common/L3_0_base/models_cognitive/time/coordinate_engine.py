# -*- coding: utf-8 -*-
import time
from typing import Dict, Optional, Any, List
from dataclasses import dataclass
from enum import Enum
import logging

from ..slice.feature import SliceStorage
from ..web_learning.event import WebLearningStorage, WebLearningStatus
from common.L3_0_base import BaseModule


class TimeValidity(Enum):
    FRESH = "fresh"
    RECENT = "recent"
    STALE = "stale"
    OUTDATED = "outdated"
    UNKNOWN = "unknown"


@dataclass
class TimedKnowledge:
    subject: str
    predicate: str
    object: str
    know_time: float = 0.0
    pub_time: float = 0.0
    learn_time: float = 0.0
    confidence: float = 0.5
    source_url: str = ""
    event_id: str = ""
    validity: TimeValidity = TimeValidity.UNKNOWN


class TimeCoordinateEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。TimeCoordinateEngine是时间三维坐标引擎(L3)，管理(T_know, T_pub, T_learn)三重时间坐标。)

    时间三维坐标引擎

    (T_know, T_pub, T_learn) 三维时间坐标：

    T_know  — 知识本身所述事实的发生时间（如"2023年5月中国人口突破14亿" → T_know=2023-05）
    T_pub   — 数据被发布/更新的时间（网页时间戳、API last_modified）
    T_learn — 系统学习到该知识的时间（系统内部时钟）

    核心功能：
    1. 时效性评估 — 根据时间坐标判断知识是否过时
    2. 知识冲突解决 — 两条矛盾知识，优先 T_pub 更新的
    3. 时间切片查询 — 按知识时间/发布时间/学习时间多维检索
    4. 知识新鲜度报告 — 输出"过去一周学到哪些2024年的知识"
    5. 认知回溯 — 定位过时知识导致的错误
    """

    def __init__(
        self,
        slice_storage: SliceStorage,
        web_storage: WebLearningStorage,
        kg: Optional[Any] = None,
        freshness_days: Dict[str, int] = None,
    ):
        super().__init__(name='TimeCoordinateEngine')
        self.slice_storage = slice_storage
        self.web_storage = web_storage
        self.kg = kg
        self.freshness_days = freshness_days or {
            "news": 7,
            "finance": 1,
            "technology": 30,
            "academic": 365,
            "history": 3650,
            "default": 90,
        }

    def assess_validity(
        self, know_time: float, pub_time: float, category: str = "default",
    ) -> TimeValidity:
        now = time.time()
        max_age_days = self.freshness_days.get(category, self.freshness_days["default"])
        max_age_seconds = max_age_days * 86400

        age = now - max(know_time, pub_time)
        ratio = age / max(max_age_seconds, 1)

        if ratio < 0.2:
            return TimeValidity.FRESH
        elif ratio < 0.5:
            return TimeValidity.RECENT
        elif ratio < 1.0:
            return TimeValidity.STALE
        else:
            return TimeValidity.OUTDATED

    def extract_timed_knowledge(self, slice_id: str) -> List[TimedKnowledge]:
        slc = self.slice_storage.load(slice_id)
        if slc is None:
            return []

        events = self.web_storage.search(
            time_start=slc.start_time,
            time_end=slc.end_time,
            limit=100,
        )

        results = []
        for event in events:
            if event.status not in (WebLearningStatus.CONSOLIDATED, WebLearningStatus.INJECTED):
                continue

            for triple in event.extracted_triples:
                tk = TimedKnowledge(
                    subject=triple.get("subj", ""),
                    predicate=triple.get("pred", ""),
                    object=triple.get("obj", ""),
                    know_time=triple.get("know_time", event.query_timestamp),
                    pub_time=triple.get("pub_time", event.result_pub_time),
                    learn_time=triple.get("learn_time", event.query_timestamp),
                    confidence=triple.get("conf", 0.5),
                    source_url=triple.get("url", ""),
                    event_id=event.event_id,
                )
                tk.validity = self.assess_validity(tk.know_time, tk.pub_time)
                results.append(tk)

        return results

    def query_by_time(
        self,
        know_time_start: Optional[float] = None,
        know_time_end: Optional[float] = None,
        pub_time_start: Optional[float] = None,
        pub_time_end: Optional[float] = None,
        learn_time_start: Optional[float] = None,
        learn_time_end: Optional[float] = None,
        min_confidence: float = 0.3,
        limit: int = 200,
    ) -> List[TimedKnowledge]:
        all_events = self.web_storage.search(
            time_start=learn_time_start,
            time_end=learn_time_end,
            min_confidence=min_confidence,
            limit=limit * 3,
        )

        results = []
        for event in all_events:
            for triple in event.extracted_triples:
                t_know = triple.get("know_time", event.query_timestamp)
                t_pub = triple.get("pub_time", event.result_pub_time)
                t_learn = triple.get("learn_time", event.query_timestamp)

                if know_time_start is not None and t_know < know_time_start:
                    continue
                if know_time_end is not None and t_know > know_time_end:
                    continue
                if pub_time_start is not None and t_pub < pub_time_start:
                    continue
                if pub_time_end is not None and t_pub > pub_time_end:
                    continue

                tk = TimedKnowledge(
                    subject=triple.get("subj", ""),
                    predicate=triple.get("pred", ""),
                    object=triple.get("obj", ""),
                    know_time=t_know,
                    pub_time=t_pub,
                    learn_time=t_learn,
                    confidence=triple.get("conf", 0.5),
                    source_url=triple.get("url", ""),
                    event_id=event.event_id,
                )
                tk.validity = self.assess_validity(tk.know_time, tk.pub_time)
                results.append(tk)
                if len(results) >= limit:
                    break
            if len(results) >= limit:
                break

        results.sort(key=lambda k: k.know_time, reverse=True)
        return results

    def detect_stale_knowledge(
        self, category: str = "default",
    ) -> List[Dict[str, Any]]:
        all_events = self.web_storage.search(limit=500)
        stale = []

        for event in all_events:
            for triple in event.extracted_triples:
                t_know = triple.get("know_time", event.query_timestamp)
                t_pub = triple.get("pub_time", event.result_pub_time)
                validity = self.assess_validity(t_know, t_pub, category)

                if validity in (TimeValidity.STALE, TimeValidity.OUTDATED):
                    stale.append({
                        "triple": triple,
                        "validity": validity.value,
                        "age_days": (time.time() - max(t_know, t_pub)) / 86400,
                        "event_id": event.event_id,
                        "suggestion": "建议重新联网查询以获取更新知识",
                    })

        stale.sort(key=lambda s: s["age_days"], reverse=True)
        return stale[:50]

    def resolve_conflict(
        self, subject: str, predicate: str, object_a: str, object_b: str,
    ) -> Dict[str, Any]:
        events = self.web_storage.search(limit=500)

        candidates = []
        for event in events:
            for triple in event.extracted_triples:
                subj = triple.get("subj", "")
                pred = triple.get("pred", "")
                obj = triple.get("obj", "")
                if subj == subject and pred == predicate:
                    if obj in (object_a, object_b):
                        candidates.append({
                            "object": obj,
                            "pub_time": triple.get("pub_time", 0),
                            "know_time": triple.get("know_time", 0),
                            "learn_time": triple.get("learn_time", 0),
                            "confidence": triple.get("conf", 0.5),
                            "source_url": triple.get("url", ""),
                            "event_id": event.event_id,
                        })

        if len(candidates) < 2:
            return {
                "status": "insufficient_data",
                "message": "无法找到两条候选知识进行对比",
                "subject": subject,
                "predicate": predicate,
            }

        candidates.sort(key=lambda c: c["pub_time"], reverse=True)
        newer = candidates[0]
        older = candidates[-1]

        winner = "newer" if newer["pub_time"] > older["pub_time"] else "equal"
        if newer["pub_time"] == older["pub_time"]:
            if newer["know_time"] > older["know_time"]:
                winner = "newer_by_know_time"
            elif newer["confidence"] > older["confidence"]:
                winner = "higher_confidence"
            else:
                winner = "equal"

        return {
            "status": "resolved",
            "subject": subject,
            "predicate": predicate,
            "winner": winner,
            "winning_value": newer["object"],
            "winning_source": newer["source_url"],
            "winning_pub_time": newer["pub_time"],
            "alternative": older["object"],
            "alternative_source": older["source_url"],
            "alternative_pub_time": older["pub_time"],
            "time_gap_seconds": newer["pub_time"] - older["pub_time"],
            "recommendation": (
                f"采用较新来源({newer['source_url']})的知识: "
                f"{newer['object']}（发布于 {newer['pub_time']}）"
            ),
        }

    def generate_time_report(
        self, days_back: int = 7, know_time_year: Optional[int] = None,
    ) -> Dict[str, Any]:
        cutoff = time.time() - days_back * 86400
        events = self.web_storage.search(time_start=cutoff, limit=500)

        total_triples = 0
        fresh_count = 0
        stale_count = 0
        by_source = {}
        concepts_learned = set()

        if know_time_year is not None:
            year_start = time.mktime((know_time_year, 1, 1, 0, 0, 0, 0, 0, 0))
            year_end = time.mktime((know_time_year, 12, 31, 23, 59, 59, 0, 0, 0))

        for event in events:
            by_source[event.source_type.value] = (
                by_source.get(event.source_type.value, 0) + 1
            )
            for triple in event.extracted_triples:
                total_triples += 1
                t_know = triple.get("know_time", event.query_timestamp)
                t_pub = triple.get("pub_time", event.result_pub_time)

                if know_time_year is not None:
                    if not (year_start <= t_know <= year_end):
                        continue

                validity = self.assess_validity(t_know, t_pub)
                if validity == TimeValidity.FRESH:
                    fresh_count += 1
                elif validity in (TimeValidity.STALE, TimeValidity.OUTDATED):
                    stale_count += 1

                concepts_learned.add(triple.get("subj", ""))
                concepts_learned.add(triple.get("obj", ""))

        report = {
            "report_period_days": days_back,
            "know_time_year_filter": know_time_year,
            "total_triples": total_triples,
            "fresh_triples": fresh_count,
            "stale_triples": stale_count,
            "freshness_ratio": (
                fresh_count / max(total_triples, 1)
            ),
            "by_source": by_source,
            "concepts_learned": len(concepts_learned),
            "summary": (
                f"过去{days_back}天内学习了{total_triples}条知识，"
                f"{fresh_count}条新鲜（{fresh_count/max(total_triples,1):.0%}），"
                f"{stale_count}条已过时"
            ),
        }

        if know_time_year is not None:
            report["summary"] += f"，其中有{report['concepts_learned']}个概念来自{know_time_year}年"

        return report

    def trace_error_source(
        self, error_slice_id: str, error_description: str = "",
    ) -> Dict[str, Any]:
        slc = self.slice_storage.load(error_slice_id)
        if slc is None:
            return {"error": f"切片 {error_slice_id} 不存在"}

        timed_knowledge = self.extract_timed_knowledge(error_slice_id)

        stale = []
        for tk in timed_knowledge:
            if tk.validity in (TimeValidity.STALE, TimeValidity.OUTDATED):
                stale.append({
                    "triple": f"{tk.subject}-{tk.predicate}->{tk.object}",
                    "know_time": tk.know_time,
                    "pub_time": tk.pub_time,
                    "validity": tk.validity.value,
                    "age_days": (time.time() - max(tk.know_time, tk.pub_time)) / 86400,
                    "source_url": tk.source_url,
                })

        return {
            "error_slice_id": error_slice_id,
            "error_description": error_description,
            "slice_time_range": (slc.start_time, slc.end_time),
            "knowledge_at_time": len(timed_knowledge),
            "stale_knowledge_found": len(stale),
            "stale_details": stale[:10],
            "diagnosis": (
                f"错误发生时，系统持有{len(timed_knowledge)}条知识，其中"
                f"{len(stale)}条已过时。"
                + (f"最旧知识回溯至{min(s['know_time'] for s in stale):.0f}"
                   if stale else "无过时知识。错误可能来自其他原因。")
            ),
            "recommendation": (
                "建议回溯到错误发生前的切片，加载当时的权重快照和知识图谱，"
                "用当前新鲜知识替换过时知识后重新推理。"
            ) if stale else "未发现时间因素，建议从其他维度追溯错误原因。",
        }

    def get_slice_time_bounds(self, slice_id: str) -> Dict[str, Any]:
        slc = self.slice_storage.load(slice_id)
        if slc is None:
            return {"error": "切片不存在"}

        return {
            "slice_id": slice_id,
            "system_time": (slc.start_time, slc.end_time),
            "knowledge_time": (
                slc.min_know_time or slc.start_time,
                slc.max_know_time or slc.end_time,
            ),
            "publication_time": (
                slc.min_pub_time or slc.start_time,
                slc.max_pub_time or slc.end_time,
            ),
            "knowledge_timespan_days": (
                (slc.max_know_time - slc.min_know_time) / 86400
                if slc.max_know_time and slc.min_know_time else 0
            ),
        }

    def check_timeliness(
        self, subject: str, predicate: str, object_hint: Optional[str] = None,
    ) -> Dict[str, Any]:
        events = self.web_storage.search(limit=500)
        matches = []

        for event in events:
            for triple in event.extracted_triples:
                subj = triple.get("subj", "")
                pred = triple.get("pred", "")
                obj = triple.get("obj", "")
                if subj == subject and pred == predicate:
                    if object_hint is None or obj == object_hint:
                        matches.append({
                            "object": obj,
                            "confidence": triple.get("conf", 0.5),
                            "know_time": triple.get("know_time", event.query_timestamp),
                            "pub_time": triple.get("pub_time", event.result_pub_time),
                            "learn_time": triple.get("learn_time", event.query_timestamp),
                            "source_url": triple.get("url", ""),
                        })

        if not matches:
            return {
                "status": "no_knowledge",
                "message": f"未找到关于 ({subject}, {predicate}) 的知识",
                "suggestion": "建议触发联网查询",
            }

        matches.sort(key=lambda m: m["pub_time"], reverse=True)
        latest = matches[0]
        validity = self.assess_validity(latest["know_time"], latest["pub_time"])

        return {
            "status": "found",
            "subject": subject,
            "predicate": predicate,
            "latest_value": latest["object"],
            "latest_confidence": latest["confidence"],
            "latest_pub_time": latest["pub_time"],
            "latest_know_time": latest["know_time"],
            "validity": validity.value,
            "age_days": (time.time() - max(latest["know_time"], latest["pub_time"])) / 86400,
            "total_sources": len(matches),
            "needs_update": validity in (TimeValidity.STALE, TimeValidity.OUTDATED),
            "message": (
                f"最新知识: {latest['object']} (发布于{latest['pub_time']:.0f})，"
                f"时效性: {validity.value}"
            ),
        }


__all__ = [
    "TimeValidity",
    "TimedKnowledge",
    "TimeCoordinateEngine",
]
