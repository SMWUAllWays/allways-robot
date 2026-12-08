"""천 지도 경로 추천 (웹앱 06 경로 추천 탭).

로봇이 '막힌 길 우회' 자율주행으로 길을 달리며 알아낸 길 상태(계단·폭·경사)를
route_survey.json 에 쌓고, 사용자 유형별 기준으로 갈 수 있는 경로를 추천한다.

- 측정값의 출처(source)를 길마다 남긴다: "robot"(로봇 실측) / "example"(예시 데이터).
- 예시 데이터는 화면에 항상 '예시'로 표시된다. 로봇 실측값이 들어오면 그 길은 실측값으로 바뀐다.
- 아직 아무도 달리지 않은 길은 "미측정"이다. 추천 경로에 미측정 길이 끼면 그렇게 알려 준다.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from robot.mat_map import NODES, TRUE_EDGES, KnownMap, UserCondition, _key

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "route_survey.json"
_LOCK = threading.Lock()

# 천 지도 축척 기준 (실제 휠체어 폭을 지도 크기에 맞춰 줄인 값)
PROFILES = {
    "wheelchair": {"label": "휠체어", "min_width_cm": 25.0, "max_slope_deg": 5.0, "avoid_stairs": True},
    "stroller":   {"label": "유모차", "min_width_cm": 20.0, "max_slope_deg": 8.0, "avoid_stairs": True},
    "walker":     {"label": "보행보조기·고령자", "min_width_cm": 15.0, "max_slope_deg": 3.0, "avoid_stairs": True},
    "general":    {"label": "일반 보행", "min_width_cm": 0.0, "max_slope_deg": 90.0, "avoid_stairs": False},
}
FIELDS = ("stairs", "min_width_cm", "max_slope_deg")


def _edge_id(a, b):
    x, y = _key(a, b)
    return f"{x}-{y}"


def _load():
    try:
        data = json.loads(STORE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(data):
    tmp = STORE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(STORE)


def record_from_known(known: KnownMap) -> int:
    """로봇이 달리며 알아낸 값을 저장한다. 바뀐 길 수를 돌려준다."""
    changed = 0
    with _LOCK:
        data = _load()
        for (a, b), info in known.info.items():
            found = {f: getattr(info, f) for f in FIELDS if getattr(info, f) is not None}
            if not found:
                continue
            eid = _edge_id(a, b)
            old = data.get(eid) or {}
            new = dict(old) if old.get("source") == "robot" else {}
            new.update(found)
            new.update(source="robot", measured_at=time.time())
            if {f: old.get(f) for f in FIELDS} != {f: new.get(f) for f in FIELDS} or old.get("source") != "robot":
                data[eid] = new
                changed += 1
        if changed:
            _save(data)
    return changed


def load_example():
    """발표·화면 확인용 예시 데이터 (로봇 실측 아님). 로봇 실측값이 있는 길은 건드리지 않는다."""
    with _LOCK:
        data = _load()
        for e in TRUE_EDGES:
            eid = _edge_id(e.a, e.b)
            if (data.get(eid) or {}).get("source") == "robot":
                continue
            data[eid] = {"stairs": e.stairs, "min_width_cm": e.min_width_cm,
                         "max_slope_deg": e.max_slope_deg, "source": "example", "measured_at": None}
        _save(data)
    return survey()


def reset():
    with _LOCK:
        if STORE.exists():
            STORE.unlink()
    return survey()


def _known_from_store(data) -> KnownMap:
    known = KnownMap.from_layout()
    for (a, b) in known.edges:
        rec = data.get(_edge_id(a, b)) or {}
        known.record(a, b, **{f: rec[f] for f in FIELDS if rec.get(f) is not None})
    return known


def survey():
    """지도 전체: 노드 좌표와 길마다 측정값·출처."""
    with _LOCK:
        data = _load()
    known = KnownMap.from_layout()
    edges = []
    for (a, b), e in known.edges.items():
        rec = data.get(_edge_id(a, b)) or {}
        edges.append({
            "id": _edge_id(a, b), "a": e.a, "b": e.b, "name": e.name, "length_cm": e.length,
            **{f: rec.get(f) for f in FIELDS},
            "source": rec.get("source"), "measured_at": rec.get("measured_at"),
        })
    return {
        "nodes": {k: list(v) for k, v in NODES.items()},
        "edges": edges,
        "profiles": {k: dict(v) for k, v in PROFILES.items()},
        "has_example": any(e["source"] == "example" for e in edges),
        "measured": sum(e["source"] == "robot" for e in edges),
    }


def recommend(profile="wheelchair", start="S", goal="G"):
    if profile not in PROFILES:
        raise ValueError("사용자 유형을 다시 고르세요.")
    if start not in NODES or goal not in NODES:
        raise ValueError("출발지·도착지를 다시 고르세요.")
    p = PROFILES[profile]
    cond = UserCondition(min_width_cm=p["min_width_cm"], max_slope_deg=p["max_slope_deg"],
                         avoid_stairs=p["avoid_stairs"])
    with _LOCK:
        data = _load()
    known = _known_from_store(data)
    out = survey()
    for e in out["edges"]:
        info = known.info[_key(e["a"], e["b"])]
        reason = info.blocked_reason(cond)
        e["status"] = "blocked" if reason else ("unknown" if e["source"] is None else "pass")
        e["reason"] = reason
    route = known.plan(start, goal, cond) if start != goal else [start]
    on_route = set()
    if route:
        on_route = {_edge_id(a, b) for a, b in zip(route, route[1:])}
    unknown = [e["id"] for e in out["edges"] if e["id"] in on_route and e["status"] == "unknown"]
    example = [e["id"] for e in out["edges"] if e["id"] in on_route and e["source"] == "example"]
    length = sum(e["length_cm"] for e in out["edges"] if e["id"] in on_route)
    out.update(
        profile=profile, start=start, goal=goal, route=route or [],
        route_edges=sorted(on_route), length_cm=length if route else None,
        unknown_on_route=unknown, example_on_route=example,
        message=("갈 수 있는 길이 없습니다" if not route else
                 "미측정 구간이 포함된 경로입니다" if unknown else
                 "예시 데이터가 포함된 경로입니다" if example else "로봇이 측정한 길로만 이어진 경로입니다"),
    )
    return out
