"""천 지도 시연용 지도 데이터와 경로 계산 (robot/detour.py 가 사용).

지도는 갈림길(노드)과 길(엣지)로 이루어진 그래프다. 길마다 실제 상태
(계단, 폭, 경사)가 있지만 로봇은 처음에 모른다. 로봇이 길을 달리며 알아낸
정보를 KnownMap 에 기록하고, 막힌 길을 빼고 다시 경로를 계산한다.
웹앱의 경로 추천도 같은 KnownMap 데이터를 쓰면 된다.

좌표 단위: cm (천 지도 160 x 120 cm 기준)
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

# ---------------------------------------------------------------- 지도 배치
# 곡선 8자 지도 (세로로 선 8, 가운데 X 에서 길이 대각선으로 교차)
#            G (맨 위)
#        UL     UR          위 고리
#            X  (교차점)
#        LL     LR          아래 고리
#            S (맨 아래)
# 노드는 마커를 붙이는 곳. 좌표(cm)는 그림·거리 계산용 대략값이다.
NODES = {
    "G":  (60, 150),
    "UL": (25, 115), "UR": (95, 115),
    "X":  (60, 80),
    "LL": (25, 45),  "LR": (95, 45),
    "S":  (60, 10),
}


@dataclass
class Edge:
    a: str
    b: str
    name: str
    stairs: bool = False          # 계단이 있는가
    min_width_cm: float = 30.0    # 가장 좁은 곳의 폭
    max_slope_deg: float = 0.0    # 가장 가파른 곳의 경사
    heads: dict = field(default_factory=dict)   # 노드 -> 그 노드에서 이 길로 출발할 때 방향(도, 0=동 90=북)
    length_cm: float | None = None              # 곡선 길이 (없으면 좌표로 계산)

    @property
    def length(self) -> float:
        if self.length_cm is not None:
            return self.length_cm
        (x1, y1), (x2, y2) = NODES[self.a], NODES[self.b]
        return abs(x1 - x2) + abs(y1 - y2)

    def depart_heading(self, frm: str) -> float:
        """frm 노드에서 이 길로 들어설 때 바라볼 방향."""
        if frm in self.heads:
            return self.heads[frm]
        to = self.b if frm == self.a else self.a
        (x1, y1), (x2, y2) = NODES[frm], NODES[to]
        return math.degrees(math.atan2(y2 - y1, x2 - x1)) % 360

    def arrive_heading(self, at: str) -> float:
        """이 길을 따라 at 노드에 도착했을 때 바라보는 방향."""
        return (self.depart_heading(at) + 180) % 360


# 실제 지도 상태 (시뮬레이션과 지도 제작 설명용). 로봇은 이 값을 미리 알지 못한다.
# heads: 각 끝에서 출발할 때 방향. 8자 교차점 X 에서는 LL↔UR, LR↔UL 이 직진으로 이어진다.
TRUE_EDGES = [
    Edge("S", "LR", "아래 고리 오른쪽", heads={"S": 0, "LR": 270}, length_cm=54, stairs=True),
    Edge("S", "LL", "아래 고리 왼쪽", heads={"S": 180, "LL": 270}, length_cm=55),
    Edge("LR", "X", "아래 오른쪽 → 교차점", heads={"LR": 90, "X": 315}, length_cm=45),
    Edge("LL", "X", "아래 왼쪽 → 교차점", heads={"LL": 90, "X": 225}, length_cm=45),
    Edge("X", "UL", "교차점 → 위 왼쪽", heads={"X": 135, "UL": 270}, length_cm=44, min_width_cm=18.0),
    Edge("X", "UR", "교차점 → 위 오른쪽", heads={"X": 45, "UR": 270}, length_cm=45),
    Edge("UL", "G", "위 고리 왼쪽", heads={"UL": 90, "G": 180}, length_cm=55),
    Edge("UR", "G", "위 고리 오른쪽", heads={"UR": 90, "G": 0}, length_cm=55, max_slope_deg=4.0),
]


@dataclass
class UserCondition:
    """앱에서 사용자가 고르는 조건 (천 지도 축척 기준)."""
    min_width_cm: float = 25.0    # 이보다 좁으면 통과 불가
    max_slope_deg: float = 5.0    # 이보다 가파르면 통과 불가
    avoid_stairs: bool = True


@dataclass
class EdgeInfo:
    """로봇이 알아낸 길 정보. None = 아직 모름."""
    stairs: bool | None = None
    min_width_cm: float | None = None
    max_slope_deg: float | None = None

    def blocked_reason(self, cond: UserCondition) -> str | None:
        if cond.avoid_stairs and self.stairs:
            return "계단"
        if self.min_width_cm is not None and self.min_width_cm < cond.min_width_cm:
            return f"폭 {self.min_width_cm:.0f}cm (기준 {cond.min_width_cm:.0f}cm 미만)"
        if self.max_slope_deg is not None and self.max_slope_deg > cond.max_slope_deg:
            return f"경사 {self.max_slope_deg:.1f}° (기준 {cond.max_slope_deg:.0f}° 초과)"
        return None


def _key(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((a, b)))


@dataclass
class KnownMap:
    """로봇이 아는 지도. 길의 연결과 길이는 알지만 상태는 달리며 알아낸다."""
    edges: dict = field(default_factory=dict)      # key -> Edge (연결·길이)
    info: dict = field(default_factory=dict)       # key -> EdgeInfo

    @classmethod
    def from_layout(cls, layout=TRUE_EDGES) -> "KnownMap":
        m = cls()
        for e in layout:
            k = _key(e.a, e.b)
            m.edges[k] = Edge(e.a, e.b, e.name, heads=dict(e.heads), length_cm=e.length_cm)  # 모양만 복사, 상태는 모름
            m.info[k] = EdgeInfo()
        return m

    def edge(self, a: str, b: str) -> Edge:
        return self.edges[_key(a, b)]

    def record(self, a: str, b: str, **found) -> None:
        info = self.info[_key(a, b)]
        for k, v in found.items():
            setattr(info, k, v)

    def neighbors(self, node: str):
        for (x, y), e in self.edges.items():
            if node in (x, y):
                yield (y if node == x else x), e

    def plan(self, start: str, goal: str, cond: UserCondition) -> list[str] | None:
        """막힌 길을 뺀 최단 경로 (모르는 길은 일단 갈 수 있다고 본다)."""
        dist, prev = {start: 0.0}, {}
        heap = [(0.0, start)]
        while heap:
            d, n = heapq.heappop(heap)
            if n == goal:
                path = [n]
                while n in prev:
                    n = prev[n]
                    path.append(n)
                return path[::-1]
            if d > dist.get(n, float("inf")):
                continue
            for m, e in self.neighbors(n):
                if self.info[_key(n, m)].blocked_reason(cond):
                    continue
                nd = d + e.length
                if nd < dist.get(m, float("inf")):
                    dist[m], prev[m] = nd, n
                    heapq.heappush(heap, (nd, m))
        return None
