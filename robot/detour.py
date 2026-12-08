"""막힌 길 우회 주행 상태 기계 (하드웨어와 분리된 순수 로직).

robot/autonomous.py 가 웹 자율주행에서 '막힌 길 우회'를 켜면 프레임마다 step() 을 부르고,
(왼쪽, 오른쪽) 모터 값을 돌려받는다.

흐름
  DRIVE   : 현재 길(a→b)을 AI 조향으로 달린다. 달린 시간으로 도착을 판단한다.
  막힘    : 전방 장애물·좁은 폭·급경사를 감지하면 그 길을 '막힘'으로 기록한다.
  PAUSE   : 잠깐 멈춘다.
  UTURN   : 제자리에서 180도 돈다.
  RETURN  : AI 조향으로 출발 갈림길(a)까지 달린 만큼 되돌아간다.
  TURN    : 다음 길의 출발 방향으로 제자리 회전한다.
  DONE    : 목적지 도착.  FAILED: 갈 수 있는 길이 없음.

위치는 마커 없이 시간으로 추정한다.
  길 이동 시간 = 길 길이(cm) / CM_PER_SEC
  회전 시간   = 각도 / DEG_PER_SEC
두 값은 실제 로봇으로 한 번 재서 DetourConfig 에 넣어야 한다 (README 참고).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

from robot.mat_map import KnownMap, UserCondition


class Phase(str, Enum):
    DRIVE = "주행"
    PAUSE = "정지"
    UTURN = "되돌기"
    RETURN = "복귀"
    TURN = "방향 전환"
    WAIT_SENSOR = "센서 대기"
    DONE = "도착"
    FAILED = "경로 없음"


@dataclass
class DetourConfig:
    drive_speed: int = 35          # AI 주행 기본 속도 (ar.py RUN_SPEED 와 같음)
    angle_gain: float = 0.8        # AI 조향 이득 (ar.py ANGLE_GAIN)
    turn_speed: int = 45           # 제자리 회전 속도
    cm_per_sec: float = 10.0       # drive_speed 로 1초에 가는 거리 (보정 필요)
    deg_per_sec: float = 90.0      # turn_speed 로 1초에 도는 각도 (보정 필요)
    stop_front_mm: float = 200.0   # 이 거리 안에 무언가 있으면 막힌 길 (계단·장애물)
    front_min_valid_mm: float = 40.0   # 이보다 가까운 값은 센서 커버에 가려진 값으로 보고 무시
    min_width_mm: float = 250.0    # 이보다 좁으면 막힌 길 (천 지도 축척)
    wall_far_mm: float = 400.0     # 이보다 먼 값은 '벽 없음'으로 보고 폭 판단에서 뺀다
    max_slope_deg: float = 5.0     # 이보다 가파르면 막힌 길
    confirm_count: int = 2         # 폭·경사는 연속 몇 번 넘어야 막힘으로 볼지
    pause_sec: float = 0.8         # 막힘 감지 후 멈춰 있는 시간
    sensor_max_age: float = 1.0    # 센서 값이 이보다 오래되면 멈춘다
    min_turn_deg: float = 12.0     # 이보다 작은 방향 차이는 회전하지 않는다


@dataclass
class _Edge:
    a: str
    b: str


def _wrap(deg: float) -> float:
    """-180 ~ 180 범위로 정규화."""
    return (deg + 180.0) % 360.0 - 180.0


@dataclass
class DetourDriver:
    start: str = "S"
    goal: str = "G"
    config: DetourConfig = field(default_factory=DetourConfig)
    known: KnownMap = field(default_factory=KnownMap.from_layout)
    heading: float | None = None     # 현재 바라보는 방향(도). None 이면 첫 길 방향을 보고 있다고 가정

    def __post_init__(self):
        self.cond = UserCondition(
            min_width_cm=self.config.min_width_mm / 10.0,
            max_slope_deg=self.config.max_slope_deg,
            avoid_stairs=True,
        )
        self.node = self.start
        self.edge: _Edge | None = None
        self.phase = Phase.TURN
        self.phase_left = 0.0          # 현재 단계에 남은 시간(초)
        self.after_turn = Phase.DRIVE
        self.progress = 0.0            # 현재 길에서 앞으로 달린 시간(초)
        self.return_left = 0.0
        self.narrow_hits = 0
        self.steep_hits = 0
        self.seen_min_width = None
        self.seen_max_slope = None
        self.route: list[str] = []
        self.blocked: list[dict] = []
        self.events: list[str] = []
        self.trace: list[str] = [self.start]
        self._last = None
        self._resume_phase = None
        self._plan_and_turn()

    # ------------------------------------------------------------------ 계획
    def _log(self, text: str) -> None:
        self.events.append(text)
        del self.events[:-12]

    def _plan_and_turn(self) -> None:
        if self.node == self.goal:
            self.phase = Phase.DONE
            self._log(f"{self.goal} 도착")
            return
        route = self.known.plan(self.node, self.goal, self.cond)
        if not route or len(route) < 2:
            self.phase = Phase.FAILED
            self.route = []
            self._log("갈 수 있는 길이 없습니다")
            return
        if route != self.route:
            self._log("경로: " + " → ".join(route))
        self.route = route
        nxt = route[1]
        self.edge = _Edge(self.node, nxt)
        want = self.known.edge(self.node, nxt).depart_heading(self.node)
        if self.heading is None:
            self.heading = want
        self._start_turn(_wrap(want - self.heading), then=Phase.DRIVE)

    def _start_turn(self, delta_deg: float, then: Phase) -> None:
        self.after_turn = then
        if abs(delta_deg) < self.config.min_turn_deg:
            self._enter(then)
            return
        self.turn_dir = 1 if delta_deg > 0 else -1          # +: 왼쪽(반시계)
        self.phase = Phase.TURN if then == Phase.DRIVE else Phase.UTURN
        self.phase_left = abs(delta_deg) / self.config.deg_per_sec
        self.heading = (self.heading + delta_deg) % 360

    def _enter(self, phase: Phase) -> None:
        self.phase = phase
        if phase == Phase.DRIVE:
            self.progress = 0.0
            self.narrow_hits = self.steep_hits = 0
            self.seen_min_width = self.seen_max_slope = None

    # ------------------------------------------------------------------ 센서 판단
    def _check_blocked(self, r: dict) -> str | None:
        c = self.config
        front = r.get("front_mm")
        if isinstance(front, (int, float)) and math.isfinite(front) and c.front_min_valid_mm <= front <= c.stop_front_mm:
            return "stairs"
        left, right = r.get("left_mm"), r.get("right_mm")
        width = r.get("width_mm")
        both_walls = all(isinstance(v, (int, float)) and 0 < v < c.wall_far_mm for v in (left, right))
        if both_walls and isinstance(width, (int, float)):
            self.seen_min_width = width if self.seen_min_width is None else min(self.seen_min_width, width)
            self.narrow_hits = self.narrow_hits + 1 if width < c.min_width_mm else 0
            if self.narrow_hits >= c.confirm_count:
                return "narrow"
        slope = r.get("slope_deg")
        if isinstance(slope, (int, float)) and math.isfinite(slope):
            s = abs(slope)
            self.seen_max_slope = s if self.seen_max_slope is None else max(self.seen_max_slope, s)
            self.steep_hits = self.steep_hits + 1 if s > c.max_slope_deg else 0
            if self.steep_hits >= c.confirm_count:
                return "steep"
        return None

    def _record_blocked(self, kind: str) -> None:
        a, b = self.edge.a, self.edge.b
        name = self.known.edge(a, b).name
        if kind == "stairs":
            self.known.record(a, b, stairs=True)
            why = "계단·장애물"
        elif kind == "narrow":
            self.known.record(a, b, min_width_cm=self.seen_min_width / 10.0)
            why = f"폭 {self.seen_min_width / 10.0:.0f}cm"
        else:
            self.known.record(a, b, max_slope_deg=self.seen_max_slope)
            why = f"경사 {self.seen_max_slope:.1f}°"
        self.blocked.append({"from": a, "to": b, "name": name, "reason": why})
        self._log(f"{a}→{b} 막힘 ({why}) → {a}(으)로 복귀")

    # ------------------------------------------------------------------ 한 프레임
    def step(self, now: float, reading: dict | None, ai_angle) -> tuple[int, int]:
        """now: 초 단위 시각, reading: 센서 값, ai_angle: AI 조향각을 돌려주는 함수."""
        dt = 0.0 if self._last is None else max(0.0, min(0.5, now - self._last))
        self._last = now
        c = self.config

        if self.phase in (Phase.DONE, Phase.FAILED):
            return 0, 0

        # reading["age"]: 센서 값을 잰 뒤 지난 시간(초). autonomy.py 가 채운다.
        age = reading.get("age") if isinstance(reading, dict) else None
        fresh = isinstance(age, (int, float)) and 0 <= age <= c.sensor_max_age
        if not fresh:
            if self.phase != Phase.WAIT_SENSOR:
                self._resume_phase = self.phase
                self.phase = Phase.WAIT_SENSOR
            return 0, 0
        if self.phase == Phase.WAIT_SENSOR:
            self.phase = self._resume_phase or Phase.DRIVE

        if self.phase in (Phase.TURN, Phase.UTURN):
            self.phase_left -= dt
            if self.phase_left <= 0:
                self._enter(self.after_turn)
                return 0, 0
            s = c.turn_speed * self.turn_dir
            return -s, s

        if self.phase == Phase.PAUSE:
            self.phase_left -= dt
            if self.phase_left <= 0:
                self._start_turn(180.0, then=Phase.RETURN)
                self.return_left = self.progress
            return 0, 0

        if self.phase == Phase.DRIVE:
            kind = self._check_blocked(reading)
            if kind:
                self._record_blocked(kind)
                self.phase = Phase.PAUSE
                self.phase_left = c.pause_sec
                return 0, 0
            self.progress += dt
            need = self.known.edge(self.edge.a, self.edge.b).length / c.cm_per_sec
            if self.progress >= need:
                a, b = self.edge.a, self.edge.b
                self.known.record(
                    a, b, stairs=False,
                    **({"min_width_cm": self.seen_min_width / 10.0} if self.seen_min_width else {}),
                    **({"max_slope_deg": self.seen_max_slope} if self.seen_max_slope is not None else {}),
                )
                self.heading = self.known.edge(a, b).arrive_heading(b)
                self.node = b
                self.trace.append(b)
                self._log(f"{b} 도착")
                self._plan_and_turn()
                return 0, 0
            return self._ai_drive(ai_angle)

        if self.phase == Phase.RETURN:
            self.return_left -= dt
            if self.return_left <= 0:
                a = self.edge.a
                self.heading = (self.known.edge(a, self.edge.b).depart_heading(a) + 180) % 360
                self.node = a
                self.trace.append(a)
                self._plan_and_turn()
                return 0, 0
            return self._ai_drive(ai_angle)
        return 0, 0

    def _ai_drive(self, ai_angle) -> tuple[int, int]:
        c = self.config
        angle = int(float(ai_angle()) * c.angle_gain)          # ar.py 와 같은 계산
        left = max(-100, min(100, c.drive_speed - angle))
        right = max(-100, min(100, c.drive_speed + angle))
        return left, right

    # ------------------------------------------------------------------ 웹 표시용
    def status(self) -> dict:
        edge = f"{self.edge.a}→{self.edge.b}" if self.edge else None
        return {
            "phase": self.phase.value,
            "node": self.node,
            "edge": edge,
            "route": self.route,
            "trace": self.trace,
            "blocked": self.blocked,
            "events": list(self.events),
        }
