"""천 지도(곡선 8자) 우회 주행을 시간 기반으로 시뮬레이션한다."""
from robot.detour import DetourConfig, DetourDriver, Phase

DT = 0.05


def _sim_reading(driver, slope_on_ramp=4.0):
    """로봇이 지금 달리는 길과 위치(진행률)에 따라 가짜 센서 값을 만든다."""
    r = {"front_mm": 900, "left_mm": 900, "right_mm": 900, "width_mm": 1900, "slope_deg": 0.0, "age": 0.1}
    if driver.phase != Phase.DRIVE or driver.edge is None:
        return r
    e = driver.known.edge(driver.edge.a, driver.edge.b)
    frac = driver.progress * driver.config.cm_per_sec / e.length
    pair = (driver.edge.a, driver.edge.b)
    if pair == ("S", "LR") and frac >= 0.5:                 # 계단
        r["front_mm"] = 150
    if pair == ("X", "UL") and 0.35 <= frac <= 0.65:        # 좁은 통로 (220mm)
        r.update(left_mm=60, right_mm=60, width_mm=220)
    if pair == ("UR", "G") and 0.3 <= frac <= 0.7:          # 완만한 경사로
        r["slope_deg"] = slope_on_ramp
    return r


def _run(driver, limit=4000):
    t, cmds = 0.0, []
    for _ in range(limit):
        cmds.append(driver.step(t, _sim_reading(driver), lambda: 0.0))
        t += DT
        if driver.phase in (Phase.DONE, Phase.FAILED):
            break
    return cmds


def test_detours_around_stairs_and_narrow_passage():
    d = DetourDriver(config=DetourConfig(cm_per_sec=10, deg_per_sec=90))
    _run(d)
    assert d.phase == Phase.DONE
    assert d.trace == ["S", "S", "LL", "X", "X", "UR", "G"]
    assert [(b["from"], b["to"]) for b in d.blocked] == [("S", "LR"), ("X", "UL")]
    assert d.blocked[0]["reason"] == "계단·장애물"
    assert d.blocked[1]["reason"].startswith("폭 22cm")


def test_steep_ramp_blocks_route_when_over_limit():
    d = DetourDriver(config=DetourConfig(cm_per_sec=10, max_slope_deg=5.0))
    t = 0.0
    for _ in range(6000):
        d.step(t, _sim_reading(d, slope_on_ramp=9.0), lambda: 0.0)
        t += DT
        if d.phase in (Phase.DONE, Phase.FAILED):
            break
    assert d.phase == Phase.FAILED          # 계단·좁은 길·급경사로 모든 길이 막힘
    assert ("UR", "G") in [(b["from"], b["to"]) for b in d.blocked]


def test_uturn_spins_in_place_and_ai_steers_both_ways():
    d = DetourDriver(config=DetourConfig(cm_per_sec=10, deg_per_sec=90, drive_speed=30, angle_gain=1.0))
    left, right = d.step(0.0, _sim_reading(d), lambda: 10.0)
    assert (left, right) == (20, 40)       # 오른쪽 바퀴가 빠르면 왼쪽으로 돈다 (gi.py 와 같은 규칙)
    cmds = _run(d)
    spins = [c for c in cmds if c[0] == -c[1] and c[0] != 0]
    assert spins, "되돌아갈 때 제자리 회전이 있어야 한다"


def test_stale_sensor_stops_and_resumes():
    d = DetourDriver()
    assert d.step(0.0, {"age": 5.0}, lambda: 0.0) == (0, 0)
    assert d.phase == Phase.WAIT_SENSOR
    assert d.step(0.05, None, lambda: 0.0) == (0, 0)
    out = d.step(0.10, _sim_reading(d), lambda: 0.0)
    assert d.phase == Phase.DRIVE and out != (0, 0)




def test_cover_blocked_front_reading_is_ignored():
    """커버 때문에 3cm 로 읽혀도 계단으로 보지 않는다."""
    d = DetourDriver(config=DetourConfig(cm_per_sec=10))
    r = _sim_reading(d)
    r["front_mm"] = 30
    d.step(0.0, r, lambda: 0.0)
    d.step(0.1, r, lambda: 0.0)
    assert d.phase == Phase.DRIVE and not d.blocked
