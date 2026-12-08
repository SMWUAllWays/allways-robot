import pytest

from robot import route_survey
from robot.detour import DetourConfig, DetourDriver, Phase


@pytest.fixture(autouse=True)
def tmp_store(tmp_path, monkeypatch):
    monkeypatch.setattr(route_survey, "STORE", tmp_path / "route_survey.json")


def test_empty_map_is_all_unknown_and_says_so():
    r = route_survey.recommend("wheelchair")
    assert r["route"] and r["unknown_on_route"]
    assert all(e["status"] == "unknown" for e in r["edges"])
    assert r["message"] == "미측정 구간이 포함된 경로입니다"


def test_example_data_gives_different_route_per_user():
    route_survey.load_example()
    assert route_survey.recommend("wheelchair")["route"] == ["S", "LL", "X", "UR", "G"]
    assert route_survey.recommend("walker")["route"] == ["S", "LL", "X", "UL", "G"]     # 경사 4° 피함, 폭 18cm 는 통과
    assert route_survey.recommend("general")["route"][:2] == ["S", "LR"]               # 계단 상관없음
    r = route_survey.recommend("wheelchair")
    assert r["has_example"] and r["example_on_route"]
    assert r["message"] == "예시 데이터가 포함된 경로입니다"


def test_no_route_when_everything_blocked():
    route_survey.load_example()
    r = route_survey.recommend("wheelchair", "S", "G")
    blocked = {e["id"]: e["reason"] for e in r["edges"] if e["status"] == "blocked"}
    assert blocked["LR-S"] == "계단" and "폭" in blocked["UL-X"]


def _drive_sim():
    """시뮬레이션 주행: 계단 S→LR, 좁은 길 X→UL."""
    d = DetourDriver(config=DetourConfig(cm_per_sec=10, deg_per_sec=90))
    t = 0.0
    for _ in range(6000):
        r = {"age": 0.1, "front_mm": 900, "left_mm": 120, "right_mm": 120, "width_mm": 340, "slope_deg": 0.0}
        if d.phase == Phase.DRIVE and d.edge and (d.edge.a, d.edge.b) == ("S", "LR") and d.progress > 2:
            r["front_mm"] = 150
        if d.phase == Phase.DRIVE and d.edge and (d.edge.a, d.edge.b) == ("X", "UL") and d.progress > 1:
            r["width_mm"] = 180
        d.step(t, r, lambda: 0.0)
        t += 0.05
        if d.phase in (Phase.DONE, Phase.FAILED):
            break
    return d


def test_robot_measurements_replace_example_and_drive_recommendation():
    route_survey.load_example()
    d = _drive_sim()
    assert d.phase == Phase.DONE
    assert route_survey.record_from_known(d.known) > 0
    s = route_survey.survey()
    by = {e["id"]: e for e in s["edges"]}
    assert by["LR-S"]["source"] == "robot" and by["LR-S"]["stairs"] is True
    assert by["UL-X"]["source"] == "robot" and by["UL-X"]["min_width_cm"] == 18.0
    assert by["G-UL"]["source"] == "example"            # 로봇이 안 간 길은 예시 그대로
    r = route_survey.recommend("wheelchair")
    assert r["route"] == ["S", "LL", "X", "UR", "G"]
    assert r["example_on_route"] == []     # 추천 경로는 로봇이 실제로 달린 길


def test_robot_only_map_without_example():
    d = _drive_sim()
    route_survey.record_from_known(d.known)
    r = route_survey.recommend("wheelchair")
    assert r["route"] == ["S", "LL", "X", "UR", "G"]
    assert r["unknown_on_route"] == [] and r["example_on_route"] == []
    assert r["message"] == "로봇이 측정한 길로만 이어진 경로입니다"
    assert not r["has_example"]


def test_bad_profile_rejected():
    with pytest.raises(ValueError):
        route_survey.recommend("rocket")
