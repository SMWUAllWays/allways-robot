"""웹 자율주행(robot/autonomous.py)이 ar.py 와 같은 입력·같은 출력을 내는지 확인한다."""
import pickle
import time

import cv2 as cv
import numpy as np
import pytest
import torch

from robot import autonomous


def _ar_py_motor(model, frame, window, speed=35, gain=0.8):
    """ar.py 의 처리 순서를 그대로 옮긴 기준값."""
    xl, xr, yu, yd = window
    view = np.zeros((480, 800, 3), np.uint8)
    view[0:480, 80:720] = frame[0:480, 0:640]
    image = view[yu:yd, xl + 80:xr + 80]
    image = cv.resize(image, (200, 66))
    image = cv.cvtColor(image, cv.COLOR_BGR2YUV)
    image = cv.GaussianBlur(image, (3, 3), 0)
    x = torch.Tensor(np.asarray([image / 255])).permute(0, 3, 1, 2)
    model.eval()
    with torch.no_grad():
        angle = int(model(x)[0] * gain)
    ml, mr = speed - angle, speed + angle
    return max(-100, min(100, ml)), max(-100, min(100, mr))


@pytest.fixture
def trained_folder(tmp_path, monkeypatch):
    torch.manual_seed(0)
    net = autonomous.NvidiaModel()
    with torch.no_grad():                      # 조향값이 크게 나오도록 출력층 키우기
        net.layer3[0].weight.mul_(400.0)
        net.layer3[0].bias.fill_(60.0)
    folder = tmp_path / "mat8"
    folder.mkdir()
    torch.save(net.state_dict(), folder / "_mat8_model_check.pt")
    with open(folder / "_mat8_track.pickle", "wb") as f:   # RealVNC gi.py 에서 바꾼 트랙 윈도우
        pickle.dump([40, 600, 300, 440, False, False, 123], f)
    monkeypatch.setattr(autonomous, "ROOT", tmp_path)
    net.eval()
    yield net
    autonomous.stop("테스트 종료")


def _sensor(front=900):
    return {"connected": True, "reading": {"front_mm": front, "measured_at": time.time()}}


def test_window_is_loaded_from_track_pickle(trained_folder):
    models = autonomous.available_models()
    assert [m["id"] for m in models] == ["mat8"]
    assert models[0]["window"] == [40, 600, 300, 440]


def test_web_drive_matches_ar_py_exactly(trained_folder):
    autonomous.start("mat8", 35, "x" * 20)
    rng = np.random.default_rng(1)
    for _ in range(20):
        frame = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
        expected = _ar_py_motor(trained_folder, frame, (40, 600, 300, 440))
        assert autonomous.drive(frame, _sensor()) == expected


def test_sharp_turn_can_reverse_inner_wheel_like_ar_py():
    assert autonomous.calculate_motor_speed(80.0, 35) == (-29, 99)   # 35∓64
    assert autonomous.calculate_motor_speed(-80.0, 35) == (99, -29)


def test_front_stop_is_off_while_cover_blocks_sensor(trained_folder):
    """커버 때문에 3cm 로 읽혀도 주행은 계속된다 (FRONT_STOP_ENABLED = False)."""
    assert autonomous.FRONT_STOP_ENABLED is False
    autonomous.start("mat8", 35, "w" * 20)
    frame = np.zeros((480, 640, 3), np.uint8)
    assert autonomous.drive(frame, _sensor(front=30)) != (0, 0)
    assert autonomous.drive(frame, {"connected": False}) != (0, 0)


def test_obstacle_pauses_then_resumes_when_enabled(trained_folder, monkeypatch):
    monkeypatch.setattr(autonomous, "FRONT_STOP_ENABLED", True)
    autonomous.start("mat8", 35, "y" * 20)
    frame = np.zeros((480, 640, 3), np.uint8)
    assert autonomous.drive(frame, _sensor(front=30)) != (0, 0)      # 커버 값(40mm 미만)은 무시
    assert autonomous.drive(frame, _sensor(front=80)) == (0, 0)      # 진짜 장애물은 대기
    assert autonomous.status()["active"]
    t = time.monotonic()
    monkeypatch.setattr(autonomous.time, "monotonic", lambda: t + 1.5)
    autonomous.heartbeat("y" * 20)
    assert autonomous.drive(frame, _sensor(front=900)) != (0, 0)


def test_web_detour_mode_records_blocked_edge_and_replans(trained_folder, monkeypatch, tmp_path):
    """웹 자율주행에서 '막힌 길 우회'를 켜면 계단에서 되돌아가 다른 길로 가고, 경로 추천 지도에 기록된다."""
    from robot.detour import Phase
    from robot import route_survey
    monkeypatch.setattr(route_survey, "STORE", tmp_path / "route_survey.json")
    clock = [1000.0]
    monkeypatch.setattr(autonomous.time, "monotonic", lambda: clock[0])
    autonomous.start("mat8", 35, "d" * 20, detour=True, cm_per_sec=10, deg_per_sec=90, stop_front_mm=200)
    frame = np.zeros((480, 640, 3), np.uint8)
    nav = autonomous.NAV
    for _ in range(4000):
        front = 900
        if nav.phase == Phase.DRIVE and (nav.edge.a, nav.edge.b) == ("S", "LR"):
            if nav.progress * 10 >= 27:
                front = 150                      # 계단
        autonomous.heartbeat("d" * 20)
        autonomous.drive(frame, _sensor(front=front))
        clock[0] += 0.05
        if not autonomous.status()["active"]:
            break
    st = autonomous.status()
    assert st["reason"] == "목적지 도착"
    assert [(b["from"], b["to"]) for b in st["nav"]["blocked"]] == [("S", "LR")]
    assert st["nav"]["trace"][:3] == ["S", "S", "LL"] and st["nav"]["trace"][-1] == "G"
    by = {e["id"]: e for e in route_survey.survey()["edges"]}
    assert by["LR-S"]["stairs"] is True and by["LR-S"]["source"] == "robot"
    assert route_survey.recommend("wheelchair")["route"][:2] == ["S", "LL"]
