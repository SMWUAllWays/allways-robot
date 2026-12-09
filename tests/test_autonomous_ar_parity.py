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


def test_existing_aicar_models_are_discovered(tmp_path, monkeypatch):
    legacy_root = tmp_path / "aicar"
    folder = legacy_root / "furi2"
    folder.mkdir(parents=True)
    (folder / "_furi2_model_check.pt").write_bytes(b"checkpoint")
    monkeypatch.setattr(autonomous, "ROOT", tmp_path / "dashboard")
    monkeypatch.setenv("ALLWAYS_MODEL_ROOTS", str(legacy_root))

    assert [model["id"] for model in autonomous.available_models()] == ["furi2"]


def test_web_drive_matches_ar_py_exactly(trained_folder):
    autonomous.start("mat8", 35, "x" * 20)
    rng = np.random.default_rng(1)
    for _ in range(20):
        frame = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
        expected = _ar_py_motor(trained_folder, frame, (40, 600, 300, 440))
        assert autonomous.drive(frame, _sensor()) == expected
        assert autonomous.status()["motor_command"] == list(expected)
    assert autonomous.status()["inference_count"] == 20


def test_sharp_turn_can_reverse_inner_wheel_like_ar_py():
    assert autonomous.calculate_motor_speed(80.0, 35) == (-29, 99)   # 35∓64
    assert autonomous.calculate_motor_speed(-80.0, 35) == (99, -29)


def test_invalid_or_covered_front_sensor_fails_safe(trained_folder):
    """가림으로 보이는 값이나 연결 오류에서는 모터 출력을 막고 이유를 표시한다."""
    assert autonomous.FRONT_STOP_ENABLED is True
    autonomous.start("mat8", 35, "w" * 20)
    frame = np.zeros((480, 640, 3), np.uint8)
    assert autonomous.drive(frame, _sensor(front=30)) == (0, 0)
    assert autonomous.status()["safety_status"] == "sensor_error"
    assert "가림" in autonomous.status()["reason"]
    assert autonomous.drive(frame, {"connected": False}) == (0, 0)
    assert autonomous.status()["safety_status"] == "sensor_error"


def test_diagnostic_runs_inference_without_sensor_and_never_drives(trained_folder):
    autonomous.start("mat8", 35, "d" * 20, diagnostic=True)
    frame = np.zeros((480, 640, 3), np.uint8)

    assert autonomous.drive(frame, {"connected": False}) == (0, 0)
    state = autonomous.status()
    assert state["active"] is True
    assert state["diagnostic"] is True
    assert state["safety_status"] == "diagnostic"
    assert state["prediction"] is not None
    assert state["inference_count"] == 1
    assert state["motor_command"] == [0, 0]
    assert "모터 출력 0 고정" in state["reason"]


def test_obstacle_pauses_then_resumes_after_clearance(trained_folder, monkeypatch):
    autonomous.start("mat8", 35, "y" * 20)
    frame = np.zeros((480, 640, 3), np.uint8)
    assert autonomous.drive(frame, _sensor(front=80)) == (0, 0)
    assert autonomous.status()["active"]
    assert autonomous.status()["safety_status"] == "obstacle"
    assert autonomous.status()["motor_command"] == [0, 0]
    assert "80mm" in autonomous.status()["reason"]
    assert autonomous.drive(frame, _sensor(front=900)) == (0, 0)
    assert autonomous.status()["safety_status"] == "clearance"
    t = time.monotonic()
    monkeypatch.setattr(autonomous.time, "monotonic", lambda: t + 1.5)
    autonomous.heartbeat("y" * 20)
    assert autonomous.drive(frame, _sensor(front=900)) != (0, 0)
