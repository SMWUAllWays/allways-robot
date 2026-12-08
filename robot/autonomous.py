import json
import pickle
import torch
import torch.nn as nn
import numpy as np
import cv2 as cv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from robot.detour import DetourConfig, DetourDriver, Phase
from robot import route_survey

# ar.py 와 같은 값 ------------------------------------------------------------------
ANGLE_GAIN = 0.8                 # ar.py ANGLE_GAIN
# 전방 센서 커버가 센서를 가려서 항상 약 30mm 로 읽히는 동안은 꺼 둔다 (2026-12-08).
# 커버에 센서 구멍을 낸 뒤 True 로 바꾸면 ar.py 처럼 가까우면 잠시 멈추고 치우면 다시 달린다.
FRONT_STOP_ENABLED = False
FRONT_MIN_VALID_MM = 40          # 이보다 가까운 값은 커버에 가려진 값으로 보고 무시
STOP_DISTANCE_MM = 110           # ar.py STOP_DISTANCE (이 거리 안이면 잠시 정지)
RESTART_SEC = 1.0                # 장애물이 사라진 뒤 다시 출발까지 (ar.py RESTART_NUM 33 프레임 ≈ 1초)
DEFAULT_WINDOW = (0, 639, 246, 459)   # gi.py / ar.py 기본 트랙 윈도우 (XL, XR, YU, YD)

class NvidiaModel(nn.Module):
    def __init__(self):
        super(NvidiaModel, self).__init__()
        # elu=Expenential Linear Unit, similar to leaky Relu
        # skipping 1st hiddel layer (nomralization layer), as we have normalized the data
        # Convolution Layers
        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=24, kernel_size=(5, 5), stride=(2, 2)),
            nn.ELU(inplace=True),
            nn.Conv2d(in_channels=24, out_channels=36, kernel_size=(5, 5), stride=(2, 2)),
            nn.ELU(inplace=True),
            nn.Conv2d(in_channels=36, out_channels=48, kernel_size=(5, 5), stride=(2, 2)),
            nn.ELU(inplace=True),
            nn.Conv2d(in_channels=48, out_channels=64, kernel_size=(3, 3)),
            nn.ELU(inplace=True),
            nn.Dropout(0.2),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=(3, 3)),
            nn.ELU(inplace=True)
        )
        # Fully Connected Layers
        self.layer2 = nn.Sequential(
            # nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(in_features=18 * 64, out_features=100),
            nn.ELU(inplace=True),
            nn.Linear(in_features=100, out_features=50),
            nn.ELU(inplace=True),
            nn.Linear(in_features=50, out_features=10),
            nn.ELU(inplace=True)
        )
        # Output Layer
        self.layer3 = nn.Sequential(
            nn.Linear(in_features=10, out_features=1)
        )
    def forward(self, x):
        x = self.layer1(x)
        #x = x.view(x.shape[0], -1)
        x = x.reshape(x.shape[0], -1)
        x = self.layer2(x)
        x = self.layer3(x)
        return x

def _model_folders():
    """dl.py 는 <폴더>/_<폴더>_model_check.pt 로 저장한다 (RealVNC 로 만든 폴더 포함)."""
    seen = set()
    for folder in [ROOT / "furi", *sorted(ROOT.glob("dlrun_*")), *sorted(p for p in ROOT.iterdir() if p.is_dir())]:
        if folder in seen or folder.name.startswith("."):
            continue
        seen.add(folder)
        if (folder / f"_{folder.name}_model_check.pt").is_file():
            yield folder


def available_models():
    models = []
    for folder in _model_folders():
        path = folder / f"_{folder.name}_model_check.pt"
        metadata = {}
        metadata_path = folder / "metadata.json"
        if metadata_path.is_file():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        models.append({
            "id": folder.name,
            "name": metadata.get("model_name", folder.name),
            "path": str(path),
            "window": list(load_window(folder)),
        })
    return models


def load_window(folder):
    """ar.py 처럼 <폴더>/_<폴더>_track.pickle 의 트랙 윈도우를 읽는다. 없으면 기본값."""
    path = Path(folder) / f"_{Path(folder).name}_track.pickle"
    if path.is_file():
        try:
            with open(path, "rb") as f:
                d = pickle.load(f)
            xl, xr, yu, yd = (int(v) for v in d[:4])
            if 0 <= xl < xr <= 640 and 0 <= yu < yd <= 480:
                return xl, xr, yu, yd
        except Exception:
            pass
    return DEFAULT_WINDOW


def road_image(frame, window):
    """ar.py 와 같은 전처리: 트랙 윈도우 자르기 → 200x66 → YUV → 가우시안."""
    xl, xr, yu, yd = window
    image = frame[yu:yd, xl:xr]
    image = cv.resize(image, (200, 66))
    image = cv.cvtColor(image, cv.COLOR_BGR2YUV)
    return cv.GaussianBlur(image, (3, 3), 0)


def load_model(model_id):
    models = {
        item["id"]: item["path"]
        for item in available_models()
    }

    if model_id not in models:
        raise ValueError("학습된 모델을 찾을 수 없습니다.")

    model = NvidiaModel().to("cpu")

    model.load_state_dict(
        torch.load(
            models[model_id],
            map_location="cpu"
        )
    )

    model.eval()
    return model


def predict_steering(model, road_image):
    if road_image is None:
        raise ValueError("카메라 이미지가 없습니다.")

    if road_image.shape != (66, 200, 3):
        raise ValueError("이미지 크기가 올바르지 않습니다.")

    x = torch.from_numpy(
        road_image.copy()
    ).float() / 255.0

    x = x.permute(2, 0, 1).unsqueeze(0)

    with torch.no_grad():
        prediction = float(model(x).item())

    if not np.isfinite(prediction):
        raise ValueError("유효하지 않은 조향 예측값입니다.")

    return prediction


def calculate_motor_speed(prediction, speed=35):
    """ar.py 와 같다: 안쪽 바퀴가 뒤로 돌 수 있어야 급커브를 돈다 (0 이하로 자르지 않음)."""
    angle = int(prediction * ANGLE_GAIN)
    left = max(-100, min(100, speed - angle))
    right = max(-100, min(100, speed + angle))
    return left, right

import threading
import time

LOCK = threading.RLock()

STATE = {
    "active": False,
    "model_id": None,
    "speed": 35,
    "window": list(DEFAULT_WINDOW),
    "hold_until": 0.0,
    "detour": False,
    "nav": None,
    "prediction": None,
    "reason": "주행 대기",
    "heartbeat": 0.0
}

MODEL = None
OWNER = None
NAV = None          # 막힌 길 우회를 켜면 DetourDriver


def status():
    with LOCK:
        out = dict(STATE)
        out["nav"] = NAV.status() if NAV is not None else None
        return out


DETOUR_FIELDS = ("cm_per_sec", "deg_per_sec", "stop_front_mm", "min_width_mm", "max_slope_deg", "turn_speed")


def start(model_id, speed, owner, detour=False, **calibration):
    global MODEL, OWNER, NAV

    with LOCK:
        if STATE["active"]:
            raise ValueError("이미 자율주행 중입니다.")

        if type(speed) is not int or not 20 <= speed <= 60:
            raise ValueError("속도는 20~60 사이로 설정하세요 (ar.py 기본 35).")

        if not isinstance(owner, str) or len(owner) < 16:
            raise ValueError("브라우저 연결을 확인하세요.")

        MODEL = load_model(model_id)
        OWNER = owner
        window = load_window(Path(dict((m["id"], m["path"]) for m in available_models())[model_id]).parent)

        NAV = None
        if detour:
            cfg = DetourConfig(drive_speed=speed, angle_gain=ANGLE_GAIN)
            for key in DETOUR_FIELDS:
                value = calibration.get(key)
                if value is None:
                    continue
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
                    raise ValueError(f"{key} 값이 올바르지 않습니다.")
                setattr(cfg, key, type(getattr(cfg, key))(value))
            NAV = DetourDriver(start="S", goal="G", config=cfg)

        STATE.update(
            active=True,
            model_id=model_id,
            speed=speed,
            prediction=None,
            heartbeat=time.monotonic(),
            window=list(window),
            hold_until=0.0,
            detour=bool(detour),
            reason="자율주행 중 · 막힌 길 우회" if detour else "자율주행 중"
        )

        return status()


def heartbeat(owner):
    with LOCK:
        if STATE["active"] and owner == OWNER:
            STATE["heartbeat"] = time.monotonic()


def stop(reason="주행 종료"):
    with LOCK:
        STATE.update(
            active=False,
            prediction=None,
            reason=reason
        )
        return status()


def drive(frame, sensor):
    """gi.py 가 매 프레임 호출. frame 은 카메라 원본(640x480). 꺼져 있으면 None."""
    with LOCK:
        if not STATE["active"]:
            return None

        if time.monotonic() - STATE["heartbeat"] > 2:
            stop("브라우저 연결 끊김")
            return 0, 0

        now = time.monotonic()
        if NAV is not None:
            return _drive_detour(frame, sensor, now)
        if FRONT_STOP_ENABLED:
            reading = (sensor or {}).get("reading") or {}
            front = reading.get("front_mm")
            measured_at = reading.get("measured_at")
            sensor_ok = (
                (sensor or {}).get("connected")
                and isinstance(measured_at, (int, float))
                and 0 <= time.time() - measured_at <= 1
            )
            if not sensor_ok:
                STATE["reason"] = "센서 값 대기 중 (일시 정지)"
                return 0, 0
            # ar.py 처럼 가까우면 잠시 멈추고, 치우면 다시 달린다 (자율주행은 끄지 않음)
            if (isinstance(front, (int, float)) and np.isfinite(front)
                    and FRONT_MIN_VALID_MM <= front < STOP_DISTANCE_MM):
                STATE["hold_until"] = now + RESTART_SEC
            if now < STATE["hold_until"]:
                STATE["reason"] = f"전방 장애물 {front:.0f}mm · 일시 정지"
                return 0, 0

        try:
            image = road_image(frame, STATE["window"])
            prediction = predict_steering(MODEL, image)
            STATE["prediction"] = prediction
            STATE["reason"] = "자율주행 중"
            return calculate_motor_speed(prediction, STATE["speed"])

        except Exception as exc:
            stop(str(exc))
            return 0, 0


def _drive_detour(frame, sensor, now):
    """막힌 길 우회 모드 (LOCK 을 잡은 상태에서 호출)."""
    reading = None
    if (sensor or {}).get("connected"):
        reading = dict((sensor or {}).get("reading") or {})
        measured_at = reading.get("measured_at")
        if isinstance(measured_at, (int, float)):
            reading["age"] = time.time() - measured_at
    image = road_image(frame, STATE["window"])

    def ai_angle():
        prediction = predict_steering(MODEL, image)
        STATE["prediction"] = prediction
        return prediction

    try:
        left, right = NAV.step(now, reading, ai_angle)
    except Exception as exc:
        stop(str(exc))
        return 0, 0
    mark = (len(NAV.trace), len(NAV.blocked))
    if mark != STATE.get("survey_mark"):          # 길 하나를 다 달렸거나 막힘을 찾으면 경로 추천 지도에 저장
        STATE["survey_mark"] = mark
        try:
            route_survey.record_from_known(NAV.known)
        except OSError as exc:
            print(f"[autonomous] 경로 지도 저장 실패: {exc}")
    STATE["reason"] = f"우회 주행 · {NAV.phase.value}"
    if NAV.phase in (Phase.DONE, Phase.FAILED):
        stop("목적지 도착" if NAV.phase == Phase.DONE else "갈 수 있는 길이 없음")
        return 0, 0
    return left, right
