import json
import os
import pickle
import numpy as np
import cv2 as cv
from pathlib import Path

try:
    import torch
    import torch.nn as nn
except ModuleNotFoundError:
    torch = None
    nn = None

ROOT = Path(__file__).resolve().parents[1]

# ar.py 와 같은 값 ------------------------------------------------------------------
ANGLE_GAIN = 0.8                 # ar.py ANGLE_GAIN
MIN_FORWARD_PWM = 20             # 자동 주행 중 안쪽 바퀴가 멈추거나 역회전하지 않게 유지
FRONT_STOP_ENABLED = True
FRONT_MIN_VALID_MM = 30          # distance.py의 유효 측정 하한과 동일
STOP_DISTANCE_MM = 110           # ar.py STOP_DISTANCE (이 거리 안이면 잠시 정지)
RESTART_SEC = 1.0                # 장애물이 사라진 뒤 다시 출발까지 (ar.py RESTART_NUM 33 프레임 ≈ 1초)
DEFAULT_WINDOW = (0, 639, 246, 459)   # gi.py / ar.py 기본 트랙 윈도우 (XL, XR, YU, YD)

if nn is not None:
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
            self.layer2 = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(in_features=18 * 64, out_features=100),
                nn.ELU(inplace=True),
                nn.Linear(in_features=100, out_features=50),
                nn.ELU(inplace=True),
                nn.Linear(in_features=50, out_features=10),
                nn.ELU(inplace=True)
            )
            self.layer3 = nn.Sequential(nn.Linear(in_features=10, out_features=1))

        def forward(self, x):
            x = self.layer1(x)
            x = x.reshape(x.shape[0], -1)
            x = self.layer2(x)
            return self.layer3(x)
else:
    class NvidiaModel:
        """Placeholder so the camera dashboard can run without PyTorch installed."""
        pass

def _model_roots():
    configured = os.environ.get("ALLWAYS_MODEL_ROOTS", "")
    roots = [Path(item).expanduser() for item in configured.split(os.pathsep) if item.strip()]
    # 기존 RealVNC ar.py 모델은 ~/aicar/<트랙>/ 에 저장됩니다.
    roots.extend((ROOT.parent / "aicar", ROOT))
    seen = set()
    for root in roots:
        resolved = root.resolve()
        if resolved not in seen:
            seen.add(resolved)
            yield resolved


def _model_folders():
    """기존 aicar 모델 폴더와 대시보드 안의 dl.py 모델 폴더를 찾습니다."""
    seen_names = set()
    for root in _model_roots():
        if not root.is_dir():
            continue
        folders = [root / "furi", *sorted(root.glob("dlrun_*"))]
        folders.extend(sorted(path for path in root.iterdir() if path.is_dir()))
        for folder in folders:
            if folder.name.startswith(".") or folder.name in seen_names:
                continue
            if (folder / f"_{folder.name}_model_check.pt").is_file():
                seen_names.add(folder.name)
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
    if torch is None:
        raise ValueError("자율주행 모델을 실행하려면 현재 Python 환경에 PyTorch가 필요합니다.")

    models = {
        item["id"]: item["path"]
        for item in available_models()
    }

    if model_id not in models:
        raise ValueError("학습된 모델을 찾을 수 없습니다.")

    model = NvidiaModel().to("cpu")
    try:
        model.load_state_dict(torch.load(models[model_id], map_location="cpu"))
    except Exception as exc:
        raise ValueError(f"모델 파일을 불러오지 못했습니다: {exc}") from exc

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
    """모델 조향을 적용하되 자동 주행에서는 양쪽 바퀴를 전진 상태로 유지한다."""
    angle = int(prediction * ANGLE_GAIN)
    max_steer = max(0, speed - MIN_FORWARD_PWM)
    angle = max(-max_steer, min(max_steer, angle))
    left = max(MIN_FORWARD_PWM, min(100, speed - angle))
    right = max(MIN_FORWARD_PWM, min(100, speed + angle))
    return left, right

import threading
import time

LOCK = threading.RLock()

STATE = {
    "active": False,
    "diagnostic": False,
    "model_id": None,
    "speed": 35,
    "window": list(DEFAULT_WINDOW),
    "hold_until": 0.0,
    "prediction": None,
    "inference_count": 0,
    "motor_command": [0, 0],
    "reason": "주행 대기",
    "safety_status": "idle",
    "heartbeat": 0.0
}

MODEL = None
OWNER = None


def status():
    with LOCK:
        return dict(STATE)


def start(model_id, speed, owner, diagnostic=False):
    global MODEL, OWNER

    with LOCK:
        if STATE["active"]:
            raise ValueError("이미 자율주행 중입니다.")

        if type(speed) is not int or not 35 <= speed <= 60:
            raise ValueError("속도는 35~60 사이로 설정하세요 (ar.py 기본 35).")

        if not isinstance(owner, str) or len(owner) < 16:
            raise ValueError("브라우저 연결을 확인하세요.")
        if type(diagnostic) is not bool:
            raise ValueError("진단 모드 설정이 올바르지 않습니다.")

        MODEL = load_model(model_id)
        OWNER = owner
        window = load_window(Path(dict((m["id"], m["path"]) for m in available_models())[model_id]).parent)

        STATE.update(
            active=True,
            diagnostic=diagnostic,
            model_id=model_id,
            speed=speed,
            prediction=None,
            inference_count=0,
            motor_command=[0, 0],
            heartbeat=time.monotonic(),
            window=list(window),
            hold_until=0.0,
            reason=("AI 추론 진단 중 · 모터 출력 0 고정" if diagnostic else "전방 센서 확인 중"),
            safety_status=("diagnostic" if diagnostic else "checking")
        )

        return status()


def heartbeat(owner):
    with LOCK:
        if STATE["active"] and owner == OWNER:
            STATE["heartbeat"] = time.monotonic()


def stop(reason="주행 종료", safety_status="stopped"):
    with LOCK:
        STATE.update(
            active=False,
            diagnostic=False,
            prediction=None,
            motor_command=[0, 0],
            reason=reason,
            safety_status=safety_status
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
        diagnostic = STATE["diagnostic"]
        if FRONT_STOP_ENABLED and not diagnostic:
            reading = (sensor or {}).get("reading") or {}
            front = reading.get("front_mm")
            measured_at = reading.get("measured_at")
            sensor_ok = (
                (sensor or {}).get("connected")
                and isinstance(measured_at, (int, float))
                and 0 <= time.time() - measured_at <= 1
            )
            if not sensor_ok:
                STATE.update(
                    prediction=None,
                    motor_command=[0, 0],
                    reason="전방 센서 연결 또는 새 측정값 확인 필요 · 정지",
                    safety_status="sensor_error",
                )
                return 0, 0

            if (isinstance(front, bool) or not isinstance(front, (int, float))
                    or not np.isfinite(front) or front < FRONT_MIN_VALID_MM):
                value = f"{front:.0f}mm" if isinstance(front, (int, float)) and np.isfinite(front) else "오류"
                STATE.update(
                    prediction=None,
                    motor_command=[0, 0],
                    reason=f"전방 센서값 {value} · 가림/설치 확인 필요 · 정지",
                    safety_status="sensor_error",
                )
                return 0, 0

            if front < STOP_DISTANCE_MM:
                STATE["hold_until"] = now + RESTART_SEC
            if now < STATE["hold_until"]:
                if front < STOP_DISTANCE_MM:
                    reason = f"전방 장애물 {front:.0f}mm · 정지"
                    safety_status = "obstacle"
                else:
                    reason = "장애물 제거됨 · 1초 안전 대기"
                    safety_status = "clearance"
                STATE.update(prediction=None, motor_command=[0, 0], reason=reason, safety_status=safety_status)
                return 0, 0

        try:
            image = road_image(frame, STATE["window"])
            prediction = predict_steering(MODEL, image)
            STATE["prediction"] = prediction
            STATE["inference_count"] += 1
            if diagnostic:
                STATE["motor_command"] = [0, 0]
                STATE["reason"] = "AI 추론 정상 · 조향값 확인 중 · 모터 출력 0 고정"
                STATE["safety_status"] = "diagnostic"
                return 0, 0
            STATE["reason"] = "자율주행 중"
            STATE["safety_status"] = "clear"
            command = calculate_motor_speed(prediction, STATE["speed"])
            STATE["motor_command"] = list(command)
            return command

        except Exception as exc:
            stop(f"추론 오류 · 정지: {exc}", safety_status="error")
            return 0, 0
