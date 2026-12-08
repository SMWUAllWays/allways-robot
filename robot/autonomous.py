import json
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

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

def available_models():
    models = []

    folders = [ROOT / "furi"]
    folders += sorted(ROOT.glob("dlrun_*"))

    for folder in folders:
        path = folder / f"_{folder.name}_model_check.pt"

        if path.is_file():
            metadata = {}
            metadata_path = folder / "metadata.json"

            if metadata_path.is_file():
                try:
                    metadata = json.loads(
                        metadata_path.read_text(encoding="utf-8")
                    )
                except (OSError, ValueError):
                    pass

            models.append({
                "id": folder.name,
                "name": metadata.get("model_name", folder.name),
                "path": str(path)
            })

    return models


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
    angle = int(prediction * 0.8)

    left = max(0, min(50, speed - angle))
    right = max(0, min(50, speed + angle))

    return left, right

import threading
import time

LOCK = threading.RLock()

STATE = {
    "active": False,
    "model_id": None,
    "speed": 25,
    "prediction": None,
    "reason": "주행 대기",
    "heartbeat": 0.0
}

MODEL = None
OWNER = None


def status():
    with LOCK:
        return dict(STATE)


def start(model_id, speed, owner):
    global MODEL, OWNER

    with LOCK:
        if STATE["active"]:
            raise ValueError("이미 자율주행 중입니다.")

        if type(speed) is not int or not 20 <= speed <= 35:
            raise ValueError("속도는 20~35 사이로 설정하세요.")

        if not isinstance(owner, str) or len(owner) < 16:
            raise ValueError("브라우저 연결을 확인하세요.")

        MODEL = load_model(model_id)
        OWNER = owner

        STATE.update(
            active=True,
            model_id=model_id,
            speed=speed,
            prediction=None,
            heartbeat=time.monotonic(),
            reason="자율주행 중"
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


def drive(road_image, sensor):
    with LOCK:
        if not STATE["active"]:
            return None

        if time.monotonic() - STATE["heartbeat"] > 2:
            stop("브라우저 연결 끊김")
            return 0, 0

        reading = sensor.get("reading") or {}
        front = reading.get("front_mm")
        measured_at = reading.get("measured_at")

        if (
            not sensor.get("connected")
            or not isinstance(front, (int, float))
            or not np.isfinite(front)
            or front <= 0
            or not isinstance(measured_at, (int, float))
            or not 0 <= time.time() - measured_at <= 1
        ):
            stop("센서 측정 상태 확인 필요")
            return 0, 0

        if front <= 300:
            stop("전방 장애물 감지")
            return 0, 0

        try:
            prediction = predict_steering(MODEL, road_image)
            STATE["prediction"] = prediction

            return calculate_motor_speed(
                prediction,
                STATE["speed"]
            )

        except Exception as exc:
            stop(str(exc))
            return 0, 0
