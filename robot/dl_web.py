import os
import re
import sys
import shutil
import subprocess
import threading
import uuid
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ROOT / "data" / "training_sessions"
LOCK = threading.Lock()

process = None
run_dir = None
log_path = None

PATTERN = re.compile(
    r"\[ *(\d+)/ *(\d+)\]\s+train_loss:\s+([\d.eE+-]+)"
    r"\s+valid_loss:\s+([\d.eE+-]+)"
)

def datasets():
    result = {"furi": ROOT / "furi"}

    for path in SESSIONS.glob("*/dl_compatible"):
        result[path.parent.name] = path

    return {
        key: path for key, path in result.items()
        if path.is_dir()
    }

def busy():
    return process is not None and process.poll() is None

def start(dataset, epochs):
    global process, run_dir, log_path

    with LOCK:
        if busy():
            raise ValueError("이미 학습 중입니다.")

        if type(epochs) is not int or not 1 <= epochs <= 300:
            raise ValueError("Epoch 설정을 확인하세요.")

        sources = datasets()
        if dataset not in sources:
            raise ValueError("데이터셋을 찾을 수 없습니다.")

        name = "dlrun_" + uuid.uuid4().hex[:12]
        run_dir = ROOT / name
        run_dir.mkdir()

        count = 0

        for image in sources[dataset].glob("*.png"):
            if not re.fullmatch(
                r"P\d+__[+-]\d{2}\.png", image.name
            ):
                continue

            frame = cv2.imread(str(image))
            if frame is None or frame.shape != (66, 200, 3):
                continue

            shutil.copy2(image, run_dir / image.name)
            count += 1

        if count < 30:
            raise ValueError("정상 학습 이미지가 30장 이상 필요합니다.")

        log_path = run_dir / "training.log"

        env = os.environ.copy()
        env["DL_HEADLESS"] = "1"
        env["DL_EPOCHS"] = str(epochs)

        with log_path.open("w") as log:
            process = subprocess.Popen(
                [sys.executable, "-u", "dl.py", name],
                cwd=str(ROOT),
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True
            )

        return {"run": name, "images": count}

def stop():
    with LOCK:
        if busy():
            process.terminate()
        return {"stopping": True}

def status():
    history = []
    log_text = ""

    if log_path and log_path.exists():
        log_text = log_path.read_text(errors="replace")

        for match in PATTERN.finditer(log_text):
            history.append({
                "epoch": int(match[1]),
                "total": int(match[2]),
                "train_loss": float(match[3]),
                "val_loss": float(match[4])
            })

    return {
        "running": busy(),
        "run": run_dir.name if run_dir else None,
        "exit_code": process.poll() if process else None,
        "history": history,
        "log": log_text[-5000:],
        "datasets": [
            {
                "id": key,
                "count": len(list(path.glob("*.png")))
            }
            for key, path in datasets().items()
        ]
    }
