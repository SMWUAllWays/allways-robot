"""Web dashboard, GI MJPEG stream, sensor telemetry, and guarded GI controls."""

from __future__ import annotations
from robot import dl_web, autonomous

import csv
import io
import json
import math
import re
import shutil
import threading
import tempfile
import time
import uuid
import zipfile
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import cv2


_FRAME_LOCK = threading.Lock()
_LATEST_JPEG = None
_WEB_ROOT = Path(__file__).resolve().parents[1] / "webapp"
_MODEL_ARCHIVE = next(_WEB_ROOT.parent.glob("*.zip"), None)
_BOUNDARY = b"allwaysframe"
_CONTROL_LOCK = threading.Lock()
_CONTROL = {
    "armed": False,
    "driving": False,
    "x": 400,
    "y": 400,
    "heartbeat": 0.0,
    "version": 0,
}
_STATUS_LOCK = threading.Lock()
_STATUS = {"connected": False, "error": "센서 연결 대기", "reading": None}
_INSPECTION_LOCK = threading.Lock()
_INSPECTION = {"active": False, "checkpoint": "", "started_at": None, "records": []}
_AUTONOMY_INSPECTION = False
_MAX_INSPECTION_RECORDS = 10000
_DATASET_ROOT = _WEB_ROOT.parent / "data" / "training_sessions"
_DATASET_LOCK = threading.Lock()
_DATASET = {"active": False, "session_id": None, "track_id": "", "started_at": None,
            "sample_count": 0, "last_error": None, "last_sample_at": 0.0}
_DATASET_CSV = None
_DATASET_WRITER = None
_DATASET_INTERVAL = 0.2
_MAX_DATASET_SAMPLES = 10000


def publish_frame(frame) -> None:
    """Encode the composed GI display once for all browser viewers."""
    global _LATEST_JPEG
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        return
    with _FRAME_LOCK:
        _LATEST_JPEG = encoded.tobytes()


def get_remote_control_state():
    """Read remote-control state, expiring it when the browser heartbeat stops."""
    with _CONTROL_LOCK:
        expired = (
            _CONTROL["driving"]
            and time.monotonic() - _CONTROL["heartbeat"] > 0.8
        )
        if expired:
            _CONTROL["armed"] = False
            _CONTROL["driving"] = False
            _CONTROL["version"] += 1
        return dict(_CONTROL)


def _finish_dataset_locked():
    global _DATASET_CSV, _DATASET_WRITER
    if _DATASET_CSV is not None:
        session_dir = _DATASET_ROOT / _DATASET["session_id"]
        _DATASET_CSV.flush()
        _DATASET_CSV.close()
        manifest = {
            "session_id": _DATASET["session_id"],
            "track_id": _DATASET["track_id"],
            "started_at": _DATASET["started_at"],
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "sample_count": _DATASET["sample_count"],
            "status": "complete",
            "format_version": 1,
            "image_formats": {
                "image": "full RGB camera frame saved as JPEG",
                "legacy_image": "GI 200x66 YUV, Gaussian-blurred crop; P####__+/-angle.png filename label",
            },
            "label_units": {"steering_normalized": "-1..1", "steering_deg": "degree", "motor_pwm": "-100..100"},
        }
        (session_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        _DATASET_CSV = None
        _DATASET_WRITER = None
    _DATASET.update(active=False, last_sample_at=0.0)


def _dataset_payload():
    with _DATASET_LOCK:
        return {key: value for key, value in _DATASET.items() if key != "last_sample_at"}


def record_training_sample(frame, steering_deg, left_pwm, right_pwm, pointer_x, pointer_y, training_image):
    """Save full camera frames and the legacy GI training crop with steering labels."""
    global _DATASET_CSV, _DATASET_WRITER
    with _CONTROL_LOCK:
        control = dict(_CONTROL)
    with _STATUS_LOCK:
        reading = dict(_STATUS["reading"] or {})
    with _INSPECTION_LOCK:
        checkpoint = _INSPECTION["checkpoint"] if _INSPECTION["active"] else ""
    with _DATASET_LOCK:
        if not _DATASET["active"]:
            return
        if not control["armed"]:
            _finish_dataset_locked()
            return
        if not control["driving"] or time.monotonic() - _DATASET["last_sample_at"] < _DATASET_INTERVAL:
            return
        if _DATASET["sample_count"] >= _MAX_DATASET_SAMPLES:
            _DATASET["last_error"] = "세션당 저장 한도에 도달해 수집을 종료했습니다."
            _finish_dataset_locked()
            return

        index = _DATASET["sample_count"] + 1
        session_dir = _DATASET_ROOT / _DATASET["session_id"]
        image_name = f"frame_{index:06d}.jpg"
        sign = "+" if steering_deg >= 0 else "-"
        legacy_name = f"P{index:04d}__{sign}{abs(int(steering_deg)):02d}.png"
        legacy_relative_path = Path("dl_compatible") / legacy_name
        try:
            bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            ok, encoded = cv2.imencode(".jpg", bgr_frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if not ok:
                _DATASET["last_error"] = "카메라 프레임을 이미지로 저장하지 못했습니다."
                return
            crop_ok, crop_encoded = cv2.imencode(".png", training_image)
            if not crop_ok:
                _DATASET["last_error"] = "GI 학습용 전처리 이미지를 저장하지 못했습니다."
                return
            (session_dir / image_name).write_bytes(encoded.tobytes())
            (session_dir / legacy_relative_path).write_bytes(crop_encoded.tobytes())
            _DATASET_WRITER.writerow({
                "image": image_name,
                "legacy_image": legacy_relative_path.as_posix(),
                "timestamp": time.time(),
                "session_id": _DATASET["session_id"],
                "track_id": _DATASET["track_id"],
                "checkpoint": checkpoint,
                "sensor_measured_at": reading.get("measured_at"),
                "steering_deg": steering_deg,
                "steering_normalized": max(-1.0, min(1.0, steering_deg / 99.0)),
                "pointer_x": pointer_x,
                "pointer_y": pointer_y,
                "left_motor_pwm": left_pwm,
                "right_motor_pwm": right_pwm,
                "right_mm": reading.get("right_mm"),
                "left_mm": reading.get("left_mm"),
                "front_mm": reading.get("front_mm"),
                "slope_deg": reading.get("slope_deg"),
                "slope_percent": reading.get("slope_percent"),
                "passability": reading.get("passability"),
            })
            _DATASET_CSV.flush()
            _DATASET.update(sample_count=index, last_sample_at=time.monotonic(), last_error=None)
        except OSError as exc:
            _DATASET.update(active=False, last_error=f"Pi에 데이터를 저장하지 못해 수집을 멈췄습니다: {exc}", last_sample_at=0.0)
            try:
                _DATASET_CSV.close()
            except OSError:
                pass
            _DATASET_CSV = None
            _DATASET_WRITER = None


def _sensor_worker():
    from robot.tca9548a_sensors import TCA9548AReader

    reader = None
    retry_at = 0.0
    while True:
        if reader is None:
            if time.monotonic() < retry_at:
                time.sleep(0.25)
                continue
            try:
                reader = TCA9548AReader()
                with _STATUS_LOCK:
                    _STATUS.update(connected=True, error=None)
                print("[camera-web] TCA9548A 센서 연결 완료", flush=True)
            except Exception as exc:
                with _STATUS_LOCK:
                    _STATUS.update(connected=False, error=str(exc), reading=None)
                retry_at = time.monotonic() + 5
                time.sleep(0.25)
                continue
        try:
            reading = reader.read()
            reading.update(_assess_reading(reading))
            with _STATUS_LOCK:
                _STATUS.update(connected=True, error=None, reading=reading)
            with _INSPECTION_LOCK:
                if _INSPECTION["active"] and len(_INSPECTION["records"]) < _MAX_INSPECTION_RECORDS:
                    _INSPECTION["records"].append({
                        **reading,
                        "checkpoint": _INSPECTION["checkpoint"],
                    })
            time.sleep(0.25)
        except Exception as exc:
            with _STATUS_LOCK:
                _STATUS.update(connected=False, error=str(exc), reading=None)
            try:
                reader.close()
            except Exception:
                pass
            reader = None
            retry_at = time.monotonic() + 5


def get_sensor_snapshot():
    with _STATUS_LOCK:
        return {
            "connected": _STATUS["connected"],
            "reading": dict(_STATUS["reading"] or {})
        }


def _assess_reading(reading):
    from robot.safety import check_obstacle
    from robot.width import PassageStatus, evaluate_passage

    width = evaluate_passage(
        reading.get("left_mm"), reading.get("right_mm"),
        baseline_mm=100, required_width_mm=900, safety_margin_mm=50,
    )
    obstacle = check_obstacle(reading.get("front_mm"), stop_distance_mm=300)
    slope_status = reading.get("slope_status")
    blocked = (
        obstacle.status.value == "정지"
        or width.status == PassageStatus.BLOCKED
        or slope_status == "경사 심함"
    )
    unknown = (
        obstacle.status.value == "센서 오류"
        or width.status == PassageStatus.UNKNOWN
        or slope_status == "확인 필요"
    )
    if blocked:
        status = "blocked"
    elif unknown:
        status = "unknown"
    elif width.status == PassageStatus.CAUTION:
        status = "caution"
    else:
        status = "passable"
    reasons = []
    if obstacle.should_stop:
        reasons.append(obstacle.reason)
    if width.status in (PassageStatus.BLOCKED, PassageStatus.CAUTION, PassageStatus.UNKNOWN):
        reasons.append(width.reason)
    if slope_status in ("경사 심함", "확인 필요"):
        reasons.append(reading.get("slope_reason") or slope_status)
    return {
        "width_mm": width.width_mm,
        "passability": status,
        "assessment_reason": " · ".join(reasons) if reasons else "현재 코드 기본 기준을 충족합니다.",
    }


def _status_payload():
    with _FRAME_LOCK:
        camera_state = "ready" if _LATEST_JPEG is not None else "waiting"
    with _STATUS_LOCK:
        sensor_status = dict(_STATUS)
        if _STATUS["reading"] is not None:
            sensor_status["reading"] = dict(_STATUS["reading"])
    control = get_remote_control_state()
    with _INSPECTION_LOCK:
        inspection = {
            "active": _INSPECTION["active"],
            "checkpoint": _INSPECTION["checkpoint"],
            "started_at": _INSPECTION["started_at"],
            "sample_count": len(_INSPECTION["records"]),
            "max_samples": _MAX_INSPECTION_RECORDS,
        }
    return {"camera": camera_state, "sensors": sensor_status, "control": control,
            "inspection": inspection, "dataset": _dataset_payload()}


def _sync_autonomy_inspection():
    """Close the sensor report when its autonomous run has stopped or faulted."""
    global _AUTONOMY_INSPECTION
    if not _AUTONOMY_INSPECTION or autonomous.status().get("active"):
        return
    with _INSPECTION_LOCK:
        _INSPECTION["active"] = False
    _AUTONOMY_INSPECTION = False


class _CameraHandler(BaseHTTPRequestHandler):
    server_version = "AllWaysOps/1.0"

    def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler API
        path = urlsplit(self.path).path
        if path == "/camera/stream.mjpg":
            self._stream_frames()
        elif path == "/api/autonomous/status":
            _sync_autonomy_inspection()
            self._json(200, autonomous.status())
        elif path == "/api/autonomous/models":
            self._json(200, {"models": autonomous.available_models()})
        elif path == "/api/status":
            self._json(200, _status_payload())
        elif path == "/api/inspection.json":
            with _INSPECTION_LOCK:
                self._json(200, {"records": list(_INSPECTION["records"])})
        elif path == "/api/inspection.csv":
            self._inspection_csv()
        elif path == "/api/training/status":
            self._json(200, dl_web.status())
        elif path == "/api/training/results":
            self._training_results()
        elif path.startswith("/api/datasets/") and path.endswith(".zip"):
            self._dataset_zip(path)
        else:
            self._serve_file(path)

    def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler API
        global _AUTONOMY_INSPECTION
        path = urlsplit(self.path).path
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            self._json(403, {"error": "다른 사이트에서 보낸 요청은 허용하지 않습니다."})
            return
        try:
            payload = self._read_json()
            if path == "/api/autonomous/start":
                with _CONTROL_LOCK:
                    if _CONTROL["armed"] or _CONTROL["driving"]:
                        raise ValueError("수동 조작을 종료하세요.")
                    if dl_web.busy():
                        raise ValueError("모델 학습을 종료하세요.")
                    if _dataset_payload()["active"]:
                        raise ValueError("데이터 수집을 종료하세요.")
                    with _INSPECTION_LOCK:
                        if _INSPECTION["active"]:
                            raise ValueError("기존 점검 기록을 먼저 종료하세요.")
                    result = autonomous.start(
                        payload.get("model"),
                        payload.get("speed"),
                        payload.get("owner"),
                        diagnostic=payload.get("diagnostic", False)
                    )
                    if not payload.get("diagnostic", False):
                        with _INSPECTION_LOCK:
                            _INSPECTION.update(
                                active=True,
                                checkpoint="자율주행",
                                started_at=time.time(),
                                records=[],
                            )
                        _AUTONOMY_INSPECTION = True
            elif path == "/api/autonomous/heartbeat":
                autonomous.heartbeat(payload.get("owner"))
                result = autonomous.status()
            elif path == "/api/autonomous/stop":
                result = autonomous.stop("사용자 정지")
                _sync_autonomy_inspection()
            elif path == "/api/training/start":
                with _CONTROL_LOCK:
                    if autonomous.status()["active"]:
                        raise ValueError("자율주행을 먼저 종료하세요.")
                    if _CONTROL["armed"] or _CONTROL["driving"]:
                        raise ValueError("수동 조작을 먼저 종료하세요.")
                    if _dataset_payload()["active"]:
                        raise ValueError("데이터 수집을 먼저 종료하세요.")
                    result = dl_web.start(
                        payload.get("dataset"),
                        payload.get("epochs"),
                        payload.get("model_name")
                    )
            elif path == "/api/training/resume":
                with _CONTROL_LOCK:
                    if autonomous.status()["active"]:
                        raise ValueError("자율주행을 먼저 종료하세요.")
                    if _CONTROL["armed"] or _CONTROL["driving"]:
                        raise ValueError("수동 조작을 먼저 종료하세요.")
                    if _dataset_payload()["active"]:
                        raise ValueError("데이터 수집을 먼저 종료하세요.")
                    result = dl_web.resume(
                        payload.get("run"),
                        payload.get("epochs")
                    )
            elif path == "/api/training/stop":
                result = dl_web.stop()
            elif path == "/api/control":
                result = self._control(payload)
            elif path.startswith("/api/inspection/"):
                result = self._inspection(path.rsplit("/", 1)[-1], payload)
            elif path in ("/api/dataset/start", "/api/dataset/stop"):
                result = self._dataset_action(path.rsplit("/", 1)[-1], payload)
            else:
                self._json(404, {"error": "요청 주소를 찾을 수 없습니다."})
                return
            self._json(200, result)
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})
        except OSError as exc:
            self._json(500, {"error": f"Pi 저장 공간에 기록하지 못했습니다: {exc}"})

    def _read_json(self):
        if self.headers.get_content_type() != "application/json":
            raise ValueError("application/json 요청만 허용합니다.")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("잘못된 요청 크기입니다.") from exc
        if length < 1 or length > 4096:
            raise ValueError("요청 크기가 올바르지 않습니다.")
        data = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON 객체를 보내야 합니다.")
        return data

    def _control(self, payload):
        action = payload.get("action")
        with _CONTROL_LOCK:
            if action == "arm":
                if autonomous.status()["active"]:
                    raise ValueError("자율주행을 먼저 종료하세요.")
                if dl_web.busy():
                    raise ValueError("모델 학습 중에는 주행할 수 없습니다.")
                _CONTROL.update(armed=True, driving=False, heartbeat=time.monotonic(), version=_CONTROL["version"] + 1)
            elif action in ("move", "press"):
                if not _CONTROL["armed"]:
                    raise ValueError("먼저 수동 조작을 활성화해 주세요.")
                x, y = payload.get("x"), payload.get("y")
                if (isinstance(x, bool) or not isinstance(x, (int, float))
                        or isinstance(y, bool) or not isinstance(y, (int, float))):
                    raise ValueError("화면 좌표가 올바르지 않습니다.")
                _CONTROL.update(x=max(0, min(799, int(x))), y=max(0, min(479, int(y))),
                                driving=(action == "press" or _CONTROL["driving"]),
                                heartbeat=time.monotonic(), version=_CONTROL["version"] + 1)
            elif action == "release":
                # Releasing the browser pointer keeps the last manual drive command latched.
                # Only an explicit stop or the lost-heartbeat watchdog disarms the robot.
                _CONTROL.update(heartbeat=time.monotonic(), version=_CONTROL["version"] + 1)
            elif action == "stop":
                autonomous.stop("사용자 정지")
                _CONTROL.update(armed=False, driving=False, heartbeat=0.0, version=_CONTROL["version"] + 1)
                _sync_autonomy_inspection()
            else:
                raise ValueError("지원하지 않는 조작 요청입니다.")
            return {"armed": _CONTROL["armed"], "driving": _CONTROL["driving"]}

    def _inspection(self, action, payload):
        global _AUTONOMY_INSPECTION
        if action == "start" and autonomous.status().get("active"):
            raise ValueError("자율주행 세션은 자동으로 점검 기록을 시작합니다.")
        with _INSPECTION_LOCK:
            if action == "start":
                _INSPECTION.update(active=True, checkpoint="출발", started_at=time.time(), records=[])
            elif action == "mark":
                if not _INSPECTION["active"]:
                    raise ValueError("먼저 점검 기록을 시작해 주세요.")
                label = payload.get("checkpoint", "")
                if not isinstance(label, str) or not label.strip() or len(label.strip()) > 80:
                    raise ValueError("구간 이름을 1~80자로 입력해 주세요.")
                _INSPECTION["checkpoint"] = label.strip()
            elif action == "stop":
                _INSPECTION["active"] = False
                _AUTONOMY_INSPECTION = False
            else:
                raise ValueError("지원하지 않는 점검 요청입니다.")
            return {"active": _INSPECTION["active"], "sample_count": len(_INSPECTION["records"])}

    def _dataset_action(self, action, payload):
        global _DATASET_CSV, _DATASET_WRITER
        if action == "start":
            with _CONTROL_LOCK:
                armed = _CONTROL["armed"]
            if not armed:
                raise ValueError("주행 데이터를 모으려면 먼저 수동 조작을 활성화해 주세요.")
            track_id = payload.get("track_id", "")
            if not isinstance(track_id, str) or len(track_id.strip()) > 64:
                raise ValueError("트랙 이름은 64자 이내로 입력해 주세요.")
            track_id = track_id.strip()
            if not track_id:
                raise ValueError("트랙 또는 주행 회차 이름을 입력해 주세요.")
            with _DATASET_LOCK:
                if _DATASET["active"]:
                    raise ValueError("이미 데이터 수집 세션이 진행 중입니다.")
                session_id = uuid.uuid4().hex
                session_dir = _DATASET_ROOT / session_id
                session_dir.mkdir(parents=True, exist_ok=False)
                _DATASET_CSV = (session_dir / "labels.csv").open("w", newline="", encoding="utf-8")
                (session_dir / "dl_compatible").mkdir()
                fields = ["image", "legacy_image", "timestamp", "session_id", "track_id", "steering_deg", "steering_normalized",
                          "checkpoint", "sensor_measured_at", "pointer_x", "pointer_y", "left_motor_pwm", "right_motor_pwm",
                          "right_mm", "left_mm", "front_mm", "slope_deg", "slope_percent", "passability"]
                _DATASET_WRITER = csv.DictWriter(_DATASET_CSV, fieldnames=fields)
                _DATASET_WRITER.writeheader()
                started_at = datetime.now(timezone.utc).isoformat()
                _DATASET.update(active=True, session_id=session_id, track_id=track_id,
                                started_at=started_at, sample_count=0, last_error=None, last_sample_at=0.0)
                (session_dir / "manifest.json").write_text(json.dumps({
                    "session_id": session_id, "track_id": track_id, "started_at": started_at,
                    "status": "recording", "format_version": 1,
                    "capture": "camera frames sampled at up to 5 Hz while web manual driving is active",
                    "image_formats": {
                        "image": "full RGB camera frame saved as JPEG",
                        "legacy_image": "GI 200x66 YUV, Gaussian-blurred crop; P####__+/-angle.png filename label",
                    },
                }, ensure_ascii=False, indent=2), encoding="utf-8")
        elif action == "stop":
            with _DATASET_LOCK:
                _finish_dataset_locked()
        else:
            raise ValueError("지원하지 않는 데이터 수집 요청입니다.")
        return _dataset_payload()

    def _dataset_zip(self, requested_path):
        match = re.fullmatch(r"/api/datasets/([0-9a-f]{32})\.zip", requested_path)
        if not match:
            self._json(400, {"error": "데이터 세션 ID가 올바르지 않습니다."})
            return
        session_id = match.group(1)
        with _DATASET_LOCK:
            if _DATASET["active"] and _DATASET["session_id"] == session_id:
                self._json(409, {"error": "수집을 종료한 뒤 다운로드해 주세요."})
                return
        session_dir = _DATASET_ROOT / session_id
        if not session_dir.is_dir():
            self._json(404, {"error": "데이터 세션을 찾을 수 없습니다."})
            return
        with tempfile.TemporaryFile() as output:
            with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for item in session_dir.rglob("*"):
                    if item.is_file() and (item.name in {"labels.csv", "manifest.json"} or item.suffix.lower() in {".jpg", ".png"}):
                        archive.write(item, arcname=item.relative_to(session_dir).as_posix())
            size = output.tell()
            output.seek(0)
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", f'attachment; filename="training-session-{session_id}.zip"')
            self.send_header("Content-Length", str(size))
            self.end_headers()
            shutil.copyfileobj(output, self.wfile, length=1024 * 1024)

    def _inspection_csv(self):
        with _INSPECTION_LOCK:
            records = list(_INSPECTION["records"])
        output = io.StringIO(newline="")
        fields = ["measured_at", "checkpoint", "right_mm", "left_mm", "front_mm", "width_mm", "slope_deg", "slope_percent", "slope_status", "passability", "assessment_reason"]
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
        body = output.getvalue().encode("utf-8-sig")
        self.send_response(200)
        self.send_header("Content-Type", "text/csv; charset=utf-8")
        self.send_header("Content-Disposition", 'attachment; filename="allways-inspection.csv"')
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _training_results(self):
        """Return completed A–E experiment runs bundled with this repository."""
        if _MODEL_ARCHIVE is None or not _MODEL_ARCHIVE.is_file():
            self._json(404, {"error": "저장된 모델 실험 결과 파일이 없습니다."})
            return
        grouped = {}
        try:
            with zipfile.ZipFile(_MODEL_ARCHIVE) as archive:
                result_files = [
                    item for item in archive.infolist()
                    if "/results/run_" in item.filename
                    and item.filename.endswith(".json")
                    and item.file_size <= 2_000_000
                ]
                if len(result_files) > 100:
                    raise ValueError("모델 실험 결과 파일 수가 올바르지 않습니다.")
                for item in result_files:
                    payload = json.loads(archive.read(item).decode("utf-8"))
                    config = payload.get("cfg") or {}
                    key = str(config.get("key", ""))
                    if key not in {"A", "B", "C", "D", "E"}:
                        continue
                    history = payload.get("hist")
                    test = payload.get("test")
                    if not isinstance(history, list) or not isinstance(test, dict):
                        continue
                    grouped.setdefault(key, {
                        "key": key,
                        "name": str(config.get("name") or f"모델 {key}"),
                        "runs": [],
                    })["runs"].append({"history": history, "test": test})
        except (OSError, zipfile.BadZipFile, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            self._json(500, {"error": f"저장된 실험 결과를 읽지 못했습니다: {exc}"})
            return

        models = []
        metric_keys = ("mae", "rmse", "mae_curve", "mae_straight", "jitter")
        for key in sorted(grouped):
            model = grouped[key]
            runs = model["runs"]
            metrics = {}
            for metric in metric_keys:
                values = [run["test"].get(metric) for run in runs]
                values = [float(value) for value in values
                          if isinstance(value, (int, float)) and math.isfinite(value)]
                if values:
                    metrics[metric] = sum(values) / len(values)
            max_epoch = max((len(run["history"]) for run in runs), default=0)
            history = []
            for index in range(max_epoch):
                row = {"epoch": index + 1}
                for source, target in (("train_loss", "train_loss"),
                                      ("train_mse", "train_mse"),
                                      ("val_loss", "val_loss"),
                                      ("val_mae", "val_mae")):
                    values = [run["history"][index].get(source) for run in runs
                              if index < len(run["history"])]
                    values = [float(value) for value in values
                              if isinstance(value, (int, float)) and math.isfinite(value)]
                    if values:
                        row[target] = sum(values) / len(values)
                history.append(row)
            models.append({"key": key, "name": model["name"], "run_count": len(runs),
                           "metrics": metrics, "history": history})
        self._json(200, {
            "source": "repository_archive",
            "dataset": "Udacity 공개 시뮬레이터 주행 데이터",
            "campus_data": False,
            "models": models,
        })

    def _stream_frames(self):
        self.send_response(200)
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={_BOUNDARY.decode()}")
        self.end_headers()
        try:
            while True:
                with _FRAME_LOCK:
                    data = _LATEST_JPEG
                if data is None:
                    time.sleep(0.1)
                    continue
                self.wfile.write(b"--" + _BOUNDARY + b"\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(data)}\r\n\r\n".encode())
                self.wfile.write(data + b"\r\n")
                self.wfile.flush()
                time.sleep(0.04)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return

    def _serve_file(self, requested_path):
        relative = unquote(requested_path).lstrip("/") or "index.html"
        target = (_WEB_ROOT / relative).resolve()
        try:
            target.relative_to(_WEB_ROOT.resolve())
        except ValueError:
            self.send_error(403)
            return
        if not target.is_file():
            self.send_error(404)
            return
        content_type = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "text/javascript; charset=utf-8",
        }.get(target.suffix.lower(), "application/octet-stream")
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status, value):
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format_string, *args):
        print("[camera-web] " + format_string % args, flush=True)


def start_camera_web_server(host="0.0.0.0", port=8080):
    """Start the dashboard/stream server and real TCA9548A polling task."""
    server = ThreadingHTTPServer((host, port), _CameraHandler)
    server.daemon_threads = True
    threading.Thread(target=_sensor_worker, name="tca9548a-reader", daemon=True).start()
    threading.Thread(target=server.serve_forever, name="camera-web", daemon=True).start()
    print(f"[camera-web] Open http://<Raspberry-Pi-IP>:{port}/", flush=True)
    return server
