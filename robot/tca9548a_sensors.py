"""Read three VL53L0X sensors and an MPU6050 through a TCA9548A."""

import argparse
import time


class TCA9548AReader:
    """Open the configured sensors once and return real distance/IMU readings."""

    def __init__(self, mux_address=0x70):
        import adafruit_mpu6050
        import adafruit_tca9548a
        import adafruit_vl53l0x
        import board
        import busio

        self.i2c = busio.I2C(board.SCL, board.SDA)
        try:
            mux = adafruit_tca9548a.TCA9548A(self.i2c, mux_address)
            self.right = adafruit_vl53l0x.VL53L0X(mux[0])
            self.left = adafruit_vl53l0x.VL53L0X(mux[1])
            self.front = adafruit_vl53l0x.VL53L0X(mux[2])
            self.imu = adafruit_mpu6050.MPU6050(mux[3])
            for sensor in (self.right, self.left, self.front):
                sensor.measurement_timing_budget = 33000
        except Exception:
            self.i2c.deinit()
            raise

    def read(self):
        from robot.distance import validate_distance
        from robot.imu import evaluate_slope

        ax, ay, az = (value / 9.80665 for value in self.imu.acceleration)
        slope = evaluate_slope(ax, ay, az)
        return {
            "right_mm": validate_distance(self.right.range),
            "left_mm": validate_distance(self.left.range),
            "front_mm": validate_distance(self.front.range),
            "slope_deg": slope.angle_deg,
            "slope_percent": slope.slope_percent,
            "slope_status": slope.status.value,
            "measured_at": time.time(),
        }

    def close(self):
        self.i2c.deinit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=0, help="reads; 0 runs until Ctrl+C")
    parser.add_argument("--interval", type=float, default=0.2)
    parser.add_argument(
        "--mux-address",
        type=lambda value: int(value, 0),
        default=0x70,
        help="TCA9548A address (default 0x70)",
    )
    args = parser.parse_args()
    if args.count < 0 or args.interval <= 0:
        parser.error("count must be >= 0 and interval must be > 0")
    if not 0x70 <= args.mux_address <= 0x77:
        parser.error("TCA9548A address must be from 0x70 through 0x77")

    reader = TCA9548AReader(args.mux_address)
    try:
        print(
            "TCA 채널 연결 완료: 우측=0, 좌측=1, 전방=2, MPU6050=3",
            flush=True,
        )

        index = 0
        while args.count == 0 or index < args.count:
            reading = reader.read()
            angle = f"{reading['slope_deg']:.1f} deg" if reading['slope_deg'] is not None else "unknown"
            distance = lambda value: f"{value:.0f}" if value is not None else "unknown"
            print(
                f"right={distance(reading['right_mm'])} mm  left={distance(reading['left_mm'])} mm  "
                f"front={distance(reading['front_mm'])} mm  tilt={angle} ({reading['slope_status']})",
                flush=True,
            )
            index += 1
            if args.count == 0 or index < args.count:
                time.sleep(args.interval)
    finally:
        reader.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n센서 점검 종료")
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"센서 점검 실패: {exc}") from exc
