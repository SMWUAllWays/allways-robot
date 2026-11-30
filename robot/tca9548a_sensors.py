"""Read three VL53L0X sensors and an MPU6050 through a TCA9548A."""

import argparse
import time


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

    import adafruit_mpu6050
    import adafruit_tca9548a
    import adafruit_vl53l0x
    import board
    import busio
    from robot.imu import evaluate_slope

    i2c = busio.I2C(board.SCL, board.SDA)
    try:
        mux = adafruit_tca9548a.TCA9548A(i2c, args.mux_address)
        right = adafruit_vl53l0x.VL53L0X(mux[0])
        left = adafruit_vl53l0x.VL53L0X(mux[1])
        front = adafruit_vl53l0x.VL53L0X(mux[2])
        imu = adafruit_mpu6050.MPU6050(mux[3])
        right.measurement_timing_budget = 33000
        left.measurement_timing_budget = 33000
        front.measurement_timing_budget = 33000

        print(
            "TCA 채널 연결 완료: 우측=0, 좌측=1, 전방=2, MPU6050=3",
            flush=True,
        )

        index = 0
        while args.count == 0 or index < args.count:
            ax, ay, az = (value / 9.80665 for value in imu.acceleration)
            slope = evaluate_slope(ax, ay, az)
            angle = f"{slope.angle_deg:.1f} deg" if slope.angle_deg is not None else "unknown"
            print(
                f"right={right.range} mm  left={left.range} mm  front={front.range} mm  "
                f"tilt={angle} ({slope.status.value})",
                flush=True,
            )
            index += 1
            if args.count == 0 or index < args.count:
                time.sleep(args.interval)
    finally:
        i2c.deinit()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n센서 점검 종료")
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"센서 점검 실패: {exc}") from exc
