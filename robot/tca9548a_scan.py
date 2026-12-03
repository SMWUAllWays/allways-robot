"""Scan devices on four TCA9548A channels used by the robot sensors."""

import argparse
import time


CHANNEL_NAMES = {
    0: "우측 거리센서",
    1: "좌측 거리센서",
    2: "전방 거리센서",
    3: "MPU6050 IMU",
}


def scan_channel(i2c, mux_address, channel, sleep=time.sleep):
    """Select exactly one downstream channel, scan it, then deselect all."""
    while not i2c.try_lock():
        sleep(0.01)

    try:
        i2c.writeto(mux_address, bytes((1 << channel,)))
        sleep(0.01)
        return [address for address in i2c.scan() if address != mux_address]
    finally:
        try:
            i2c.writeto(mux_address, b"\x00")
        finally:
            i2c.unlock()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mux-address",
        type=lambda value: int(value, 0),
        default=0x70,
        help="TCA9548A I2C address (default 0x70 when A0/A1/A2 are low)",
    )
    args = parser.parse_args()
    if not 0x70 <= args.mux_address <= 0x77:
        parser.error("TCA9548A address must be from 0x70 through 0x77")

    import board
    import busio

    i2c = busio.I2C(board.SCL, board.SDA)
    try:
        while not i2c.try_lock():
            time.sleep(0.01)
        try:
            upstream = i2c.scan()
        finally:
            i2c.unlock()

        if args.mux_address not in upstream:
            raise RuntimeError(
                f"TCA9548A 0x{args.mux_address:02X} not found on Pi I2C bus; "
                "check mux power, GND, SDA/SCL, and address jumpers"
            )

        print(f"TCA9548A 확인: 0x{args.mux_address:02X}", flush=True)
        for channel, name in CHANNEL_NAMES.items():
            addresses = scan_channel(i2c, args.mux_address, channel)
            rendered = ", ".join(f"0x{address:02X}" for address in addresses) or "응답 없음"
            print(f"채널 {channel} ({name}): {rendered}", flush=True)
    finally:
        i2c.deinit()


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"I2C 점검 실패: {exc}") from exc
