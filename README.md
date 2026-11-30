# allways-robot
파이썬으로 배우는 머신러닝 로봇 코드

## Raspberry Pi 센서 테스트

[기존 XSHUT 직접 연결 방식의 좌우 VL53L0X 안내](docs/vl53l0x.md)

현재 사용 중인 TCA9548A 채널 구성(우측·좌측·전방 VL53L0X·MPU6050)은 [채널 점검 안내](docs/tca9548a.md)를 참고하세요.

TCA9548A 채널별 주소 점검:

```bash
python -m robot.tca9548a_scan
```

세 VL53L0X와 MPU6050 측정:

```bash
python -m robot.tca9548a_sensors
```
