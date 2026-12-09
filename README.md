# allways-robot
파이썬으로 배우는 머신러닝 로봇 코드

## 웹 관제 화면

`webapp/`은 로봇 관제 대시보드입니다. 실제 카메라와 TCA9548A 센서 연결, 수동 조작, 자율주행 모델 실행, 모터 정지 추론 진단은 [웹앱 실행 안내](webapp/README.md)를 참고하세요. 학습 결과 탭은 저장된 지표를 시각화하며 웹앱에서 새 모델을 학습하는 기능은 포함하지 않습니다.

라즈베리파이 없이 UI만 보려면 저장소 루트에서 `python -m http.server 8000`을 실행하고 `http://localhost:8000/webapp/?demo=1`에 접속하세요. 이 모드의 숫자와 경로는 시연용이며 실제 구동 기능은 비활성화됩니다.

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
