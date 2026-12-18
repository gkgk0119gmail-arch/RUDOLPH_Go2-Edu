# gs/ — 탐색하면서 건물의 3D 가우시안 스플래팅(디지털 트윈) 만들기

머리 카메라(사진) + XT16(거리) + SLAM(자세)를 같이 녹화해서, 실제 크기(m)가 맞는 3DGS 학습 폴더로 바꾼다.
RealSense 는 쓰지 않는다 (깊이 student 전용). NX 에서는 **녹화만** 하고 디코딩·학습은 PC 에서 한다.

```
[NX]  rec_gs.sh ─ rec_cam.py  카메라 H264 원본 (디코딩 안 함)
               └ rec_ros.py  IMU · SLAM 자세 · 라이다 스캔 · 루프 보정
[PC]  fetch_gs.sh → calib_intrinsics.py → calib_cam_imu.py → check_overlay.py → make_dataset.py → 3DGS 학습
                    (렌즈, 한 번만)        (장착 각도·시간차, 한 번만)  (눈으로 확인)
```

상태 (2026-12-18): 코드와 PC 시험까지 끝. **NX 에는 아직 안 올렸고 실제 로봇 녹화·보정은 안 했다.** 실제 3DGS 학습도 아직.

## 1. 렌즈 보정 — 로봇은 엎드린 채로, 2~3분 (한 번만)

1. `python3 gs/calib_intrinsics.py board` → `out/charuco_board.pdf` 를 A3 로 **100 % 크기** 인쇄, 평평한 판에 붙이고 한 칸을 자로 잰다.
2. NX: `gs/rec_gs.sh cam board1 90`
3. 판을 카메라 앞 0.3~0.8 m 에서 천천히 움직인다. 화면 가운데뿐 아니라 **네 귀퉁이**까지, 앞뒤·좌우로 기울이면서.
4. PC: `gs/fetch_gs.sh board1` → `cd gs && python3 calib_intrinsics.py run data/board1 --square <잰 값 mm>`

held-out RMS 가 1 px 아래이고 빈 칸이 4개 이하면 된다. `calib/headcam_undistorted.jpg` 에서 직선이 곧은지 본다.

## 2. 장착 각도 + 시간차 — 로봇 서서 1분 (한 번만, 카메라·라이다를 다시 달면 다시)

1. SLAM 을 켠다 (제어판 start slam). 물건이 많은 방에서.
2. NX: `gs/rec_gs.sh start calib1 60`
3. 리모컨으로: 제자리 좌우 회전 20초 → 몸 기울이기(roll·높이) 10초 → 앞뒤·옆으로 걷기 30초. **회전만 하면 좌우 각도를 못 구한다.**
4. PC: `gs/fetch_gs.sh calib1` → `python3 calib_cam_imu.py data/calib1` → `python3 check_overlay.py data/calib1`

`out/calib1/overlay_*.jpg` 에서 라이다 점의 색이 바뀌는 곳이 문틀·가구 모서리와 겹치는지 본다.
천천히 돌 때도 어긋나면 각도, 빨리 돌 때만 어긋나면 시간차 문제다 (`--drpy`, `--ddt` 로 손으로 바꿔볼 수 있다).

## 3. 건물 녹화 → 3DGS

1. NX: `gs/rec_gs.sh start lab1` … `gs/rec_gs.sh stop`. 0.3 m/s 이하로 천천히, 돌 때는 0.6 rad/s 아래로 (더 빠른 구간의 사진은 버린다).
   같은 곳을 두 방향에서 보고, 출발점으로 돌아와 루프를 닫는다.
2. PC:
   ```
   gs/fetch_gs.sh lab1 && cd gs && python3 make_dataset.py data/lab1
   python ~/gaussian-splatting/train.py -s out/lab1/gs -m out/lab1/model --eval      # conda env gaussian_splatting
   ```

녹화 크기는 10분에 약 400 MB (영상 120 + 스캔 270, 예상치). 남은 디스크가 3 GB 아래면 시작하지 않는다.

## 확인한 것

| 시험 | 결과 |
|---|---|
| 실제 헤드캠 영상(11-29)을 같은 주소로 다시 흘려 수신 | 손실 0, 비교한 5프레임 모두 원본과 픽셀 단위로 같음 |
| 정답을 아는 가상 방: 렌즈 보정 | 초점 0.1 px, 중심 0.6 px 차이 |
| 〃 장착 각도 / 시간차 / 카메라 위치 | 0.17° / 0.1 ms / 7 mm 차이 |
| 〃 데이터셋 (SLAM 이 0.2 m·3° 밀린 조건, 루프 보정 포함) | 카메라 위치 오차 중앙값 1.0 cm(최대 2.4), 라이다 점 0.5 cm |
| 가짜 SLAM 토픽으로 녹화 시작·정지·SLAM 없음 | 정상, 없으면 이유를 말하고 멈춤 |

가상 방은 무늬가 많고 깨끗한 영상이라 **실제 값은 이보다 나쁘다.** 헤드캠은 1.6 Mbps 로 꽤 압축돼 있어서 흰 벽·어두운 복도가 걱정거리다.

다시 돌리기: `python3 -m pytest gs/tests -q` (몇 초), 전체 사슬은 `python3 gs/tests/synth.py <폴더>` (약 1분) 후 위 명령을
`<폴더>/board`, `<폴더>/drive` 에 쓰고 `gs/tests/compare.py calib.json <폴더>/truth.json`.
