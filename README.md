# RUDOLPH 🦌

**R**escue **U**nit **D**efying **O**bstacles, guided by **L**anguage & **P**robabilistic **H**ints

장애물에 굴하지 않고, 언어와 확률적 단서를 따라 요구조자를 찾아가는 4족보행 구조 로봇

<img src="docs/images/readme/platform.jpg" width="100%">

<sub>Unitree Go2 EDU Plus에 3D LiDAR(Hesai XT16)와 깊이 카메라(RealSense D435i)를 올렸다. 모든 연산은 로봇 위 Jetson Orin NX에서 돈다. 오른쪽은 RViz에서 본 로봇 모델과 실시간 LiDAR 점군.</sub>

<img src="docs/images/readme/real_creep.jpg" width="100%">

<sub>실제 복도에서 덕트 호스 아래를 몸을 낮춰 지나간다(잔상 합성). 오른쪽 A·B·C는 그 순간 정책이 본 깊이 영상이다.</sub>

> **이 브랜치(`voxel3d`)는 3D 복셀 지도로 바꾸는 개발판이다.** 유리벽 인식, 추락 방지, 층별 제보, 계단·경사로 보행을 더했고 아직 시뮬레이션에서만 확인했다. 바뀐 내용: [docs/pivot_20261218.md](docs/pivot_20261218.md)

RUDOLPH는 **처음 보는 실내에서 사람을 찾는** 연구 프로젝트다. 지도가 없는 곳에 들어가 3D 지도를 만들고, 낮은 틈은 몸을 낮춰 통과하고, 사람이 말해 준 제보로 먼저 볼 곳을 정한다.

- **실로봇** (이 문서): 3D SLAM과 학습한 정책 실행. 로봇에 탑재된 Jetson Orin NX에서 실행한다.
- **시뮬레이션·강화학습**: [sim/README.md](sim/README.md). 학습 PC(Isaac Lab)에서 실행한다.

## 시뮬레이션에서 배우고, 그대로 실로봇에

| 학습: 거친 지형에서 Go2 2,000대 병렬 | 결과: 처음 보는 방을 깊이 영상만으로 주행 |
|---|---|
| <img src="docs/images/report_1129/r4_isaac_2000_go2.gif" width="100%"> | <img src="docs/images/report_1129/r4_isaac_creep_nav.gif" width="100%"> |

<sub>보행 정책(50 Hz)은 몸 감각 이력으로 관절 12개를 제어하고, 항법 정책(10 Hz)은 깊이 영상으로 속도와 몸 높이를 정한다. 오른쪽 영상의 오른쪽 아래가 정책이 실제로 보는 입력이다. 두 정책 모두 Isaac Sim에서만 학습했고, 실로봇 데이터로는 추가 학습하지 않았다.</sub>

## 아키텍처

<img src="docs/images/readme/architecture.png" width="100%">

<sub>위: 사람의 제보를 확률 지도로 바꿔 수색 목표점을 고른다. 아래: 시뮬레이션에서 학습한 정책이 깊이 영상만 보고 목표점까지 걷고, 낮은 곳은 몸을 낮춰 통과한다. 정답 지도를 보는 Teacher를 먼저 학습하고, 깊이 영상만 보는 Student가 그 행동을 따라 배운다.</sub>

## 3D 매핑과 수색 계획

| 걸으며 만든 3D 지도와 이동 경로 | 그 지도 위에서 계산한 수색 계획 |
|---|---|
| <img src="docs/images/readme/map_3d.png" width="100%"> | <img src="docs/images/readme/search_plan.jpg" width="100%"> |

<sub>후보는 아직 못 본 공간의 경계다. 점수 = (그 뒤에 남은 못 본 면적 + 제보 확률) ÷ 이동 시간. 제보가 없으면 커버리지 탐사만 한다. 오른쪽 그림은 주행 기록을 다시 돌려 계산한 결과다.</sub>

## 제보는 지도 위 확률이 된다

<img src="docs/images/readme/belief_map.jpg" width="100%">

<sub>제보 직후에는 들은 방향과 거리에 확률이 생긴다. 시간이 지나면 문을 따라 이웃 칸으로 퍼지고 벽은 넘지 못한다. 로봇이 확인한 칸은 내려가고 아직 못 본 방이 올라간다.</sub>

## 지금까지 확인한 것

| 항목 | 결과 |
|---|---|
| 시뮬레이션 항법 | 학습에 쓰지 않은 방 480개에서 목표점 도착 82~83 %, 넘어짐 8 % (깊이 영상 64 × 112, 지도 없음) |
| 실로봇 주행 | 시뮬레이션 정책 그대로 목표점 0.28 m 앞까지 자율 주행, 호스 아래에서 몸 높이를 0.27 → 0.17 m로 스스로 낮춤 |
| 3D 매핑 | 지도 없이 들어간 복도 약 43 m를 3D 지도로 작성 (FAST-LIO2 + 루프 보정) |
| 제보 해석 | 문장의 모든 항목을 맞게 해석한 비율 46 → 85 % (Qwen3-VL-8B 미세조정), Jetson Orin NX에서 문장당 2.35초 |
| 단서 기반 수색 (시뮬레이션) | 건물 100곳 평균 수색 시간 211 → 193초 |

로봇이 제보를 듣고 실제 건물에서 직접 수색하는 통합 실험은 진행 중이다.

---

## 하드웨어 구성

| 장비 | 장착 위치 | 연결 | 용도 |
|---|---|---|---|
| Unitree Go2 EDU Plus 메인보드 | 몸체 내부 | 유선 LAN (192.168.123.161) | 보행 제어, 몸체 IMU, 내장 센서 |
| └ 내장 L1 4D LiDAR | 턱 아래 (뒤집혀 장착) | 메인보드 경유 | 사용 안 함 (아래 참고) |
| └ 내장 전면 카메라 | 머리 앞 | 메인보드 경유 | `/frontvideostream` (~4 Hz) |
| **Jetson Orin NX** (확장 독) | 몸체 위 | eth0 192.168.123.18 | 모든 ROS2 처리 (이 저장소) |
| **Hesai PandarXT-16** | 몸체 위 앞쪽 플레이트 | 유선 LAN (192.168.123.20) | SLAM 주 센서 |
| **Intel RealSense D435i** | 머리 위 브라켓 | Orin NX USB 3.0 | 상위 항법 student 입력 (depth 848×480) |

**소프트웨어:** JetPack 5.1.1 (L4T R35.3.1) · Ubuntu 20.04 · **ROS2 Foxy** (+ ROS1 Noetic 설치됨) · CycloneDDS 0.10.x

> **내장 L1 LiDAR를 쓰지 않는 이유:** `/utlidar/cloud`를 Go2 공식 URDF(`radar_joint`)로 변환해도 Hesai 점군과
> 정합되지 않았습니다(중앙 오차 0.42 m, 8 cm 이내 4 %). 프레임 이름과 실제 좌표계가 다른 것으로 보이며,
> SLAM·내비게이션은 Hesai + RealSense로 진행하기로 결정했습니다.

---

## 네트워크 / 통신

```
                 ┌──────────────────────────────────────────┐
                 │ Go2 메인보드        192.168.123.161      │
                 │  /lowstate (IMU·관절) ~500 Hz            │
                 │  /sportmodestate     ~290 Hz             │
                 │  /utlidar/*, /frontvideostream, /api/*   │
                 └──────────────┬───────────────────────────┘
                                │  유선 LAN 192.168.123.0/24  (CycloneDDS, ROS2 domain 0)
┌───────────────────────────────┴───────────────┐
│ Jetson Orin NX          192.168.123.18 (eth0) │──── Hesai PandarXT-16   192.168.123.20
│  ROS2 Foxy / rmw_cyclonedds_cpp               │      UDP 2368 (점군) → .18
│  FAST-LIO2, 드라이버, rviz2                   │      TCP 9347 (PTC), HTTP 80 (웹 설정)
└──────────┬────────────────────────────────────┘
           │ USB 3.0
     RealSense D435i
```

| 장치 | IP | 비고 |
|---|---|---|
| Go2 메인보드 | `192.168.123.161` | Unitree DDS 토픽 발행 |
| Jetson Orin NX | `192.168.123.18` | eth0. (Wi-Fi·원격 접속 주소는 보안상 생략) |
| Hesai XT16 | `192.168.123.20` | 웹 설정: `http://192.168.123.20` · 목적지 `192.168.123.18:2368` |

**통신 방식**

- **Go2 ↔ NX:** Go2는 ROS2 노드가 아니라 순수 CycloneDDS 앱이지만 ROS2와 같은 DDS 토픽 이름을 써서,
  `unitree_go` 메시지 패키지만 빌드하면 `ros2 topic echo /lowstate`로 바로 읽힙니다.
  Go2 펌웨어와 맞추기 위해 CycloneDDS **0.10.x** 기반 `rmw_cyclonedds_cpp`를 소스 빌드해 사용합니다 (Foxy 기본 0.7.x는 호환 안 됨).
- **DDS 설정 ([cyclonedds.xml](cyclonedds.xml)):** `eth0` 고정 + `AllowMulticast=spdp`
  (멀티캐스트는 장치 탐색에만, 데이터는 유니캐스트). 이렇게 해야 NX 내부의 카메라·점군 트래픽이
  Go2 랜선으로 새어나가지 않습니다. 커널 UDP 수신 버퍼도 32 MB로 확장 ([config/60-dds-buffers.conf](config/60-dds-buffers.conf)).
- **Hesai → NX:** 순수 UDP 패킷(568 B, ~5,000 pkt/s)을 Hesai ROS2 드라이버가 `/lidar_points`로 변환.
  LiDAR 내부 시계가 동기화되어 있지 않아(PTP Free Run, 2020년으로 표시) **수신 시각 기준 타임스탬프**(`use_timestamp_type: 1`)를 사용합니다.

---

## 센서 장착 위치 (TF)

```
camera_init (FAST-LIO 월드)
 └─ body  (= Go2 몸체 IMU, FAST-LIO가 발행)
     └─ base_link            (−0.02557, 0, +0.04232)의 역변환  [Go2 URDF imu_joint]
         ├─ hesai_lidar      x 0.1454  y 0  z 0.1331   yaw +90°
         └─ camera_link      x 0.32    y 0  z 0.055    pitch +13° (아래로)
```

| 프레임 | 값 (base_link 기준) | 결정 방법 |
|---|---|---|
| `hesai_lidar` | (0.1454, 0, 0.1331), **yaw +90°** | 위치: 동일 구성(Go2 + XT16) 공개 extrinsic `(0.171, 0, 0.0908)` + URDF IMU 오프셋. 바닥 높이로 검증. **yaw**: RealSense 점군 대조로 측정 (0°일 때 정합 0 % → +90°에서 약 75 %) |
| `camera_link` | (0.32, 0, 0.055), pitch 0.227 rad | z·pitch: 깊이 영상 바닥 평면 RANSAC 피팅 (바닥 위 ~0.40 m, 아래로 ~13°). x: 사진 + URDF 머리 위치 추정 |
| FAST-LIO extrinsic (LiDAR in IMU) | T = (0.17097, 0, 0.09078), R = Rz(+90°) | 위 두 값의 조합 → [config/fastlio_go2_xt16.yaml](config/fastlio_go2_xt16.yaml) |

> ⚠️ 이 로봇의 XT16은 점군 **+y축이 로봇 정면**입니다. 다른 Go2+XT16 예제의 회전 없는(identity) 설정을 그대로 쓰면 지도가 90° 틀어집니다.

---

## 저장소 구조

```
.
├── env.sh                    # ROS2 환경 일괄 설정 (source env.sh)
├── cyclonedds.xml            # DDS 설정 (eth0, spdp-only multicast, 16 MB rx buffer)
├── start_sensors.sh          # Hesai + RealSense 드라이버  (--no-realsense / --rs-sim: depth 848x480 = 항법 student 시야)
├── view_all.sh               # 센서 + 정적 TF + rviz (센서 정합 확인용)
├── slam_mapping.sh           # 실시간 3D 매핑: Hesai + IMU 브리지 + FAST-LIO2 + 맵 누적기 + rviz
├── config/
│   ├── fastlio_go2_xt16.yaml # FAST-LIO2 설정 (Hesai XT16 + Go2 IMU)
│   ├── hesai_xt16_config.yaml# Hesai 드라이버 설정 (IP, 수신시각 타임스탬프)
│   └── 60-dds-buffers.conf   # /etc/sysctl.d/ 용 UDP 버퍼 설정
├── launch/
│   ├── slam_lio.launch.py    # IMU 브리지 + FAST-LIO2 + 맵 누적기 + TF + rviz
│   └── rs_depth_points.launch.py  # D435i 깊이 → 점군 (depth_image_proc)
├── rviz/                     # all_sensors.rviz, slam_lio.rviz
├── ros2_ws/src/              # 직접 작성한 ROS2 패키지
│   ├── go2_imu_bridge/       # /lowstate → /go2/imu (sensor_msgs/Imu, ~400 Hz)
│   ├── go2_map_tools/        # map_accumulator: 복셀 지도 누적 · /map_cloud · PCD 저장 서비스
│   ├── go2_hipan_low/        # 학습한 하위 보행 정책 실행기 (C++ 50 Hz, /lowstate → MLP → /lowcmd, 안전장치)
│   └── livox_ros_driver2/    # 메시지 전용 스텁 (FAST-LIO 빌드 의존성 해결용)
├── patches/
│   └── fast_lio_hesai_foxy.patch  # FAST-LIO(ROS2) 수정분: Hesai 입력 처리 + Foxy 호환
├── maps/                     # 저장한 지도 (.pcd)
├── tools/                    # render_map_preview.py, install_korean.sh
│   ├── panel/                # 노트북 제어판 (PyQt5, SSH → NX remote.sh), 단서 채팅
│   └── zenoh/                # 노트북 RViz: Zenoh 브리지 + SSH 터널, Go2 머리 카메라 → ROS 이미지
├── deploy/                   # 실로봇 정책 실행·검증: 가중치(.bin), 실행/종료 스크립트, 모드 전환, 실측 분석
├── sim/                      # 시뮬레이션·강화학습 (sim/README.md)
└── docs/                     # setup.md, troubleshooting.md, images/
```

---

## 실행 방법

설치·빌드는 [docs/setup.md](docs/setup.md) 참고.

**노트북 제어판**: 아래 명령들을 버튼으로 실행하고, 단서를 채팅처럼 보냅니다 ([사용법](tools/panel/README.md)).

```bash
RUDOLPH_NX=unitree@<NX 와이파이 주소> python3 tools/panel/rudolph_panel.py
```

```bash
# 1) 센서만 확인 (Hesai + RealSense + rviz)
./view_all.sh

# 2) 실시간 3D 매핑 (rviz에서 지도가 쌓이는 것 확인)
./slam_mapping.sh                    # RealSense 없이 (기본)
./slam_mapping.sh --with-realsense   # RealSense 같이

# 3) 지도 저장 (다른 터미널)
source env.sh
ros2 service call /map_accumulator/save_map std_srvs/srv/Trigger
#   → maps/map_YYYYmmdd_HHMMSS.pcd

# 지도 미리보기 이미지
python3 tools/render_map_preview.py maps/<map>.pcd docs/images/<map>.png
```

**매핑 팁:** 시작 후 2~3초는 로봇을 정지 (IMU 초기화) · 천천히 보행 · 가능하면 출발점으로 복귀 · 도중에 앉히지 않기.

### 학습한 보행 정책 실행 (HiPAN 하위 student)

로봇을 **엎드리게 한 뒤** 실행한다. 자세한 조작·안전 규칙은 [시험 기록](docs/real_test_20261126.md).

```bash
cd deploy
python3 mode_switch.py check            # 지금 켜진 Unitree 제어기 (기본 'mcf')
python3 mode_switch.py release --yes    # Unitree 기본 보행 끄기 (엎드린 상태에서!)
./start_hipan_live.sh                   # NX 화면에 노드 창: 3초 동안 일어섬 → start = 보행, L2+A = 서기/앉기, L2+B = 비상정지
./start_hipan_live.sh topic             # 상위 항법(/hipan/cmd)이 조종. 스틱을 움직이면 즉시 수동
./stop_hipan_low.sh                     # 안전 종료: 기본 자세 → 앉기 → 종료  (서 있을 때 노드를 강제로 끄지 말 것)
python3 mode_switch.py select mcf       # Unitree 기본 보행 복구 (엎드린 상태에서)

# 검증용
./start_slam_sim.sh                     # FAST-LIO + RealSense 848x480 (tmux "slam")
python3 record_track.py --seconds 90 --out logs/track.npz   # FAST-LIO + 정책 디버그 기록 → analyze_track.py

# depth 항법 student (start_slam_sim.sh + start_hipan_live.sh topic 상태에서)
python3 run_hipan_nav.py --goal 2 0                 # 섀도: /hipan/cmd_shadow 만 (로봇은 리모컨)
./nav_live.sh 2 0                                   # 실제 실행: 지금 위치에서 정면 2 m, NX 화면에 창
```

### 주요 토픽

| 토픽 | 타입 | 발행 | 주기 |
|---|---|---|---|
| `/lidar_points` | PointCloud2 | Hesai 드라이버 | 10 Hz |
| `/go2/imu` | Imu | go2_imu_bridge | ~400 Hz |
| `/Odometry`, `/path` | Odometry, Path | FAST-LIO2 | 10 Hz |
| `/cloud_registered` | PointCloud2 | FAST-LIO2 (월드 좌표 스캔) | 10 Hz |
| `/map_cloud` | PointCloud2 | map_accumulator (10 cm 복셀 전역 지도) | 0.5 Hz |
| `/camera/depth/points` | PointCloud2 | depth_image_proc | ~12 Hz |
| `/lowstate`, `/sportmodestate` | unitree_go | Go2 | ~500 / ~290 Hz |

---

## 더 보기

- 설치·빌드: [docs/setup.md](docs/setup.md)
- 문제 해결 기록: [docs/troubleshooting.md](docs/troubleshooting.md)
- 항법 정책 설계와 결과: [docs/hipan_nav_design.md](docs/hipan_nav_design.md)
- 3D 복셀 지도 전환 정리: [docs/pivot_20261218.md](docs/pivot_20261218.md)
- 수색 노드 사용법: [docs/rudolph_search.md](docs/rudolph_search.md)
- 시뮬레이션·강화학습: [sim/README.md](sim/README.md)
