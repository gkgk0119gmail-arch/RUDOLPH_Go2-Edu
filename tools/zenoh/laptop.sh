#!/usr/bin/env bash
# ============================================================================
#  laptop.sh — 노트북에서 NX 토픽을 RViz 로 보기 (Zenoh 브리지 + SSH 터널 + RViz)
#
#     RUDOLPH_NX=unitree@<NX 와이파이 주소> tools/zenoh/laptop.sh            # 화면 자동 (SLAM 이 켜져 있으면 지도, 아니면 센서)
#     tools/zenoh/laptop.sh unitree@<주소> slam|sensors                       # 화면 직접 고르기
#
#  제어판의 'RViz (노트북)' 버튼이 이것을 부른다. 하는 일:
#    1) NX 브리지 켜기 (remote.sh bridge start — 이미 떠 있으면 그대로)
#    2) 노트북 브리지 + SSH 터널 (link.sh)
#    3) rviz2 — SLAM 이 떠 있으면 laptop.rviz (지도, camera_init), 아니면 laptop_sensors.rviz (원본 스캔, hesai_lidar). RViz 를 닫으면 노트북 브리지·터널도 내린다 (NX 브리지는 남김)
#  노트북: Ubuntu 22.04 + ROS 2 Humble. NX(Foxy)와 메시지 정의가 같아서 그대로 보인다.
# ============================================================================
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST="${1:-${RUDOLPH_NX:-unitree@192.168.123.18}}"
NX_ROOT="${RUDOLPH_NX_ROOT:-Desktop/3DOG}"
ZB="$HERE/$(uname -m)/zenoh-bridge-ros2dds"

[ -x "$ZB" ] || { echo "[laptop] 브리지 실행 파일 받기 (처음 한 번)"; "$HERE/fetch.sh" || exit 1; }
if [ -z "${ROS_DISTRO:-}" ]; then
    set +u; source /opt/ros/humble/setup.bash || { echo "[laptop] ✗ ROS 2 Humble 이 없습니다"; exit 1; }; set -u
fi
# 노트북 RViz 와 브리지는 노트북 안(lo)에서만 만난다. RViz 도 브리지와 같은 Cyclone + lo 설정으로:
#   ★ 2026-11-27 실측: 점군 1장 1.3 MB. FastDDS 로 받으면 10 초에 6 장, Cyclone(lo) 로 받으면 17 장 (2 Hz 로 솎은 것 중)
if [ -f "/opt/ros/${ROS_DISTRO}/lib/librmw_cyclonedds_cpp.so" ]; then
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=0 CYCLONEDDS_URI="file://$HERE/laptop_cyclonedds.xml"
else
    export ROS_LOCALHOST_ONLY=1
    echo "[laptop] ⚠ rmw_cyclonedds_cpp 가 없어 FastDDS 로 봅니다 — 점군이 자주 빠집니다. 설치: sudo apt install ros-humble-rmw-cyclonedds-cpp"
fi

# 로봇 모델 메시: URDF 가 package://go2_description/dae/*.dae 를 쓴다. 노트북에는 그 패키지가 없으니
# 처음 한 번 Unitree 공식 저장소에서 받아 tools/zenoh/ament 에 작은 ament 패키지로 두고 AMENT_PREFIX_PATH 에 얹는다
AM="$HERE/ament"; GD="$AM/share/go2_description/dae"
if [ ! -f "$GD/foot.dae" ]; then
    echo "[laptop] 로봇 모델 메시 받기 (처음 한 번, 약 25 MB)"
    mkdir -p "$GD"
    for m in base hip thigh thigh_mirror calf calf_mirror foot; do
        curl -fsSL -o "$GD/$m.dae.part" "https://raw.githubusercontent.com/unitreerobotics/unitree_ros/master/robots/go2_description/dae/$m.dae" \
            && mv "$GD/$m.dae.part" "$GD/$m.dae" || echo "[laptop] ⚠ 메시 $m 를 못 받았습니다 — 로봇 모델 일부가 안 보입니다"
    done
fi
mkdir -p "$AM/share/ament_index/resource_index/packages"
touch "$AM/share/ament_index/resource_index/packages/go2_description"
export AMENT_PREFIX_PATH="$AM${AMENT_PREFIX_PATH:+:$AMENT_PREFIX_PATH}"

echo "[laptop] NX 브리지: $(ssh -o BatchMode=yes -o ConnectTimeout=5 "$HOST" "$NX_ROOT/tools/panel/remote.sh bridge start" 2>&1 | tail -1)"

# 화면 고르기: 둘째 인자 slam|sensors, 없으면 NX 에 FAST-LIO 가 떠 있는지 보고 정한다.
#   ★ 2026-11-29: '센서만' 일 때는 FAST-LIO 가 없어 camera_init 좌표가 없다 → laptop.rviz 는 Global Status 오류, 스캔 안 보임.
#     그때는 laptop_sensors.rviz (Fixed Frame hesai_lidar, Hesai 원본 /lidar_points) 로 본다.
VIEW="${2:-}"
if [ -z "$VIEW" ]; then
    st="$(ssh -o BatchMode=yes -o ConnectTimeout=5 "$HOST" "$NX_ROOT/tools/panel/remote.sh status" 2>/dev/null)"
    # SLAM 이 켜져 있으면 FAST-LIO 가 아직 뜨는 중이어도 지도 화면 (2026-11-29: SLAM 시작 직후 열면 센서 화면이 떠
    # '2D Goal Pose' 도구가 없었다 — 센서 화면은 hesai_lidar 기준이라 목표 찍기를 일부러 뺐다)
    case "$st" in *fastlio=1*|*slam=1*) VIEW=slam ;; *) VIEW=sensors ;; esac
fi
if [ "$VIEW" = slam ]; then RVIZ="$HERE/laptop.rviz"; FF=camera_init; else RVIZ="$HERE/laptop_sensors.rviz"; FF=hesai_lidar; fi
# 12-21: SLAM 지도는 시작 자세 기준이라 8° 기울어 있었다 → NX level_tf.py 가 Go2 IMU 중력으로 TF level -> map 을 낸다.
#   돌고 있으면 Fixed Frame 을 level 로 (지도 수평, 바닥 z = 0, 탐사기 목표 화살표가 바닥 위). '2D Goal Pose' 는 항법이 camera_init 으로 바꾼다
if [ "$VIEW" = slam ] && case "${st:-}" in *level=1*) true ;; *) false ;; esac; then
    T="${TMPDIR:-/tmp}/rudolph_laptop_level.rviz"
    sed 's/^\(\s*Fixed Frame:\s*\)camera_init\s*$/\1level/' "$RVIZ" > "$T" && RVIZ="$T" && FF=level
fi

LP=""
cleanup () { [ -n "$LP" ] && kill -TERM -- "-$LP" 2>/dev/null; }
trap cleanup EXIT
trap 'exit 130' INT TERM
if pgrep -f "$ZB" >/dev/null 2>&1; then
    echo "[laptop] 노트북 브리지가 이미 떠 있습니다 — 그대로 씁니다"
else
    setsid "$HERE/link.sh" "$HOST" >/dev/null 2>&1 &
    LP=$!
    sleep 3
    kill -0 "$LP" 2>/dev/null || { echo "[laptop] ✗ 브리지가 바로 죽었습니다"; tail -5 "${TMPDIR:-/tmp}/rudolph_laptop_bridge.log"; exit 1; }
    echo "[laptop] 브리지 → SSH 터널 → $HOST  (로그: ${TMPDIR:-/tmp}/rudolph_laptop_bridge.log, rudolph_tunnel.log)"
fi
echo "[laptop] RViz ($VIEW 화면, Fixed Frame $FF). '2D Goal Pose' = 항법 목표, 'Publish Point' = 요구조자 발견 위치"
[ "$VIEW" = slam ] || echo "[laptop]   ★ 센서 화면에는 '2D Goal Pose' 가 없습니다. SLAM 을 켠 뒤 RViz 를 닫고 다시 열면 지도 화면 (또는: laptop.sh <NX> slam)"
rviz2 -d "$RVIZ"
