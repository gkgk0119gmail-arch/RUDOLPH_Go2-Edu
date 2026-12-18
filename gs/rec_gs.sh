#!/usr/bin/env bash
# ============================================================================
#  rec_gs.sh — 3DGS 용 동시 녹화 (NX 에서 실행): 머리 카메라 원본 + SLAM 자세 + IMU + 라이다 스캔
#
#     gs/rec_gs.sh start <이름> [초]    녹화 시작. 초를 주면 NX 가 스스로 정지 (Wi-Fi 가 끊겨도 저장됨)
#     gs/rec_gs.sh cam   <이름> [초]    카메라만 (체커보드 내부 보정용, SLAM 없어도 됨)
#     gs/rec_gs.sh stop                 정지 + 요약
#     gs/rec_gs.sh status | list
#
#  저장: gs/data/<이름>/  (이름은 영문 소문자·숫자·_). 로봇을 움직이는 명령은 없다 — 조종은 리모컨으로.
#  start 는 SLAM 이 떠 있어야 한다 (제어판 'start slam' = pgo:=true). 둘 다 코어 0-3, nice 10 (보행 루프와 겹치지 않게).
# ============================================================================
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT="$(cd "$HERE/.." && pwd)"
DATA="$HERE/data"; RUN="$DATA/.run"; mkdir -p "$RUN"
LIGHT="taskset -c 0-3 nice -n 10"
alive () { [ -f "$RUN/$1" ] && kill -0 "$(cat "$RUN/$1")" 2>/dev/null; }
any () { alive cam || alive ros; }

case "${1:-}" in
start|cam)
    mode="$1"; name="${2:-}"; dur="${3:-0}"
    [[ "$name" =~ ^[a-z0-9]+(_[a-z0-9]+)*$ ]] || { echo "✗ 이름은 영문 소문자·숫자·_ 만: '$name'"; exit 1; }
    [[ "$dur" =~ ^[0-9]+$ ]] || { echo "✗ 녹화 시간(초): $dur"; exit 1; }
    any && { echo "✗ 이미 녹화 중입니다: $(cat "$RUN/name")"; exit 1; }
    out="$DATA/$name"
    [ -e "$out" ] && { echo "✗ 같은 이름이 있습니다: $out"; exit 1; }
    free="$(df -Pm "$DATA" | awk 'NR==2 {print $4}')"
    [ "$free" -gt 3000 ] || { echo "✗ 디스크가 ${free} MB 밖에 안 남았습니다 (3000 MB 이상 필요)"; exit 1; }
    mkdir -p "$out"; rm -f "$RUN/cam" "$RUN/ros"
    echo "$name" > "$RUN/name"; date +%s > "$RUN/t0"
    setsid nohup $LIGHT python3 "$HERE/rec_cam.py" "$out" --seconds "$dur" ${GS_IFACE:+--iface "$GS_IFACE"} > "$out/rec_cam.log" 2>&1 < /dev/null &
    echo $! > "$RUN/cam"
    if [ "$mode" = start ]; then
        # shellcheck disable=SC1091
        set +u; source "$ROOT/env.sh" > /dev/null 2>&1; set -u
        setsid nohup $LIGHT python3 "$HERE/rec_ros.py" "$out" --seconds "$dur" > "$out/rec_ros.log" 2>&1 < /dev/null &
        echo $! > "$RUN/ros"
    fi
    sleep 7                                   # 첫 키프레임(최대 ~2 초) + 5 초마다 하는 flush 한 번
    bad=0
    [ -s "$out/cam.h264" ] || { echo "✗ 카메라 영상이 안 들어옵니다"; tail -2 "$out/rec_cam.log"; bad=1; }
    if [ "$mode" = start ]; then
        [ -s "$out/odom.bin" ] || { echo "✗ /Odometry 가 없습니다 — SLAM 을 먼저 켜세요"; tail -2 "$out/rec_ros.log"; bad=1; }
        [ -s "$out/imu.bin" ] || { echo "✗ /go2/imu 가 없습니다"; bad=1; }
        [ -s "$out/pgo.npz" ] || echo "⚠ /pgo/path 가 아직 없습니다 (루프 보정 없이 저장됨)"
    fi
    if [ $bad = 1 ]; then "$0" stop > /dev/null; echo "✗ 녹화를 멈췄습니다. 남은 폴더: $out"; exit 1; fi
    echo "✓ 녹화 중: $name$([ "$dur" != 0 ] && echo ", $dur 초 뒤 자동 정지")"
    ;;
stop)
    any || { echo "✗ 녹화 중이 아닙니다"; exit 1; }
    for k in cam ros; do alive $k && kill -TERM "$(cat "$RUN/$k")"; done
    for _ in $(seq 1 40); do any || break; sleep 0.2; done
    any && echo "⚠ 8 초 안에 안 끝났습니다 — gs/rec_gs.sh status 로 확인하세요"
    out="$DATA/$(cat "$RUN/name")"; tail -qn1 "$out"/rec_*.log; du -sh "$out"
    ;;
status)
    if any; then echo "rec=1 name=$(cat "$RUN/name") sec=$(( $(date +%s) - $(cat "$RUN/t0") )) cam=$(alive cam && echo 1 || echo 0) ros=$(alive ros && echo 1 || echo 0)"
    else echo "rec=0"; fi
    ;;
list) du -sh "$DATA"/*/ 2>/dev/null || echo "녹화 없음" ;;
*) sed -n '3,12p' "${BASH_SOURCE[0]}"; exit 1 ;;
esac
