#!/usr/bin/env bash
# ============================================================================
#  remote.sh — 노트북 제어판(rudolph_panel.py)이 SSH 로 부르는 NX 쪽 창구
#
#  사람이 직접 쓸 일은 거의 없다. 제어판이 SSH 연결 하나 위에서
#      ssh unitree@<NX> ~/Desktop/3DOG/tools/panel/remote.sh <명령> [인자]
#  로 부른다. NX 터미널에서 직접 불러도 같다.
#
#  ★ 원칙
#    · 제어판은 로봇을 실시간으로 움직이지 않는다. 비상 정지는 언제나 리모컨 L2+B.
#    · 조회 명령(status/screen/logs/usage)은 코어 0-3 + nice 19, bash·ps·tmux 만 쓴다.
#      (보행 노드 hipan_low_node 는 rt_priority 80 으로 다른 코어에서 돈다. 조회가 그 루프를 늦추면 안 된다)
#    · ★ 실행 명령(start)에는 nice·taskset 을 물려주지 않는다. 보행 노드가 nice 19 로 뜨면 루프가 밀린다.
#    · 서 있는 로봇의 보행 노드는 절대 kill 하지 않는다. 보행 정지 = stop low = stop_hipan_low.sh (걸어서 서기 → 천천히 앉기 → 종료).
#
#  명령:
#     status                 상태 key=value 줄 (제어판이 5초마다)
#     screen <작업>          tmux 화면 마지막 80줄 (그 탭을 볼 때만)
#     logs                   작업 로그들 tail -F (연결 하나로 계속)
#     start sensors          Hesai + RealSense (848x480 항법 시야)
#     start slam             FAST-LIO2 + Hesai + RealSense 848x480 (센서 포함, rviz 없음)
#     start low <v8dc|v7c|v6c|..> <remote|topic>   HiPAN 하위 보행 LIVE (스포츠 모드 해제·로봇 누운 상태)
#     start nav [x y] [v] [plan|direct] [최대속도]   HiPAN 항법 LIVE (전진 최대 기본 0.5 m/s, 회전 0.8, 완화 0.6). x y 없으면 /goal_pose(수색·rviz)가 목표.
#                            plan(기본) = 경로 계획(clearance_map: 막힘/숙여 통과/통과 지도 + Dijkstra, 2 m 앞 경유점)
#     start search <shadow|live>   RUDOLPH 수색 (live = /goal_pose 발행 → 항법이 걸어감). 단서 해석기(rd_parser)가 없으면 먼저 띄움
#     start voxel <live|shadow> [norec]   복셀 탐사기 (voxel3d: $VOXDIR/voxel_node.py, 평면 모드 + D435i 깊이). live = 경로를
#                            따라 1 m 앞 점을 /goal_pose 로 5 Hz → 항법(수색 목표 ✓, 경로 계획 ✗)이 걸어감. 2.5D 지형 노드는 끈다.
#                            기록(rd_vbag → ~/voxel3d_test/bags/explore_<시각>, 원본 라이다 대신 5 cm 로 줄인 스캔, ~55 MB/분)도 같이 켠다 (norec 이면 안 켬)
#     switch <모델>          리모컨 L1+L2+R1+R2 전환이 쓸 보행 모델 (deploy/switch_model.txt, 다음 전환부터)
#     stop <작업>            Ctrl+C 로 정리하며 내림. low 는 stop_hipan_low.sh (안전하게 앉힘)
#     savemap [이름]         SLAM 맵 저장 (map_accumulator, 없으면 pgo → maps/<이름>.pcd, 이름 없으면 시각)
#     explore stop [이름]    탐사 종료: 항법 정지(제자리 서기) → 3D 지도 + 2.5D 지형 + 수색 상태 저장 (maps/<이름>*) → 수색 정지
#     mode check|release|restore   Go2 내장 보행(스포츠 모드) 확인 / 끄기(힘 풀림!) / 다시 켜기
#     clue <base64>          단서 문장 → /rudolph/clue_text (base64 = 따옴표·한글 안전)
#     victim                 지금 로봇 위치에서 요구조자 발견 → /rudolph/victim_here
#     usage                  이 저장소 주요 스크립트 맨 위 사용법 주석
#     bridge start|stop      노트북 RViz 용 Zenoh 브리지 (tools/zenoh/nx.json5, 127.0.0.1:7447, 코어 0-3·nice 10)
#     tunnel                 노트북 SSH 터널(tools/zenoh/link.sh)의 NX 쪽. 그 sshd 를 코어 0-3·nice 19 로 묶고 기다림
#     rec start|stop|save <이름>|discard|status|list   내장 머리 카메라 영상 녹화 (rec.sh)
# ============================================================================
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"     # NX: ~/Desktop/3DOG
PANEL="$ROOT/tools/panel"
LOGDIR="$ROOT/deploy/logs/panel"
JOB_LOG="$LOGDIR/job.log"
JOBS="sensors slam low nav search terrain voxel"   # terrain: SLAM 과 같이 뜨고 같이 내려간다 (복셀 탐사 중이면 안 뜸)
VOXDIR="${VOXEL_DIR:-$HOME/voxel3d_test/deploy}"    # voxel3d 브랜치 코드 (라이브 폴더와 따로)
VBAGS="$HOME/voxel3d_test/bags"
mkdir -p "$LOGDIR"

light () { taskset -cp 0-3 $$ >/dev/null 2>&1; renice -n 19 -p $$ >/dev/null 2>&1; }
envs () { set +u; source "$ROOT/env.sh" >/dev/null 2>&1; set -u; }   # ROS setup.bash 는 set -u 에서 죽는다 (AMENT_TRACE_SETUP_FILES)

PROCS=""
# tmux 서버는 처음 받은 명령줄을 끝까지 달고 있어서 빼야 한다 (작업이 끝나도 '돌고 있음'으로 보인다)
procs () { ps -eo args= | grep -v -e '^tmux' -e 'remote.sh'; }
# 패턴은 'a|b' 로 여러 개 (그중 하나라도)
has () { local p; local IFS='|'; for p in $1; do case "$PROCS" in *"$p"*) return 0 ;; esac; done; return 1; }
flag () { if has "$2"; then echo "$1=1"; else echo "$1=0"; fi; }
sess () { tmux has-session -t "rd_$1" 2>/dev/null; }
# 그 작업이 rd_<작업> tmux 창 안에서 돌고 있나: 작업 프로세스의 부모를 거슬러 올라가 창의 셸(pane_pid)이 나오는지.
#   (창이 남아 있어도 작업이 끝났거나, 제어판 밖에서 띄운 것이면 아니다. pane_current_command 는 바깥 bash 를 보여 줘 못 쓴다)
sess_live () {
    local pp p q n
    pp="$(tmux display -p -t "rd_$1" '#{pane_pid}' 2>/dev/null)" || return 1
    [ -n "$pp" ] || return 1
    for p in $(pids_of "$(pat_of "$1")"); do
        q="$p"; n=0
        while [ -n "$q" ] && [ "$q" -gt 1 ] && [ $n -lt 20 ]; do
            [ "$q" = "$pp" ] && return 0
            q="$(ps -o ppid= -p "$q" 2>/dev/null | tr -d ' ')"; n=$((n + 1))
        done
    done
    return 1
}

# 작업별 '살아 있음' 판정에 쓰는 프로세스 이름 (패널 밖에서 띄운 것도 잡힌다)
pat_of () {
    case "$1" in
        sensors) echo 'start_sensors.sh' ;;
        slam)    echo 'slam_mapping.sh|slam_lio.launch.py' ;;   # 감싸는 스크립트와 launch 둘 다 (launch 만 죽고 센서가 남는 경우, 제어판 밖에서 직접 launch 한 경우)
        low)     echo 'lib/go2_hipan_low/hipan_low_node' ;;
        nav)     echo 'run_hipan_nav.py' ;;
        search)  echo 'rudolph_search.py' ;;
        terrain) echo 'terrain_node.py' ;;
        voxel)   echo 'voxel_node.py' ;;
        level)   echo 'level_tf.py' ;;
    esac
}

# 패턴에 맞는 PID (이 셸과 부모 sshd 는 뺀다 — pkill -f 가 자기 셸을 죽이는 문제)
pids_of () {
    local pats="$1" p
    ps -eo pid=,args= | while read -r pid args; do
        [ "$pid" = "$$" ] || [ "$pid" = "$PPID" ] && continue
        case "$args" in tmux*|*remote.sh*) continue ;; esac
        local IFS='|'
        for p in $pats; do case "$args" in *"$p"*) echo "$pid"; break ;; esac; done
        unset IFS
    done
}

# 단서 해석기: 미세조정 Qwen3-VL-8B Q4 (llama-server, 127.0.0.1:8080, 프롬프트 ft1). 수색이 이 주소로 묻는다.
# 재부팅하면 꺼지므로 수색 시작 때 없으면 띄운다 (모델 적재 약 20 초, 메모리 약 4.5 GB). 끄기: tmux kill-session -t rd_parser
PARSER_GGUF="$HOME/models/rudolph_parser_8b_v1_Q4_K_M.gguf"
parser_up () {
    local h
    h="$(curl -s -m2 127.0.0.1:8080/props 2>/dev/null)"
    case "$h" in
        *rudolph_parser*) echo "✓ 단서 해석기 켜져 있음 (NX 127.0.0.1:8080)"; return 0 ;;
        ?*) echo "⚠ 8080 에 다른 모델 서버가 떠 있습니다 (단서 해석기 아님) — 단서 해석이 틀립니다. 그 서버를 끄고 수색을 다시 시작하세요"; return 1 ;;
    esac
    [ -f "$PARSER_GGUF" ] || { echo "✗ 해석기 모델이 없습니다: $PARSER_GGUF"; return 1; }
    tmux kill-session -t rd_parser 2>/dev/null
    tmux new -d -s rd_parser "$HOME/llm/llama.cpp/build/bin/llama-server -m '$PARSER_GGUF' -ngl 99 -c 1024 --host 127.0.0.1 --port 8080 2>&1 | tee '$LOGDIR/parser_last.log'"
    for _ in $(seq 60); do
        curl -s -m1 127.0.0.1:8080/health 2>/dev/null | grep -q ok && { echo "✓ 단서 해석기 시작 (NX 127.0.0.1:8080)"; return 0; }
        sleep 1
    done
    echo "⚠ 단서 해석기가 60 초 안에 안 떴습니다 — tmux attach -t rd_parser 로 확인"; return 1
}

run_in_tmux () {   # <작업> <명령>  — 화면은 tmux, 출력은 로그 파일에도 (script)
    local job="$1" cmd="$2" ts log
    ts=$(date +%Y%m%d_%H%M%S)
    log="$LOGDIR/${job}_$ts.log"
    ln -sfn "$log" "$LOGDIR/${job}_last.log"
    tmux kill-session -t "rd_$job" 2>/dev/null
    tmux new -d -s "rd_$job" "cd '$ROOT' && script -q -f -e -c \"$cmd\" '$log'; echo \"[종료 코드 \$?]\" | tee -a '$log'; echo; echo '[끝남 — 제어판에서 다시 시작할 수 있습니다]'; exec bash -l"
    echo "✓ 시작: $job (NX 에서 보기: tmux attach -t rd_$job)"
}

case "${1:-}" in
status)
    light
    PROCS="$(procs)"
    for j in $JOBS; do
        # SLAM(slam_mapping.sh)은 센서를 자식으로 같이 띄운다 — 그건 '센서만' 이 아니다
        if [ "$j" = sensors ] && has slam_mapping.sh; then echo "sensors=0"; echo "sensors_tmux=0"; continue; fi
        if has "$(pat_of $j)"; then echo "$j=1"; else echo "$j=0"; fi
        if sess_live "$j"; then echo "${j}_tmux=1"; else echo "${j}_tmux=0"; fi
    done
    flag hesai     'hesai_ros_driver_node'
    flag realsense 'realsense2_camera_node'
    flag fastlio   'fastlio_mapping'
    flag bridge    'zenoh-bridge-ros2dds'
    flag frontcam  'front_cam_pub.py'
    flag search_live 'rudolph_search.py --live'
    flag voxel_live 'voxel_node.py --live'
    flag vbag 'bag record -o explore_'
    flag level 'level_tf.py'
    flag parser    'rudolph_parser_8b'
    # 보행 노드 인자에서 모델·명령 출처
    w=""; src=""
    for a in $(ps -eo args= | grep -m1 '[l]ib/go2_hipan_low/hipan_low_node'); do
        case "$a" in weights:=*) w="${a##*/}"; w="${w%.bin}"; w="${w#hipan_low_}"; w="${w#student_}"; [ "$w" = student ] && w=old ;; cmd_source:=*) src="${a#cmd_source:=}" ;; esac
    done
    echo "low_model=$w"; echo "low_src=$src"
    # NX 에 있는 보행 모델 (제어판 목록), 리모컨 전환이 쓸 모델
    ms=""
    for f in "$ROOT"/deploy/weights/hipan_low_student*.bin; do
        m="${f##*/hipan_low_student}"; m="${m%.bin}"
        case "$m" in *_test) continue ;; "") m=old ;; *) m="${m#_}" ;; esac
        [ -f "$f" ] && ms="$ms$m,"
    done
    echo "low_models=${ms%,}"
    sm=""; [ -f "$ROOT/deploy/switch_model.txt" ] && read -r sm _ < "$ROOT/deploy/switch_model.txt"; echo "switch_model=$sm"
    if ping -c1 -W1 192.168.123.161 >/dev/null 2>&1; then echo go2=1; else echo go2=0; fi
    read -r l _ < /proc/loadavg; echo "load=$l"
    t=0; for z in /sys/class/thermal/thermal_zone*; do
        read -r ty < "$z/type"; [ "$ty" = tj-therm ] && { read -r t < "$z/temp"; break; }
    done; echo "temp=$((t / 1000))"
    q=$(awk '/wlan0/ {gsub(/\./,"",$3); print $3}' /proc/net/wireless 2>/dev/null); echo "wifi=${q:-0}"
    ;;
screen)
    light
    j="${2:-}"
    tmux capture-pane -p -J -S -80 -t "rd_$j" 2>/dev/null || {
        echo "(제어판으로 띄운 '$j' 화면이 없습니다)"
        [ -n "$j" ] && pids_of "$(pat_of "$j")" | head -1 | grep -q . && echo "(단, 제어판 밖에서 띄운 $j 가 돌고 있습니다 — NX 바탕화면 터미널)"
    }
    ;;
logs)
    light
    # tail -F: 새로 시작하면 *_last.log 링크가 바뀌어도 따라간다. '==> 파일 <==' 머리줄로 제어판이 탭을 나눈다
    exec tail -n 40 -F $(for j in $JOBS; do echo "$LOGDIR/${j}_last.log"; done) "$JOB_LOG" 2>/dev/null
    ;;
start)
    # ★ light 를 부르지 않는다 (위 원칙). 이 셸이 nice 상태면 띄우지 않는다
    if [ "$(nice)" != 0 ]; then echo "✗ 명령 연결이 nice $(nice) 상태입니다 — 띄우지 않습니다. 제어판을 다시 여세요"; exit 1; fi
    job="${2:-}"; PROCS="$(procs)"
    [ -n "$(pat_of "$job")" ] || { echo "✗ start sensors|slam|low|nav|search|terrain|voxel"; exit 1; }
    if has "$(pat_of "$job")"; then echo "✗ $job 이(가) 이미 돌고 있습니다 — 먼저 정지하세요"; exit 1; fi
    case "$job" in
    sensors)
        has slam_mapping.sh && { echo "✗ SLAM 이 센서를 이미 띄웠습니다 (SLAM 은 센서 포함)"; exit 1; }
        run_in_tmux sensors "./start_sensors.sh --rs-sim" ;;
    slam)
        has start_sensors.sh && { echo "✗ '센서만' 이 돌고 있습니다 — 먼저 정지하세요 (SLAM 이 센서를 같이 띄웁니다)"; exit 1; }
        has fastlio_mapping && { echo "✗ FAST-LIO 가 이미 돌고 있습니다 (제어판 밖에서 띄운 SLAM) — SLAM 정지 후 다시 시작하세요"; exit 1; }
        # 12-21 15:18: 로봇이 서서 걷기 정책을 돌리는 중에 SLAM 을 켜자 IMU 초기화가 흔들려 높이가 1 m 에 0.2 m 씩 흐르고
        #   95 초 뒤 발산 (km 단위). SLAM 은 로봇이 누워 가만히 있을 때만 켠다
        has hipan_low_node && { echo "✗ 하위 보행이 돌고 있습니다 — '앉히고 종료' 후, 로봇이 누워 가만히 있을 때 SLAM 을 켜세요 (움직이면 SLAM 초기화가 틀어져 발산)"; exit 1; }
        # ★ 루프 클로저(PGO) 항상 켬: 없으면 드리프트 전후 스캔이 그대로 쌓여 지도가 두 겹이 된다 (2026-11-29).
        #   보정된 지도 /pgo/map, 저장 /pgo/save_map. 항법·수색은 FAST-LIO 원본(/Odometry, /cloud_registered)을 그대로 쓴다
        run_in_tmux slam "./slam_mapping.sh --with-realsense-sim rviz:=false pgo:=true"
        # 공유 2.5D 지형 (deploy/terrain_node.py → /rudolph/terrain): 경로 계획·수색이 같이 쓴다. FAST-LIO 가 뜬 뒤
        #   복셀 탐사가 돌고 있으면 띄우지 않는다 (2.5D 안 씀, NX CPU)
        # 수평 기준 (12-21): FAST-LIO 지도는 시작 자세 기준이라 8° 기울어 있었다 → Go2 IMU 중력으로 TF level -> map.
        #   RViz Fixed Frame 'level', 복셀 탐사기 지도·목표도 level 에 (바닥 z = 0)
        [ -f "$VOXDIR/level_tf.py" ] && ! has level_tf.py && \
            run_in_tmux level "source env.sh; cd '$VOXDIR'; sleep 6; nice -n 5 python3 level_tf.py"
        has terrain_node.py || has voxel_node.py || run_in_tmux terrain "source env.sh; cd deploy; sleep 8; nice -n 5 python3 terrain_node.py" ;;
    low)
        m="${3:-v6c}"; s="${4:-remote}"
        [[ "$m" =~ ^[A-Za-z0-9_]+$ ]] || { echo "✗ 모델 이름: $m"; exit 1; }
        [[ "$s" =~ ^(remote|topic)$ ]] || { echo "✗ 명령 출처: $s (remote|topic)"; exit 1; }
        # start_hipan_live.sh 와 같은 표
        case $m in old) W=hipan_low_student.bin; UC=true ;; v3) W=hipan_low_student_v3.bin; UC=false ;; *) W=hipan_low_student_$m.bin; UC=true ;; esac
        [ -f "$ROOT/deploy/weights/$W" ] || { echo "✗ 가중치 없음: deploy/weights/$W"; exit 1; }
        run_in_tmux low "source env.sh; source ~/slam_ws/install/setup.bash; cd deploy; mkdir -p logs/live; ros2 run go2_hipan_low hipan_low_node --ros-args -p weights:=$ROOT/deploy/weights/$W -p use_contact:=$UC -p mode:=live -p cmd_source:=$s -p log_dir:=$ROOT/deploy/logs/live" ;;
    nav)
        has hipan_low_node || { echo "✗ 하위 보행(low)이 먼저 돌아야 합니다"; exit 1; }
        g=""
        if [ -n "${3:-}" ]; then
            [[ "${3}${4:-}" =~ ^[-0-9.]+$ ]] || { echo "✗ 목표 x y: ${3:-} ${4:-}"; exit 1; }
            g="--goal $3 ${4:-0}"
        fi
        v="${5:-0.3}"; [[ "$v" =~ ^0?\.[0-9]+$|^1(\.0+)?$ ]] || { echo "✗ 속도 v (0~1): $v"; exit 1; }
        pl="--planner"
        case "${6:-plan}" in plan) ;; direct) pl="" ;; *) echo "✗ plan|direct: ${6:-}"; exit 1 ;; esac
        # 복셀 탐사기는 자기 경로 위 1 m 앞 점을 준다: 2.5D 경로 계획을 겹치면 지형이 없어 '곧장' 으로 벽에 박는다 (12-21)
        if [ -n "$pl" ] && has voxel_node.py; then pl=""; echo "⚠ 복셀 탐사 중이라 경로 계획을 끄고 시작합니다 (탐사기 경로를 그대로 따라감)"; fi
        # 속도 제한 (2026-11-29: 학생 정책이 v_des 0.3 에도 0.64-1.0 m/s 로 걸어 사람이 뒤로 당기다 두 번 넘어짐)
        vm="${7:-0.5}"; [[ "$vm" =~ ^0?\.[0-9]+$|^1(\.0+)?$ ]] || { echo "✗ 최대 속도 (0~1): $vm"; exit 1; }
        lim="--vx -0.3 $vm --vy 0.25 --wz 0.8 --smooth 0.6"
        # 복셀 탐사 중 + /goal_pose 따라가기: voxel3d 쪽 항법 (탐사기 목표가 2 초 끊기면 제자리 서기, SLAM 점프 때 서기)
        nd="deploy"; ta=""
        if [ -z "$g" ] && has voxel_node.py && [ -f "$VOXDIR/run_hipan_nav.py" ] && [ -f "$VOXDIR/weights/hipan_nav_student.npz" ]; then
            nd="$VOXDIR"; ta="--goal_timeout 2"; echo "✓ 복셀 탐사 항법 ($VOXDIR): 목표가 2 초 끊기면 제자리 서기"
            # 항법 학생 v3 (12-22, 탐사기 1 m carrot·D435i 구멍으로 학습: 성공 70→85 %, 몸통 충돌 27→12 %). 없으면 v2
            if [ -f "$VOXDIR/weights/hipan_nav_student_v3.npz" ]; then
                ta="$ta --weights weights/hipan_nav_student_v3.npz"; echo "✓ 항법 v3 (hipan_nav_student_v3.npz)"
            else echo "⚠ 항법 v3 파일이 없어 v2 로 갑니다"; fi
        fi
        run_in_tmux nav "source env.sh; cd '$nd'; export OPENBLAS_NUM_THREADS=1; nice -n 5 python3 run_hipan_nav.py $g --v_des $v $pl $lim $ta --live" ;;
    terrain)
        has fastlio_mapping || { echo "✗ SLAM(FAST-LIO)이 먼저 돌아야 합니다"; exit 1; }
        run_in_tmux terrain "source env.sh; cd deploy; nice -n 5 python3 terrain_node.py" ;;
    search)
        md="${3:-shadow}"; [[ "$md" =~ ^(shadow|live)$ ]] || { echo "✗ shadow|live: $md"; exit 1; }
        has voxel_node.py && { echo "✗ 복셀 탐사가 돌고 있습니다 — 둘 다 /goal_pose 를 냅니다. 복셀 탐사를 먼저 정지하세요"; exit 1; }
        has fastlio_mapping || echo "⚠ SLAM(FAST-LIO)이 안 돌고 있습니다 — 수색은 지도가 생길 때까지 기다립니다"
        f=""; [ "$md" = live ] && f="--live"
        # 4번째 인자 noparser: 단서 없는 자율탐사 — 해석기(GPU ~5 GB)를 띄우지 않는다 (걷는 중 GPU 부하 미검증)
        [ "${4:-}" = noparser ] || parser_up
        run_in_tmux search "source env.sh; cd deploy; nice -n 5 python3 rudolph_search.py $f" ;;
    voxel)
        md="${3:-live}"; [[ "$md" =~ ^(shadow|live)$ ]] || { echo "✗ live|shadow: $md"; exit 1; }
        [ -f "$VOXDIR/voxel_node.py" ] || { echo "✗ 복셀 탐사기 코드가 없습니다: $VOXDIR/voxel_node.py"; exit 1; }
        has fastlio_mapping || { echo "✗ SLAM(FAST-LIO)이 먼저 돌아야 합니다"; exit 1; }
        has rudolph_search.py && { echo "✗ 수색(2.5D)이 돌고 있습니다 — 둘 다 /goal_pose 를 냅니다. 수색을 먼저 정지하세요"; exit 1; }
        has terrain_node.py && "$0" stop terrain | tail -1          # 2.5D 지형은 안 쓴다 (rviz 검정 격자, NX CPU)
        f=""; [ "$md" = live ] && f="--live"
        run_in_tmux voxel "source env.sh; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2; cd '$VOXDIR'; python3 voxel_node.py $f"
        if [ "${4:-}" != norec ]; then
            mkdir -p "$VBAGS"
            tmux kill-session -t rd_vbag 2>/dev/null
            b="explore_$(date +%H%M%S)"
            tmux new -d -s rd_vbag "source '$ROOT/env.sh'; cd '$VBAGS' && ros2 bag record -o $b /Odometry /pgo/path /tf /tf_static /rudolph/voxel_cloud /rudolph/voxel_path /rudolph/goal /rudolph/status /rudolph/path_odom /rudolph/depth_body /rudolph/scan_body /goal_pose /hipan/cmd /hipan/debug; exec bash -l"
            echo "✓ 기록: $VBAGS/$b ($(df -h "$VBAGS" | awk 'NR==2{print $4}') 남음)"
        fi ;;
    esac
    ;;
stop)
    job="${2:-}"
    case "$job" in
    low)
        # ★ kill 금지: 노드가 스스로 서기 → 앉기 → 종료
        "$ROOT/deploy/stop_hipan_low.sh" ;;
    sensors|slam|nav|search|terrain|voxel|level)
        [ "$job" = slam ] && "$0" stop terrain >/dev/null 2>&1   # 지형은 SLAM 과 같이 내린다
        [ "$job" = slam ] && "$0" stop level >/dev/null 2>&1     # 수평 기준도
        if [ "$job" = voxel ] && tmux has-session -t rd_vbag 2>/dev/null; then   # 기록도 같이 (Ctrl+C = 파일 마무리)
            tmux send-keys -t rd_vbag C-c; echo "✓ 기록 정지: $(ls -t "$VBAGS" 2>/dev/null | head -1)"
        fi
        PROCS="$(procs)"
        if [ "$job" = sensors ] && has slam_mapping.sh; then
            echo "✗ 지금 센서는 SLAM 이 띄운 것입니다 — 'SLAM 정지' 로 같이 끄세요 (센서만 끄면 SLAM 이 라이다 없이 남습니다)"; exit 1
        fi
        if sess_live "$job" && [ -n "$(pids_of "$(pat_of "$job")")" ]; then
            tmux send-keys -t "rd_$job" C-c
        else
            for p in $(pids_of "$(pat_of "$job")"); do kill -INT "$p" 2>/dev/null; done
        fi
        for i in $(seq 1 20); do
            [ -z "$(pids_of "$(pat_of "$job")")" ] && { echo "✓ 정지: $job"; exit 0; }
            sleep 0.5
        done
        # Ctrl+C 를 무시하는 것이 있다 (2026-11-29: 자식 없이 남은 ros2 launch) → SIGTERM (스크립트들은 TERM 에도 정리한다)
        for p in $(pids_of "$(pat_of "$job")"); do kill -TERM "$p" 2>/dev/null; done
        for i in $(seq 1 10); do
            [ -z "$(pids_of "$(pat_of "$job")")" ] && { echo "✓ 정지: $job (SIGTERM)"; exit 0; }
            sleep 0.5
        done
        echo "✗ $job 이(가) 15 초 안에 안 내려갔습니다 — 화면 탭을 보세요" ; exit 1 ;;
    *) echo "✗ stop sensors|slam|low|nav|search|terrain|voxel"; exit 1 ;;
    esac
    ;;
explore)
    [ "${2:-}" = stop ] || { echo "✗ explore stop [이름]"; exit 1; }
    name="${3:-explore_$(date +%m%d_%H%M)}"
    [[ "$name" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "✗ 이름은 영문·숫자·_·- 만: '$name'"; exit 1; }
    { echo; echo "=== $(date +%H:%M:%S) 탐사 종료·저장 $name ==="; } >> "$JOB_LOG"
    PROCS="$(procs)"
    if has "$(pat_of nav)"; then "$0" stop nav | tail -1; fi          # 항법만 내림: 하위 보행은 0.5 s 뒤 제자리 서기
    "$0" savemap "$name" | tail -1
    envs
    if has "$(pat_of terrain)"; then
        (cd "$ROOT/deploy" && timeout 20 python3 save_terrain.py "$ROOT/maps/$name" 2>&1 | tail -1)
    else
        echo "⚠ 지형 노드가 꺼져 있어 2.5D 지형은 저장하지 않았습니다"
    fi
    st="$ROOT/deploy/logs/rudolph_state.npz"
    if [ -f "$st" ] && has "$(pat_of search)"; then
        cp "$st" "$ROOT/maps/${name}_search.npz" && echo "✓ 수색 상태 저장: maps/${name}_search.npz (이미 본 곳·확률·경로·목표)"
        "$0" stop search | tail -1
    fi
    if has "$(pat_of voxel)"; then "$0" stop voxel | tail -2; fi
    ls "$ROOT/maps/$name"* 2>/dev/null | sed "s|$ROOT/||" | tee -a "$JOB_LOG"
    ;;
savemap)
    # savemap [이름]  — 떠 있는 저장 서비스(map_accumulator, 없으면 pgo)를 불러 maps/ 에 저장, 이름을 주면 그 이름으로 바꾼다
    name="${2:-}"
    [ -z "$name" ] || [[ "$name" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "✗ 맵 이름은 영문·숫자·_·- 만: '$name'"; exit 1; }
    envs
    { echo; echo "=== $(date +%H:%M:%S) 맵 저장 ${name:-(이름 없음)} ==="; } >> "$JOB_LOG"
    svcs="$(timeout 10 ros2 service list 2>/dev/null)"
    srv=""
    for s in /map_accumulator/save_map /pgo/save_map; do
        echo "$svcs" | grep -qx "$s" && { srv="$s"; break; }
    done
    [ -n "$srv" ] || { echo "✗ 맵 저장 서비스가 없습니다 — SLAM 이 돌고 있나요? (/map_accumulator/save_map, /pgo/save_map)" | tee -a "$JOB_LOG"; exit 1; }
    out="$(timeout 60 ros2 service call "$srv" std_srvs/srv/Trigger 2>&1)"
    msg="$(echo "$out" | grep -o "message='[^']*'" | tail -1 | sed "s/^message='//; s/'$//")"
    echo "$srv: ${msg:-$(echo "$out" | tail -2)}" >> "$JOB_LOG"
    echo "$out" | grep -q "success=True" || { echo "✗ 저장 실패: ${msg:-$(echo "$out" | tail -2)}" | tee -a "$JOB_LOG"; exit 1; }
    pcd="$(echo "$msg" | grep -o '/[^ ]*\.pcd' | tail -1)"
    if [ -n "$name" ] && [ -f "$pcd" ]; then
        dir="$(dirname "$pcd")"; base="${pcd%.pcd}"; new="$dir/$name"; k=2
        while [ -e "$new.pcd" ]; do new="$dir/${name}_$k"; k=$((k + 1)); done
        for f in "$base".* "$base"_*; do [ -e "$f" ] && mv "$f" "$new${f#$base}"; done
        pcd="$new.pcd"
    fi
    echo "✓ 맵 저장: maps/$(basename "$pcd") — $(echo "$msg" | sed 's/ to .*\| -> .*//')" | tee -a "$JOB_LOG"
    ;;
mode)
    a="${2:-check}"
    envs
    { echo; echo "=== $(date +%H:%M:%S) 내장 보행 모드: $a ==="; } >> "$JOB_LOG"
    case "$a" in
        check)   python3 "$ROOT/deploy/mode_switch.py" check 2>&1 | tee -a "$JOB_LOG" ;;
        release)
            PROCS="$(procs)"
            python3 "$ROOT/deploy/mode_switch.py" release --yes 2>&1 | tee -a "$JOB_LOG" ;;
        restore)
            PROCS="$(procs)"
            has hipan_low_node && { echo "✗ 하위 보행 노드가 돌고 있습니다 — 먼저 '앉히고 종료'" | tee -a "$JOB_LOG"; exit 1; }
            python3 "$ROOT/deploy/mode_switch.py" select mcf 2>&1 | tee -a "$JOB_LOG" ;;
        *) echo "✗ mode check|release|restore"; exit 1 ;;
    esac
    ;;
clue)
    envs
    txt="$(printf '%s' "${2:-}" | base64 -d 2>/dev/null)" || { echo "✗ 단서 인코딩"; exit 1; }
    [ -n "$txt" ] || { echo "✗ 빈 단서"; exit 1; }
    printf '%s' "$txt" | python3 "$PANEL/send_clue.py" clue
    ;;
victim)
    envs
    python3 "$PANEL/send_clue.py" victim
    ;;
rec)
    shift
    exec "$PANEL/rec.sh" "$@"
    ;;
bridge)
    ZB="$ROOT/tools/zenoh/aarch64/zenoh-bridge-ros2dds"
    case "${2:-start}" in
    start)
        [ -n "$(pids_of zenoh-bridge-ros2dds)" ] && { echo "✓ 브리지 이미 실행 중"; exit 0; }
        [ -x "$ZB" ] || { echo "✗ 브리지 실행 파일 없음: $ZB (tools/zenoh/fetch.sh)"; exit 1; }
        # 보행과 무관한 중계라 코어 0-3·nice 10 (보행 노드는 rt 우선순위로 다른 코어)
        log="$LOGDIR/bridge_$(date +%Y%m%d_%H%M%S).log"
        ln -sfn "$log" "$LOGDIR/bridge_last.log"
        tmux kill-session -t rd_bridge 2>/dev/null
        tmux new -d -s rd_bridge "source '$ROOT/env.sh'; exec taskset -c 0-3 nice -n 10 '$ZB' -c '$ROOT/tools/zenoh/nx.json5' 2>&1 | tee '$log'"
        # 내장 머리 카메라 → /go2/front/image (하드웨어 디코딩, 480x270 2 Hz). 브리지와 같이 켜고 같이 끈다
        if [ -z "$(pids_of front_cam_pub.py)" ]; then
            tmux kill-session -t rd_frontcam 2>/dev/null
            tmux new -d -s rd_frontcam "source '$ROOT/env.sh'; exec taskset -c 0-3 nice -n 10 python3 '$ROOT/tools/zenoh/front_cam_pub.py' 2>&1 | tee '$LOGDIR/frontcam_last.log'"
        fi
        sleep 1
        [ -n "$(pids_of zenoh-bridge-ros2dds)" ] && echo "✓ 브리지 시작 (127.0.0.1:7447) + 머리 카메라" || { echo "✗ 브리지가 바로 끝남 — $log"; tail -3 "$log"; exit 1; }
        ;;
    stop)
        for p in $(pids_of zenoh-bridge-ros2dds) $(pids_of front_cam_pub.py); do kill -INT "$p" 2>/dev/null; done
        sleep 1
        for p in $(pids_of zenoh-bridge-ros2dds) $(pids_of front_cam_pub.py); do kill "$p" 2>/dev/null; done
        tmux kill-session -t rd_bridge 2>/dev/null; tmux kill-session -t rd_frontcam 2>/dev/null
        echo "✓ 브리지 정지" ;;
    *) echo "✗ bridge start|stop"; exit 1 ;;
    esac
    ;;
tunnel)
    # link.sh 의 'ssh -L ... remote.sh tunnel' 로만 불린다. $PPID = 이 터널 연결의 sshd
    taskset -acp 0-3 "$PPID" >/dev/null 2>&1
    renice -n 19 -p "$PPID" >/dev/null 2>&1
    light
    # 연결이 끊기면 echo 가 SIGPIPE 로 끝나 남지 않는다
    while sleep 5; do echo || exit 0; done
    ;;
switch)
    m="${2:-}"
    [[ "$m" =~ ^[A-Za-z0-9]+$ ]] && [ "$m" != old ] || { echo "✗ 모델 이름: $m"; exit 1; }
    [ -f "$ROOT/deploy/weights/hipan_low_student_$m.bin" ] || { echo "✗ 가중치 없음: hipan_low_student_$m.bin"; exit 1; }
    echo "$m" > "$ROOT/deploy/switch_model.txt" && echo "✓ 리모컨 전환(L1+L2+R1+R2) 모델 = $m (다음 전환부터)" | tee -a "$JOB_LOG" ;;
usage)
    light
    for f in start_sensors.sh slam_mapping.sh deploy/start_hipan_live.sh deploy/stop_hipan_low.sh deploy/nav_live.sh deploy/mode_switch.py deploy/rudolph_search.py; do
        [ -f "$ROOT/$f" ] || continue
        echo "@@@ $f"
        case "$f" in
            *.py) awk 'NR==1 && /^"""/ {p=1; sub(/^"""/,""); print; next} p && /"""/ {sub(/""".*/,""); print; exit} p {print}' "$ROOT/$f" ;;
            *)    awk 'NR==1{next} /^#/{print; next} {exit}' "$ROOT/$f" ;;
        esac
    done
    ;;
*)
    sed -n '3,33p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
