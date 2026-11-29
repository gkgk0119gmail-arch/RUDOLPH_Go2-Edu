#!/usr/bin/env bash
# ============================================================================
#  rec.sh — Go2 내장 머리 카메라 영상 녹화 + 미리보기 (제어판 '영상 촬영' 창이 remote.sh rec ... 로 부른다)
#
#     rec.sh start [초 이름]   녹화 시작. 초·이름을 주면 그 시간 뒤 NX 가 스스로 정지·저장 (Wi-Fi 가 끊겨도 저장됨)
#     rec.sh stopsave <이름>   지금 정지하고 바로 <이름> 으로 저장
#     rec.sh stop              정지만 (임시 영상) → save <이름> 또는 discard
#     rec.sh save <이름>       임시 영상을 cv/data/baseline/<이름>.mp4 로 (같은 이름이 있으면 _2, _3 …)
#     rec.sh discard           임시 영상 버리기
#     rec.sh delete <이름>     저장한 cv/data/baseline/<이름>.mp4 지우기 (방금 잘못 찍은 것)
#     rec.sh status            rec=0|1 rec_sec= rec_for= rec_name= pending= pending_sec= saved= last=
#     rec.sh list              저장한 영상 전부 (이름 길이, 최근 것부터)
#     rec.sh preview start|stop   미리보기 640x360 2 fps JPEG 를 /dev/shm/rd_cam 에 (20 초 동안 snap 이 없으면 스스로 꺼짐)
#     rec.sh snap              최신 미리보기 JPEG (base64 한 줄)
#
#  카메라: 메인보드가 230.1.1.1:1720 으로 보내는 RTP/H264 (1280x720, ~14.5 fps). 같은 스트림을 여럿이 받아도 된다.
#  녹화는 디코딩 없이 그대로 mp4 (NX CPU 약 1 %), 미리보기는 하드웨어 디코더. 둘 다 코어 0-3·nice 10.
#  이름 규칙 (person-detection 기준 성능, cv/eval_baseline.py):
#     <자세>_<거리>_<가림>[_메모]   자세 stand|sit|crouch|lie|prone|side|slump, 거리 1m|3m|5m|8m, 가림 none|part|heavy
#     empty_<장소>[_메모]          사람이 화면에 전혀 없는 장면
# ============================================================================
set -u
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIR="$ROOT/cv/data/baseline"
TMP="$DIR/.rec"
PIDF="$TMP/pid"; CUR="$TMP/current.mp4"; T0F="$TMP/t0"; LOG="$TMP/gst.log"; AUTOF="$TMP/auto"; LASTF="$TMP/last"
PV="/dev/shm/rd_cam"
mkdir -p "$TMP"

alive () { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }
secs () {   # mp4 길이 (초)
    gst-discoverer-1.0 "$1" 2>/dev/null | awk '/Duration/ {split($2, a, ":"); printf "%.1f", a[1]*3600 + a[2]*60 + a[3]; exit}'
}
iface () { local i; i="$(ip -4 -o addr | awk '/ 192\.168\.123\./ {print $2; exit}')"; echo "${i:-eth0}"; }
okname () { [[ "$1" =~ ^[a-z0-9]+(_[a-z0-9]+)*$ ]] || { echo "✗ 이름은 영문 소문자·숫자·_ 만: '$1'"; exit 1; }; }
SRC () { echo "udpsrc address=230.1.1.1 port=1720 multicast-iface=$(iface) ! application/x-rtp,media=video,encoding-name=H264,clock-rate=90000,payload=96 ! rtph264depay ! h264parse"; }

do_stop () {   # 정지 → 임시 영상 (메시지 출력, 실패 시 1)
    if [ -f "$AUTOF" ]; then
        read -r apid _ < "$AUTOF"
        # 감시 셸은 setsid 로 떠서 pid = 프로세스 그룹. 그룹째 끈다 (안의 sleep 까지)
        [ "$apid" != "$$" ] && [ "$apid" != "$PPID" ] && kill -- "-$apid" 2>/dev/null
        rm -f "$AUTOF"
    fi
    if ! alive; then
        [ -f "$CUR" ] && return 0
        echo "✗ 녹화 중이 아닙니다"; return 1
    fi
    local pid; pid="$(cat "$PIDF")"
    kill -INT "$pid"                      # gst-launch -e: Ctrl+C → EOS → mp4 정상 마무리
    for i in $(seq 1 25); do kill -0 "$pid" 2>/dev/null || break; sleep 0.2; done
    if kill -0 "$pid" 2>/dev/null; then
        kill -9 "$pid"; echo "⚠ 5 초 안에 안 끝나 강제 종료 — 영상이 깨졌을 수 있습니다"
    fi
    rm -f "$PIDF"
    [ -n "$(secs "$CUR")" ] || { echo "✗ 영상이 깨졌습니다 (버리고 다시 찍으세요)"; return 1; }
}

do_save () {   # <이름>
    [ -f "$CUR" ] || { echo "✗ 저장할 영상이 없습니다"; return 1; }
    local out="$DIR/$1.mp4" k=2
    while [ -e "$out" ]; do out="$DIR/${1}_$k.mp4"; k=$((k + 1)); done
    mv "$CUR" "$out"
    local n s; n="$(basename "$out" .mp4)"; s="$(secs "$out")"
    echo "$n $s" > "$LASTF"
    echo "✓ 저장: $n ($s 초)"
}

case "${1:-}" in
start)
    dur="${2:-}"; name="${3:-}"
    if [ -n "$dur" ]; then
        [[ "$dur" =~ ^[0-9]+$ ]] && [ "$dur" -ge 1 ] && [ "$dur" -le 1800 ] || { echo "✗ 녹화 시간(초): $dur"; exit 1; }
        okname "$name"
    fi
    alive && { echo "✗ 이미 녹화 중입니다"; exit 1; }
    [ -f "$CUR" ] && { echo "✗ 저장 안 한 영상이 있습니다 — 저장하거나 버린 뒤 다시 시작하세요"; exit 1; }
    setsid nohup taskset -c 0-3 nice -n 10 gst-launch-1.0 -e -q $(SRC) ! mp4mux ! filesink location="$CUR" \
        > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PIDF"
    # mp4 는 첫 키프레임(IDR)부터 써진다. 키프레임 간격만큼 비어 있을 수 있어 최대 6 초 기다린다
    for i in $(seq 1 30); do
        { [ -s "$CUR" ] || ! alive; } && break
        sleep 0.2
    done
    if ! alive; then
        echo "✗ 녹화 프로그램이 바로 꺼졌습니다:"; tail -3 "$LOG"; rm -f "$CUR"; exit 1
    fi
    if [ ! -s "$CUR" ]; then
        kill -INT "$(cat "$PIDF")" 2>/dev/null; sleep 1; kill -9 "$(cat "$PIDF")" 2>/dev/null; rm -f "$CUR" "$PIDF"
        echo "✗ 카메라 영상이 안 들어옵니다 (Go2 본체가 켜져 있나요? 유선 $(iface))"; exit 1
    fi
    date +%s.%N > "$T0F"                  # 실제로 써지기 시작한 시각
    rm -f "$AUTOF"
    if [ -n "$dur" ]; then
        setsid nohup bash -c "sleep $dur; '$SELF' stopsave '$name'" >> "$TMP/auto.log" 2>&1 < /dev/null &
        echo "$! $dur $name" > "$AUTOF"
        echo "✓ 녹화 시작: $name, $dur 초 뒤 자동 저장"
    else
        echo "✓ 녹화 시작"
    fi
    ;;
stopsave)
    okname "${2:-}"
    do_stop || exit 1
    do_save "$2"
    ;;
stop)
    do_stop || exit 1
    echo "✓ 정지: $(secs "$CUR") 초 — 이름을 정해 저장하세요"
    ;;
save)
    okname "${2:-}"
    alive && { echo "✗ 녹화 중입니다 — 먼저 정지하세요"; exit 1; }
    do_save "$2"
    ;;
discard)
    alive && { echo "✗ 녹화 중입니다 — 먼저 정지하세요"; exit 1; }
    [ -f "$CUR" ] || { echo "✓ 버릴 영상이 없습니다"; exit 0; }
    rm -f "$CUR"; echo "✓ 버림"
    ;;
delete)
    okname "${2:-}"
    [ -f "$DIR/$2.mp4" ] || { echo "✗ 없음: $2"; exit 1; }
    rm -f "$DIR/$2.mp4"
    [ -f "$LASTF" ] && [ "$(cut -d' ' -f1 "$LASTF")" = "$2" ] && rm -f "$LASTF"
    echo "✓ 지움: $2"
    ;;
status)
    if alive; then
        echo "rec=1"
        echo "rec_sec=$(awk -v t0="$(cat "$T0F" 2>/dev/null || date +%s)" -v t="$(date +%s.%N)" 'BEGIN {printf "%.0f", t - t0}')"
        if [ -f "$AUTOF" ]; then read -r _ d n < "$AUTOF"; echo "rec_for=$d"; echo "rec_name=$n"; fi
    else echo "rec=0"; fi
    if ! alive && [ -f "$CUR" ]; then echo "pending=1"; echo "pending_sec=$(secs "$CUR")"; else echo "pending=0"; fi
    echo "saved=$(ls "$DIR"/*.mp4 2>/dev/null | wc -l)"
    [ -f "$LASTF" ] && echo "last=$(cat "$LASTF")"
    [ -f "$PV/pid" ] && kill -0 "$(cat "$PV/pid")" 2>/dev/null && echo "preview=1" || echo "preview=0"
    ;;
list)
    # 길이는 gst-discoverer 가 파일마다 ~0.1 s 라 이름만 (길이는 저장할 때 last 로 알려 줌)
    ls -t "$DIR"/*.mp4 2>/dev/null | while read -r f; do basename "$f" .mp4; done
    ;;
preview)
    case "${2:-start}" in
    start)
        mkdir -p "$PV"; touch "$PV/alive"
        if [ -f "$PV/pid" ] && kill -0 "$(cat "$PV/pid")" 2>/dev/null; then echo "✓ 미리보기 이미 켜짐"; exit 0; fi
        rm -f "$PV"/f_*.jpg
        # 감시 셸: gst 를 띄우고, 20 초 동안 snap 이 없으면(창 닫힘·연결 끊김) 끈다
        setsid nohup bash -c "
            taskset -c 0-3 nice -n 10 gst-launch-1.0 -q $(SRC) ! nvv4l2decoder ! nvvidconv \
                ! video/x-raw,format=I420,width=640,height=360 ! videorate ! video/x-raw,framerate=2/1 \
                ! jpegenc quality=70 ! multifilesink location=$PV/f_%06d.jpg max-files=3 > $PV/gst.log 2>&1 &
            g=\$!
            while kill -0 \$g 2>/dev/null; do
                sleep 3
                [ \$(( \$(date +%s) - \$(stat -c %Y $PV/alive 2>/dev/null || echo 0) )) -gt 20 ] && break
            done
            kill -INT \$g 2>/dev/null; sleep 1; kill -9 \$g 2>/dev/null; rm -f $PV/pid
        " > /dev/null 2>&1 < /dev/null &
        echo $! > "$PV/pid"
        echo "✓ 미리보기 켜짐"
        ;;
    stop)
        [ -f "$PV/pid" ] && { kill "$(cat "$PV/pid")" 2>/dev/null; pkill -INT -f "location=$PV/" 2>/dev/null; rm -f "$PV/pid"; }
        echo "✓ 미리보기 꺼짐" ;;
    *) echo "✗ preview start|stop"; exit 1 ;;
    esac
    ;;
snap)
    touch "$PV/alive" 2>/dev/null
    f="$(ls -t "$PV"/f_*.jpg 2>/dev/null | sed -n 2p)"     # 가장 새 것은 아직 쓰는 중일 수 있어 두 번째
    [ -n "$f" ] || { echo "none"; exit 0; }
    base64 -w0 "$f"; echo
    ;;
*)
    sed -n '3,22p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
