#!/bin/bash
# Start go2_hipan_low LIVE in a terminal on the NX desktop (sport mode must be released; robot lying).
#   ./start_hipan_live.sh          remote sticks drive the policy
#   ./start_hipan_live.sh topic    /hipan/cmd (nav student) drives it; any stick movement takes over
#   ./start_hipan_live.sh remote v6c shadow   3rd arg = safety filter: off (default) | shadow (report only) | on
#                                             (needs python3 safety_filter.py running: /hipan/safety)
#   ./start_hipan_live.sh remote v3c   2nd arg = student: v6c (default, 11-29) | v3c | old (11-26) | v3 (no contact input)
SRC=${1:-remote}; M=${2:-v6c}; SAF=${3:-off}
case $M in old) W=hipan_low_student.bin; UC=true;; v3) W=hipan_low_student_v3.bin; UC=false;; *) W=hipan_low_student_$M.bin; UC=true;; esac
export DISPLAY=:0 XAUTHORITY=$HOME/.Xauthority DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus
gnome-terminal --title="HiPAN low ($M, cmd: $SRC, safety: $SAF)" -- bash -c "source ~/Desktop/3DOG/env.sh; source ~/slam_ws/install/setup.bash; cd ~/Desktop/3DOG/deploy; ros2 run go2_hipan_low hipan_low_node --ros-args -p weights:=\$HOME/Desktop/3DOG/deploy/weights/$W -p use_contact:=$UC -p mode:=live -p cmd_source:=$SRC -p safety:=$SAF -p log_dir:=\$HOME/Desktop/3DOG/deploy/logs/live 2>&1 | tee logs/live/node.out; exec bash" >/dev/null 2>&1
