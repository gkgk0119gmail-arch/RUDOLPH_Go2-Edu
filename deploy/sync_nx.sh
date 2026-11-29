#!/bin/bash
# Desktop -> NX: copy the deploy scripts + the C++ node source and rebuild it (robot must not depend on the old binary
# while this runs: stop / sit the node first).   ./sync_nx.sh [--no-build]
set -e
NX=${RUDOLPH_NX:-unitree@192.168.123.18}
cd "$(dirname "$0")"
scp -q clearance_map.py safety_filter.py test_safety_filter.py terrain.py terrain_node.py test_terrain.py save_terrain.py run_hipan_nav.py measure_latency.py start_hipan_live.sh $NX:Desktop/3DOG/deploy/
scp -q ../ros2_ws/src/go2_hipan_low/src/hipan_low_node.cpp $NX:Desktop/3DOG/ros2_ws/src/go2_hipan_low/src/
scp -q ../tools/panel/remote.sh $NX:Desktop/3DOG/tools/panel/
echo "copied"
[ "$1" = "--no-build" ] && exit 0
ssh $NX 'source /opt/ros/foxy/setup.bash; cd ~/slam_ws && colcon build --packages-select go2_hipan_low 2>&1 | tail -3'
ssh $NX 'cd ~/Desktop/3DOG/deploy && python3 test_safety_filter.py | tail -3 && python3 test_terrain.py 2>&1 | tail -3'
