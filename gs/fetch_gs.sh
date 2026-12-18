#!/usr/bin/env bash
# NX 의 gs/data/<이름> 을 이 PC 로 가져온다.   gs/fetch_gs.sh <이름>    (RUDOLPH_NX=unitree@<wifi IP> 로 주소 변경)
set -eu
NX="${RUDOLPH_NX:-unitree@192.168.123.18}"; HERE="$(cd "$(dirname "$0")" && pwd)"
[[ "${1:-}" =~ ^[a-z0-9_]+$ ]] || { echo "사용: gs/fetch_gs.sh <이름>"; exit 1; }
mkdir -p "$HERE/data"
rsync -av --partial "$NX:Desktop/3DOG/gs/data/$1" "$HERE/data/"
