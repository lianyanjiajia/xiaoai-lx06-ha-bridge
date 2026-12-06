#! /bin/sh

exec > /dev/null 2>&1

sleep 5

WORK_DIR="/data/open-xiaoai"
CLIENT_BIN="$WORK_DIR/client"
SERVER_ADDRESS="ws://192.168.1.100:4399"

if [ -f "$WORK_DIR/server.txt" ]; then
    SERVER_ADDRESS=$(cat "$WORK_DIR/server.txt")
fi

killall watch_squeezelite.sh squeezelite > /dev/null 2>&1 || true
/data/audio/watch_squeezelite.sh > /dev/null 2>&1 &

kill -9 `ps|grep "open-xiaoai/client"|grep -v grep|awk '{print $1}'` > /dev/null 2>&1 || true

while true; do
    "$CLIENT_BIN" "$SERVER_ADDRESS" > /dev/null 2>&1
    sleep 3
done
