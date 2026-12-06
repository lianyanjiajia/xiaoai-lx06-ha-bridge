#!/bin/sh
export LD_LIBRARY_PATH=/data/audio/lib
echo -200 > /proc/$$/oom_score_adj 2>/dev/null || true
exec /data/audio/bin/squeezelite -n 'Xiaoai-LX06' -o default -b 512:512 -C 5
