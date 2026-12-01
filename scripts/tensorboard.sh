#!/usr/bin/env bash
# (Re)start TensorBoard for everything under runs/ on port 6005, detached from the terminal
# (it keeps running after you log out). Forward the port to view it from your machine:
# VS Code PORTS panel, or  ssh -L 6005:localhost:6005 <server>
#     bash scripts/tensorboard.sh
cd "$(dirname "$0")/.." || exit 1
pkill -f "tensorboard --logdir runs --port 6005" 2>/dev/null
sleep 1
setsid nohup .venv/bin/tensorboard --logdir runs --port 6005 > runs/tensorboard.log 2>&1 < /dev/null &
for _ in $(seq 1 30); do
    if curl -s -o /dev/null -w "%{http_code}" http://localhost:6005/ | grep -q 200; then
        echo "TensorBoard running at http://localhost:6005 (log: runs/tensorboard.log)"
        exit 0
    fi
    sleep 1
done
echo "TensorBoard did not start; see runs/tensorboard.log"
exit 1
