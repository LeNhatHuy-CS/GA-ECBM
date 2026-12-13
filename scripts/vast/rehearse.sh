#!/usr/bin/env bash
# Local machine, optional: rehearse a rented instance locally, nothing is rented. Same Docker image (amd64 emulation, no GPU)
# with an SSH server: scripts/vast/push.sh over SSH exactly as on Vast, then start.sh up to the end of its checks
# (START_CHECK_ONLY=1: packages from the wheels, patch, weights, CUB, CelebA draw, CPU tests). A few minutes.
#   bash scripts/vast/rehearse.sh            (Docker Desktop running; the container is removed at the end)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
NAME=ga-ecbm-rehearsal
PORT=${PORT:-2222}
KEY=${KEY:-$HOME/.ssh/id_ed25519.pub}
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --platform linux/amd64 -p "127.0.0.1:$PORT:22" "$IMAGE" sleep infinity >/dev/null
trap 'docker rm -f "$NAME" >/dev/null 2>&1; ssh-keygen -R "[localhost]:$PORT" >/dev/null 2>&1 || true' EXIT
echo "== SSH server in the container (Vast provides its own)"
docker exec "$NAME" bash -c "apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y \
  --no-install-recommends openssh-server >/dev/null && mkdir -p /run/sshd /root/.ssh && chmod 700 /root/.ssh"
docker cp "$KEY" "$NAME:/root/.ssh/authorized_keys"
docker exec "$NAME" bash -c "chown root:root /root/.ssh/authorized_keys && chmod 600 /root/.ssh/authorized_keys && /usr/sbin/sshd"
started=$(date +%s)
# exactly as for a real stage; PyPI made unreachable, so the packages must come from the pushed wheels
START_ENV="START_CHECK_ONLY=1 PIP_INDEX_URL=http://127.0.0.1:9/simple" bash "$HERE/launch.sh" localhost "$PORT" 1
SSH="ssh -p $PORT root@localhost"
echo "== waiting for start.sh in the background"; sleep 20                  # let it take its lock first
until $SSH 'flock -n /workspace/runs/.start.lock true' 2>/dev/null; do sleep 15; done
bash "$HERE/status.sh" localhost "$PORT"
$SSH 'grep -q "installed from the wheels" /workspace/runs/start.log' || echo "WARNING: packages did not come from the wheels"
$SSH 'grep -q "checks done" /workspace/runs/start.log' || { $SSH 'tail -n 40 /workspace/runs/start.log'; echo "REHEARSAL FAILED"; exit 1; }
$SSH 'cat /workspace/runs/versions.json; tail -n 1 /workspace/runs/tests.log'
echo "rehearsal passed in $(( ($(date +%s) - started) / 60 )) min"
