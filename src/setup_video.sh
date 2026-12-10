#!/bin/bash
# Installs PyTorch and Diffusers, downloads a video model and starts the worker
# (video_worker.py). vastx fills in the double-brace placeholders (see video_setup_script).
set -euo pipefail
exec 9>/tmp/vastx-setup.lock
if ! flock -n 9; then
  echo "Setup started when the instance booted; waiting for it to finish"
  until flock -n 9; do
    [ -d {{DIR}} ] && printf '\r  downloaded %s ' "$(du -sh {{DIR}} 2>/dev/null | cut -f1)"
    sleep 2
  done
  echo
fi
export DEBIAN_FRONTEND=noninteractive PATH=/root/.local/bin:$PATH
if ! command -v curl >/dev/null; then
  echo "Installing system packages"
  apt-get update -qq && apt-get install -y -qq curl ca-certificates >/dev/null
fi
if ! command -v uv >/dev/null; then
  echo "Installing uv {{UV_VERSION}}"
  curl -LsSf https://astral.sh/uv/{{UV_VERSION}}/install.sh | sh >/dev/null
fi
# Installed in place and marked done afterwards: a venv can't be moved, because its scripts
# keep the absolute path of its python.
if [ ! -f /opt/wan/.complete ]; then
  echo "Installing PyTorch and Diffusers"
  uv venv -q --allow-existing /opt/wan --python 3.12
  uv pip install -q --python /opt/wan/bin/python {{PACKAGES}}
  touch /opt/wan/.complete
fi
if [ ! -f {{DIR}}/.complete ]; then
  echo "Downloading {{REPO}}"
  /opt/wan/bin/python -c "from huggingface_hub import snapshot_download; \
snapshot_download(repo_id='{{REPO}}', revision='{{REVISION}}', local_dir='{{DIR}}')"
  touch {{DIR}}/.complete
fi
mkdir -p {{JOBS}}
cat > /opt/wan/worker.py.new <<'VASTX_WORKER'
{{WORKER}}VASTX_WORKER
# A newer vastx may bring a changed worker; a running old one is stopped so the new one starts.
if ! cmp -s /opt/wan/worker.py.new /opt/wan/worker.py; then
  mv /opt/wan/worker.py.new /opt/wan/worker.py
  kill "$(cat {{JOBS}}/worker.pid 2>/dev/null)" 2>/dev/null || true
  rm -f {{JOBS}}/READY
fi
if [ ! -f {{JOBS}}/READY ] || ! kill -0 "$(cat {{JOBS}}/worker.pid 2>/dev/null)" 2>/dev/null; then
  echo "Loading the model"
  rm -f {{JOBS}}/READY
  nohup /opt/wan/bin/python /opt/wan/worker.py {{DIR}} {{JOBS}} >/workspace/worker.log 2>&1 9>&- &
  for _ in $(seq 1 1200); do
    [ -f {{JOBS}}/READY ] && exit 0
    kill -0 $! 2>/dev/null || break
    sleep 0.5
  done
  echo "The video worker didn't start; last lines of /workspace/worker.log:" >&2
  tail -20 /workspace/worker.log >&2
  exit 1
fi
