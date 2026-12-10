#!/bin/bash
# Installs llama.cpp, downloads the model and starts llama-server. vastx fills in the
# double-brace placeholders (see setup_script in main.rs).
set -euo pipefail
exec 9>/tmp/vastx-setup.lock
if ! flock -n 9; then
  echo "Setup started when the instance booted; waiting for it to finish"
  until flock -n 9; do
    [ -f {{GGUF}}.part ] && printf '\r  downloaded %s MB ' $(( $(stat -c %s {{GGUF}}.part) / 1000000 ))
    sleep 2
  done
  echo
fi
export DEBIAN_FRONTEND=noninteractive
if ! command -v curl >/dev/null || ! dpkg -s libgomp1 >/dev/null 2>&1; then
  echo "Installing system packages"
  apt-get update -qq && apt-get install -y -qq curl ca-certificates libgomp1 >/dev/null
fi
if [ ! -x /opt/llama/llama-server ]; then
  echo "Installing llama.cpp {{LLAMA_RELEASE}}"
  mkdir -p /opt/llama
  curl -fsSL --retry 3 {{RELEASE_URL}}/llama-{{LLAMA_RELEASE}}-{{BUILD}} | tar xz -C /opt/llama --strip-components=1
  curl -fsSL --retry 3 {{RELEASE_URL}}/cudart-llama-{{LLAMA_RELEASE}}-{{BUILD}} | tar xz -C /opt/llama --strip-components=1
fi
if [ ! -f {{GGUF}} ]; then
  echo "Downloading {{FILE}} from Hugging Face"
  mkdir -p /workspace/models
  curl -fL --retry 3 -C - -# -o {{GGUF}}.part {{URL}}
  mv {{GGUF}}.part {{GGUF}}
fi
if ! curl -sf http://127.0.0.1:{{PORT}}/health >/dev/null; then
  echo "Starting llama-server"
  pkill -f /opt/llama/llama-server || true
  cd /opt/llama
  LD_LIBRARY_PATH=/opt/llama nohup ./llama-server -m {{GGUF}} --alias {{NAME}} -ngl 999 \
    -c {{CONTEXT}} --host 127.0.0.1 --port {{PORT}} >/workspace/llama-server.log 2>&1 9>&- &
  for _ in $(seq 1 600); do
    curl -sf http://127.0.0.1:{{PORT}}/health >/dev/null && exit 0
    kill -0 $! 2>/dev/null || break
    sleep 0.5
  done
  echo "llama-server didn't start; last lines of /workspace/llama-server.log:" >&2
  tail -20 /workspace/llama-server.log >&2
  exit 1
fi
