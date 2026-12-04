#!/usr/bin/env bash
# S7 training data, overnight on the laptop CPU (chirii/PLAN.md, S7). Safe to run again: every stage resumes where it
# stopped. Only one model is loaded at a time (15 GB RAM): the 7B writer for stages 1-3, then plain Qwen 1.5B for the
# replay answers. Progress: chirii/data/s7/build.log (stages) and chirii/data/s7/overnight.log (this script).
#     bash chirii/s7/run_overnight.sh [reader_target] [answer_target] [replay_target]
set -u
cd "$(dirname "$0")/../.."
READER=${1:-3000}; ANSWERS=${2:-1000}; REPLAY=${3:-1000}
PY=.venv/Scripts/python.exe
SERVER=models/llama.cpp/b12359/llama-server.exe
SEVEN=models/qwen7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
SMALL=models/qwen/qwen2.5-1.5b-instruct-q8_0.gguf
LOG=chirii/data/s7/overnight.log
mkdir -p chirii/data/s7
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
stop_servers() { taskkill //F //IM llama-server.exe >/dev/null 2>&1; sleep 3; }
start_server() {   # file alias port
  stop_servers
  "$SERVER" -m "$1" --alias "$2" --host 127.0.0.1 --port "$3" -c 8192 -np 4 -t 14 > "chirii/data/s7/server_$3.log" 2>&1 &
  for _ in $(seq 1 120); do
    curl -s "http://127.0.0.1:$3/v1/models" | grep -q "$2" && { say "server $2 ready on $3"; return 0; }
    sleep 5
  done
  say "server $2 did not start"; exit 1
}
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1

say "start: reader $READER, answers $ANSWERS, replay $REPLAY"
start_server "$SEVEN" qwen2.5-7b-instruct-q4_k_m 8081
$PY -m chirii.s7.build_data reader  --target "$READER"  || { say "reader stage failed"; stop_servers; exit 1; }
$PY -m chirii.s7.build_data answers --target "$ANSWERS" || { say "answers stage failed"; stop_servers; exit 1; }
$PY -m chirii.s7.build_data replayq --target "$REPLAY"  || { say "replayq stage failed"; stop_servers; exit 1; }
start_server "$SMALL" qwen2.5-1.5b-instruct-q8_0 8080
$PY -m chirii.s7.build_data replaya --url http://127.0.0.1:8080/v1 --model qwen2.5-1.5b-instruct-q8_0 || { say "replaya failed"; stop_servers; exit 1; }
stop_servers
$PY -m chirii.s7.build_data finish || { say "finish failed"; exit 1; }
say "done"
