#!/bin/bash
# Start / stop the Gradio frontend (scripts/webapp.py) in the background.
#   scripts/run_webapp.sh [--host 127.0.0.1] [--port 7860] [--sequential] ...   start (log: logs/webapp.log)
#   scripts/run_webapp.sh stop                                                  stop
#   scripts/run_webapp.sh status
cd "$(dirname "$0")/.." || exit 1
PIDF=logs/webapp.pid
mkdir -p logs
running() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }
case "$1" in
  stop)
    if running; then kill "$(cat "$PIDF")" && echo "stopped PID $(cat "$PIDF")"; rm -f "$PIDF"; else echo "not running"; fi
    exit 0 ;;
  status)
    if running; then echo "running, PID $(cat "$PIDF")"; tail -n 3 logs/webapp.log; else echo "not running"; fi
    exit 0 ;;
esac
if running; then echo "already running (PID $(cat "$PIDF")); use: $0 stop"; exit 1; fi
GRADIO_ANALYTICS_ENABLED=False nohup .venv/bin/python scripts/webapp.py "$@" > logs/webapp.log 2>&1 &
echo $! > "$PIDF"
echo "started PID $! (log: logs/webapp.log; models take ~1 min to load)"
