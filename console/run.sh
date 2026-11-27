#!/usr/bin/env bash
# PM console launcher: the Streamlit app and the ttyd web terminal, in tmux session "pm-console".
# Both listen on 127.0.0.1 only; reach them from your PC through an SSH tunnel:
#   ssh -N -L 8510:localhost:8510 -L 7681:localhost:7681 gpu-host      then open http://localhost:8510
#
#   ./run.sh start | stop | restart | status
set -euo pipefail
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION=pm-console
APP_PORT="${PM_APP_PORT:-8510}"
TTYD_PORT="${PM_TTYD_PORT:-7681}"
mkdir -p "$APP_DIR/logs"

start() {
  if tmux has-session -t "$SESSION" 2>/dev/null; then echo "already running (tmux session $SESSION)"; status; return; fi
  [ -x "$APP_DIR/.venv/bin/streamlit" ] || { echo "missing .venv: see README.md, Install"; exit 1; }
  [ -x "$APP_DIR/bin/ttyd" ] || { echo "missing bin/ttyd: see README.md, Install"; exit 1; }
  tmux new-session -d -s "$SESSION" -n app -c "$APP_DIR" \
    "$APP_DIR/.venv/bin/streamlit run app.py --server.address 127.0.0.1 --server.port $APP_PORT \
       --server.headless true --browser.gatherUsageStats false 2>&1 | tee $APP_DIR/logs/app.log"
  # ttyd starts 'tmux new -A -s <name>' with <name> from the URL (?arg=<name>): one port, many terminals.
  # env -u TMUX: the terminals must not think they are nested inside this launcher's tmux session.
  tmux new-window -t "$SESSION" -n ttyd -c "$HOME" \
    "env -u TMUX $APP_DIR/bin/ttyd -i lo -p $TTYD_PORT -W -a -t fontSize=14 -t titleFixed=gpu-host \
       tmux new -A -s 2>&1 | tee $APP_DIR/logs/ttyd.log"
  sleep 3
  status
}

stop() {
  tmux kill-session -t "$SESSION" 2>/dev/null && echo "stopped (terminal sessions keep running)" || echo "not running"
}

status() {
  for p in "$APP_PORT" "$TTYD_PORT"; do
    if ss -lntH "sport = :$p" | grep -q .; then echo "port $p: listening"; else echo "port $p: not listening"; fi
  done
  echo "open: ssh -N -L $APP_PORT:localhost:$APP_PORT -L $TTYD_PORT:localhost:$TTYD_PORT gpu-host   ->  http://localhost:$APP_PORT"
}

case "${1:-start}" in
  start) start ;;
  stop) stop ;;
  restart) stop; sleep 1; start ;;
  status) status ;;
  *) echo "usage: $0 start|stop|restart|status"; exit 2 ;;
esac
