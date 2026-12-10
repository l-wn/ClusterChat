#!/usr/bin/env bash
# Start the public deploy: signal server, Caddy, Cloudflare tunnel. systemd
# supervises the processes; this script drives the three `clusterchat-*` user
# units. start and restart rebuild dist/ first, so the site serves current
# code. See `./start.sh help`, and docs/deploying.md for the units and
# .env.

set -euo pipefail

UNITS=(clusterchat-signal clusterchat-caddy clusterchat-cloudflared)

usage() {
    cat <<EOF
Usage: ./start.sh [start|stop|restart|status|logs|dev|deploy|demo]

  start     enable + start all three services (default)
  stop      stop all three (they stay enabled, so the next boot starts them again)
  restart   restart all three
  status    one-line state per service
  logs      follow all three logs together (Ctrl-C to stop watching)
  dev       run the dev site (Caddyfile.dev) and its own signaling server in
            the foreground, at http://localhost:8001
  deploy    copy the tracked files to DEPLOY_HOST (set in the env file) and restart
            the services there
  demo 4b|27b|status
            switch the public demo's model (DEMO_MODEL in the env file) on
            DEPLOY_HOST, or here when it is unset, and restart only the signal
            server. 4b runs on one visitor's 8 GB GPU; 27b needs about 32 GB
            (rented GPUs: tools/vast-demo.sh). Open tabs are told to reload.
EOF
}

build() { node "$(dirname "$0")/tools/build-site.mjs" > /dev/null; echo "built dist/"; }

start() {
    build
    systemctl --user daemon-reload
    systemctl --user enable --now "${UNITS[@]}"
    echo
    status
    echo
    echo "https://clusterchat.io/chat"
}

stop()    { systemctl --user stop "${UNITS[@]}"; }
restart() { build; systemctl --user daemon-reload; systemctl --user restart "${UNITS[@]}"; status; }

status() {
    for u in "${UNITS[@]}"; do
        printf '%-28s %s\n' "$u" "$(systemctl --user is-active "$u" 2>&1)"
    done
}

logs() { journalctl --user -u clusterchat-signal -u clusterchat-caddy -u clusterchat-cloudflared -f; }

# Values are read literally, not sourced: a bcrypt hash contains `$`.
load_env() {
    local line
    while IFS= read -r line || [[ -n $line ]]; do
        line=${line%$'\r'}
        if [[ $line =~ ^([A-Z_][A-Z0-9_]*)=(.*)$ ]]; then
            export "${BASH_REMATCH[1]}=${BASH_REMATCH[2]}"
        fi
    done < "$HOME/.config/clusterchat/env"
    return 0
}

# The dev signaling server is separate from the deploy's, so dev tabs do not
# join the public mesh.
dev() {
    cd "$(dirname "$0")"
    load_env
    PORT=8081 node signal-server.js &
    local sig=$!
    trap "kill $sig 2>/dev/null || true" EXIT
    echo "dev: http://localhost:8001/ (the chat: http://localhost:8001/chat?direct=1)"
    caddy run --config Caddyfile.dev
}

# Sends the working tree's tracked files, committed or not. DEPLOY_HOST
# (user@host) comes from the environment or the env file.
deploy() {
    cd "$(dirname "$0")"
    [[ -n ${DEPLOY_HOST:-} ]] || load_env
    [[ -n ${DEPLOY_HOST:-} ]] || { echo "set DEPLOY_HOST=user@host in ~/.config/clusterchat/env" >&2; exit 1; }
    git ls-files -z | rsync -a --from0 --files-from=- ./ "$DEPLOY_HOST:Code/ClusterChat/"
    ssh "$DEPLOY_HOST" 'cd Code/ClusterChat && npm ci --omit=dev --no-audit --no-fund > /dev/null && XDG_RUNTIME_DIR=/run/user/$(id -u) ./start.sh restart'
}

# The public demo's model. Runs on DEPLOY_HOST when set, else here. The env
# file is rewritten without its old DEMO_MODEL line (a copy is kept as
# env.bak) and only the signal server restarts: no rebuild, no Caddy restart.
demo() {
    local id
    case "${1:-status}" in
        4b)  id=qwen3.5-4b ;;
        27b) id=qwen3.8-27b ;;
        status) id= ;;
        *) echo "usage: ./start.sh demo 4b|27b|status" >&2; exit 1 ;;
    esac
    local script='set -e
# The env file holds secrets (TURN_SECRET, tokens): so must its backup.
umask 077
f=$HOME/.config/clusterchat/env
mkdir -p "$(dirname "$f")"
[ -f "$f" ] || touch "$f"
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
if [ -n "$1" ]; then
    cp -p "$f" "$f.bak"
    chmod 600 "$f.bak"
    grep -v "^DEMO_MODEL=" "$f.bak" > "$f" || true
    echo "DEMO_MODEL=$1" >> "$f"
    chmod 600 "$f"
    since=$(date "+%Y-%m-%d %H:%M:%S")
    systemctl --user restart clusterchat-signal
    for i in $(seq 1 40); do
        line=$(journalctl --user -u clusterchat-signal --since "$since" -o cat 2>/dev/null | grep "public demo:" | tail -1 || true)
        [ -n "$line" ] && break
        sleep 0.5
    done
else
    line=$(journalctl --user -u clusterchat-signal -n 500 -o cat 2>/dev/null | grep "public demo:" | tail -1 || true)
fi
echo "env:     $(grep "^DEMO_MODEL=" "$f" || echo "DEMO_MODEL unset (checkpoint.json demo)")"
echo "running:${line:- (no \"public demo:\" line in the log yet)}"'
    [[ -n ${DEPLOY_HOST:-} || ! -f $HOME/.config/clusterchat/env ]] || load_env
    if [[ -n ${DEPLOY_HOST:-} ]]; then
        echo "on $DEPLOY_HOST"
        ssh "$DEPLOY_HOST" bash -s -- "$id" <<< "$script"
    else
        bash -c "$script" demo "$id"
    fi
}

case "${1:-start}" in
    start)   start ;;
    stop)    stop ;;
    restart) restart ;;
    status)  status ;;
    logs)    logs ;;
    dev)     dev ;;
    deploy)  deploy ;;
    demo)    demo "${2:-status}" ;;
    -h|--help|help) usage ;;
    *) echo "unknown command: $1" >&2; usage >&2; exit 1 ;;
esac
