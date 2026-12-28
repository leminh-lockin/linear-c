#!/bin/bash
# Muse inbox plus a free Cloudflare quick tunnel (closes itself after 9 h). Stop with: lc/muse_bridge/up.sh stop
cd "$(dirname "$(readlink -f "$0")")/../.."; D=.night/muse; umask 077; mkdir -p $D/db
tmux kill-session -t =lc-muse-inbox 2>/dev/null; tmux kill-session -t =lc-muse-tunnel 2>/dev/null; tmux kill-session -t =lc-muse-tunnel2 2>/dev/null
[ "$1" = stop ] && { rm -f $D/url; echo stopped; exit; }
echo "claude:$(openssl rand -hex 24),muse:$(openssl rand -hex 24)" > $D/tokens   # new keys on every start
sed 's/.*muse://' $D/tokens > $D/API_KEY.txt
cat > $D/serve.sh <<'S'
export TOKENS="$(cat .night/muse/tokens)" DB=/db/inbox.db LEASE_SECONDS=1200 PORT=8791
L=(); for p in /lib /lib64 /bin; do [ -L $p ] && L+=(--symlink "$(readlink $p)" $p); done
exec bwrap --ro-bind /usr /usr "${L[@]}" --proc /proc --dev /dev --tmpfs /tmp --ro-bind lc/muse_bridge/server.py /server.py --bind .night/muse/db /db --remount-ro / --unshare-all --share-net --die-with-parent --cap-drop ALL /usr/bin/python3 -I /server.py
S
tmux new -d -s lc-muse-inbox "bash $D/serve.sh 2>> $D/server.log"; : > $D/tunnel.log
tmux new -d -s lc-muse-tunnel "timeout 9h $D/cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8791 2>> $D/tunnel.log"
for i in $(seq 80); do U=$(grep -oE 'https://[a-z0-9-]+(\.[a-z0-9-]+)*\.trycloudflare\.com' $D/tunnel.log | head -1); [ -n "$U" ] && break; sleep .5; done
[ -n "$U" ] || { tail -5 $D/tunnel.log; exit 1; }
echo "$U/mcp" > $D/url; sed "s|@URL@|$U/mcp|" lc/muse_bridge/prompt.txt > $D/PASTE_INTO_MUSE.txt; echo "tunnel up"
