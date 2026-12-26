#!/usr/bin/env bash
# EXP-092 watcher (VPS). Polls the desktop every $WATCH092_SLEEP s (default 600) for up to
# $WATCH092_ROUNDS rounds (default 11, under the 2 hours background commands survive here).
#   - chain done: run finish092.sh, push the verdict, exit 0 (6 if the finish failed).
#   - a STOP line (mismatch, failed gate, question, crash): push it once, exit 3. Never relaunch.
#   - pause file present: never relaunch; push once when everything has stopped. A death or an
#     unclean restart during a pause is pushed as that (exit 4), never as a quiet pause.
#   - no process, no STOP: after a restart Windows recorded as planned, relaunch (it continues from
#     the last matched leg). After anything else push and exit 4, because on this machine a crash
#     is evidence about the memory, and Michael decides.
#   - unreachable: push once on the third poll in a row. Never a crash, never a relaunch.
#   - rounds used up: exit 5; re-arm it.
# $WATCH092_STATE/done holds the final exit code: a later run repeats it and pushes nothing.
set -u
SLEEP=${WATCH092_SLEEP:-600}
ROUNDS=${WATCH092_ROUNDS:-11}
STATE=${WATCH092_STATE:-/root/scratch/exp092}
HERE=$(cd "$(dirname "$0")" && pwd)
FINISH=${WATCH092_FINISH:-$HERE/finish092.sh}
HOST=desktop
DIR='D:\gpu083\repo\experiments\092_three_move_full_batch'
PS="powershell -NoProfile -ExecutionPolicy Bypass -File $DIR"
mkdir -p "$STATE"
push() {
  if [ -n "${WATCH092_PUSH:-}" ]; then "$WATCH092_PUSH" "$1" "$2"; return; fi
  local cfg=/root/.claude/secretary/pm-config.json server topic
  read -r server topic < <(python3 -c 'import json,sys; c=json.load(open(sys.argv[1])); print(c.get("ntfy_server","https://ntfy.sh"), c["ntfy_topic"])' "$cfg")
  curl -sf -m 15 -H "Title: $1" --data-binary "$2" "$server/$topic" >/dev/null || echo "push FAILED: $1"
}
finish() { echo "$1" > "$STATE/done"; push "$2" "$3"; exit "$1"; }
once() {  # flag, title, body
  [ -e "$STATE/$1" ] && return
  touch "$STATE/$1"; push "$2" "$3"
}
if [ -s "$STATE/done" ]; then code=$(cat "$STATE/done"); echo "already finished (exit $code)"; exit "$code"; fi
unreach=$(cat "$STATE/unreach" 2>/dev/null || echo 0)
for i in $(seq 1 "$ROUNDS"); do
  s=$(ssh -n -o ConnectTimeout=20 -o BatchMode=yes "$HOST" "$PS\\status092.ps1" 2>/dev/null | tr -d '\r')
  echo "$(date -u '+%F %T') ${s:-UNREACHABLE}"
  if [ -z "$s" ]; then
    unreach=$((unreach + 1)); echo "$unreach" > "$STATE/unreach"
    [ "$unreach" -eq 3 ] && push "EXP-092: desktop unreachable" "3 polls in a row with no answer. The run may still be going; nothing was changed."
  else
    unreach=0; echo 0 > "$STATE/unreach"
    case "$s" in *STOP:*) echo "CHAIN STOPPED"; finish 3 "EXP-092: stopped" "$s";; esac
    case "$s" in True\|*)
      echo "CHAIN DONE, finishing on the VPS"
      if out=$("$FINISH" 2>&1); then
        echo "$out"; finish 0 "EXP-092: verdict" "$(grep '^VERDICT' <<< "$out")"
      fi
      echo "$out"; finish 6 "EXP-092: run finished, the VPS checks did not" "$(tail -n 2 <<< "$out")";;
    esac
    dead=0; case "$s" in *"|py 0|ch 0|"*) dead=1;; esac
    case "$s" in
      *"|pause True|restart dirty|"*|*"|pause True|restart unknown|"*)
        [ "$dead" -eq 1 ] && finish 4 "EXP-092: the PC went down uncleanly while paused" "$s";;
      *"|pause True|"*)
        case "$s" in *PAUSED*|*"|restart clean|"*) ;; *) [ "$dead" -eq 1 ] && finish 4 "EXP-092: the run died before it paused" "$s";; esac
        [ "$dead" -eq 1 ] && once paused_pushed "EXP-092: paused, the GPU is free" "Everything has stopped. To continue, ask Claude, or run resume092.ps1 in $DIR";;
      *)
        rm -f "$STATE/paused_pushed"
        if [ "$dead" -eq 1 ]; then
          case "$s" in
            *"|restart clean|"*)
              r=$(ssh -n -o ConnectTimeout=20 -o BatchMode=yes "$HOST" "$PS\\launch092.ps1" 2>&1 | tr -d '\r'); echo "$r"
              case "$r" in
                LAUNCHED\ rv=0*) rm -f "$STATE/refused_pushed"; push "EXP-092: continued after a planned restart" "$r";;
                *) once refused_pushed "EXP-092: waiting to continue after a planned restart" "$r";;
              esac;;
            *) echo "DIED"; finish 4 "EXP-092: the run died, not relaunching" "$s";;
          esac
        fi;;
    esac
  fi
  [ "$i" -lt "$ROUNDS" ] && sleep "$SLEEP"
done
echo "ROUNDS DONE, still running"; exit 5
