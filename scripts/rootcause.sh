#!/usr/bin/env bash
# Import one trajectory and run localisation + analysis, without the Studio UI.
#
#   ./scripts/rootcause.sh traj.json                # locate, then analyse the located step
#   ./scripts/rootcause.sh traj.json --dry-run      # pipeline only, no model calls
#   ./scripts/rootcause.sh traj.json --step 38      # skip localisation, analyse step 38
#   ./scripts/rootcause.sh traj.json --no-analyze   # stop after localisation
#   BASE=http://127.0.0.1:8100 ./scripts/rootcause.sh ...   # non-default port
#
# Needs curl and jq. Prints the run id, the located step, and the analysis record;
# everything else (steps, marks, artifacts) it tells you where to look.
set -euo pipefail

BASE="${BASE:-http://127.0.0.1:8100}"
FILE=""
STEP=""
DRY_RUN=false
DO_ANALYZE=true
SOURCE=""

while [ $# -gt 0 ]; do
  case "$1" in
    --step)       STEP="$2"; shift 2 ;;
    --source)     SOURCE="$2"; shift 2 ;;
    --dry-run)    DRY_RUN=true; shift ;;
    --no-analyze) DO_ANALYZE=false; shift ;;
    -h|--help)    sed -n '2,14p' "$0"; exit 0 ;;
    -*)           echo "unknown flag: $1" >&2; exit 2 ;;
    *)            FILE="$1"; shift ;;
  esac
done
[ -n "$FILE" ] || { echo "usage: $0 <traj.json> [--step N] [--dry-run] [--no-analyze]" >&2; exit 2; }
[ -f "$FILE" ] || { echo "no such file: $FILE" >&2; exit 2; }
command -v jq >/dev/null || { echo "jq is required" >&2; exit 2; }

TOKEN=""

# The csrf token changes on every restart, so a 403 means "fetch it again", not "give up".
# Anything else non-2xx is printed and exits: a silent empty answer here reads as "no result".
api() {
  local method="$1" path="$2" body="${3:-}"
  local out status attempt
  for attempt in 1 2 3; do
    [ -n "$TOKEN" ] || TOKEN=$(curl -sf "$BASE/api/meta" | jq -r .csrf_token)
    if [ -n "$body" ]; then
      out=$(curl -sS -X "$method" "$BASE$path" -H "x-studio-csrf: $TOKEN" \
            -H 'content-type: application/json' -d "$body" -w $'\n%{http_code}')
    else
      out=$(curl -sS -X "$method" "$BASE$path" -H "x-studio-csrf: $TOKEN" -w $'\n%{http_code}')
    fi
    status="${out##*$'\n'}"
    out="${out%$'\n'*}"
    case "$status" in
      2*) printf '%s' "$out"; return 0 ;;
      403) TOKEN=""; continue ;;                     # stale token: refetch and retry
      *)  echo "HTTP $status on $method $path" >&2; echo "$out" >&2; exit 1 ;;
    esac
  done
  echo "still 403 after refetching the csrf token — is something else answering on $BASE?" >&2
  exit 1
}

# Polls a task until it leaves "running". Long tasks take 30-90s; the interval is deliberately
# coarse so a bash loop does not beat on the server.
wait_for() {
  local kind="$1" id="$2" json status
  for _ in $(seq 1 180); do
    json=$(api GET "/api/$kind/$id")
    status=$(printf '%s' "$json" | jq -r .status)
    [ "$status" = "running" ] || { printf '%s' "$json"; return 0; }
    sleep 2
  done
  echo "gave up waiting for $kind/$id after 6 minutes" >&2
  return 1
}

say() { printf '\n\033[1m%s\033[0m\n' "$1"; }

say "1/4 import $FILE"
BODY=$(jq -n --arg name "$(basename "$FILE")" --rawfile content "$FILE" \
  '{filename:$name, content:$content}')
RUN=$(api POST /api/traces/import "$BODY" | tee /tmp/rootcause-import.$$ | jq -r '.runs[0]')
rm -f /tmp/rootcause-import.$$
[ -n "$RUN" ] && [ "$RUN" != "null" ] || { echo "import produced no run id" >&2; exit 1; }
echo "run: $RUN"

if [ -z "$STEP" ]; then
  say "2/4 localise"
  BODY=$(jq -n --arg source "$SOURCE" --argjson dry "$DRY_RUN" \
    '{source:$source, dry_run:$dry}')
  LOC=$(api POST "/api/runs/$RUN/localize" "$BODY" | jq -r .id)
  RESULT=$(wait_for localize "$LOC")
  printf '%s' "$RESULT" | jq '{status, step, route, usage, duration_s, error}'
  [ "$(printf '%s' "$RESULT" | jq -r .status)" = "done" ] || exit 1
  STEP=$(printf '%s' "$RESULT" | jq -r .step)
else
  say "2/4 localisation skipped (--step $STEP)"
fi

if [ "$DO_ANALYZE" = true ]; then
  say "3/4 analyse step $STEP"
  BODY=$(jq -n --arg source "$SOURCE" --argjson dry "$DRY_RUN" --argjson step "$STEP" \
    '{source:$source, dry_run:$dry, anchor:true, step:$step}')
  ANA=$(api POST "/api/runs/$RUN/analyze" "$BODY" | jq -r .id)
  RESULT=$(wait_for analyze "$ANA")
  printf '%s' "$RESULT" | jq '{status, step, duration_s, error,
    analysis: (.analysis | if . == null then null else {
      mode, responsible_step, headline, explanation,
      evidence, affected_component, defect_class} end),
    artifacts}'
  [ "$(printf '%s' "$RESULT" | jq -r .status)" = "done" ] || exit 1

  say "4/4 verdict (what a platform would read back)"
  api GET "/api/runs/$RUN/verdict" | jq '{run, step, component,
    step_failure, root_cause, chain, url}'
else
  say "3/4 analysis skipped (--no-analyze)"
fi

cat <<EOF

Run page (needs the UI assets, optional):  $BASE/#/runs/$RUN
Raw steps:      $BASE/api/runs/$RUN/steps
Marks:          $BASE/api/runs/$RUN/marks
Full artefacts: TraceSpider/data/diagnose/$RUN/{trajectory,htir}.json
EOF
