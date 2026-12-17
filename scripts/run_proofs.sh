#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"
BIN="$(dirname "${PY}")"
OPTIMIZE="${BIN}/optimize"
EVALUATE="${BIN}/evaluate"
QUICK=0
[ "${1:-}" = "--quick" ] && QUICK=1
PORT=8000
URL="http://localhost:${PORT}"
FAILED=()
SERVER_PID=""

banner() { printf '\n[%s] ===== %s =====\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }

step() {
  local name="$1"
  shift
  banner "START ${name}"
  if "$@"; then
    banner "DONE  ${name}"
  else
    banner "FAIL  ${name}"
    FAILED+=("${name}")
  fi
}

cleanup() {
  if [ -n "${SERVER_PID}" ]; then kill "${SERVER_PID}" 2>/dev/null || true; fi
  if [ "${SKIP_DOCKER:-0}" != "1" ]; then docker compose down >/dev/null 2>&1 || true; fi
}
trap cleanup EXIT

if [ "${QUICK}" = "1" ]; then
  cat <<'TXT'
QUICK MODE. Expected time: about 5 minutes.
  3 example scenarios (~2 min), docker start (~2 min), 5-request load test (~1 min), hang test (~1 min)
  Saved to reports/quick/ so the full-run reports are not touched. finalize is skipped.
TXT
else
  cat <<'TXT'
FULL RUN. Expected time: 60-120 minutes (free keys can take longer because of rate limits).
  optimize --budget-usd 5          30-60 min
  3 frozen evaluations             20-40 min
  3 example scenarios              2-3 min
  docker build + 25-request load   5-10 min (the load test itself is bounded by the 180 s deadline)
  hang test                        1-3 min
  finalize                         under 1 min
Spend is capped: optimize $5, each evaluation has its own cap, load test $0.50.
TXT
fi

check_keys() {
  "${PY}" - <<'PYEOF'
import sys
from app.config import get_settings, load_models

settings = get_settings()
models = load_models(settings.models_config)
usable = [m.id for m in models.models if m.enabled and m.api_key()]
print("models with a key:", ", ".join(usable) or "none")
sys.exit(0 if usable else 1)
PYEOF
}

build_index_if_missing() {
  if [ -f data/index.json ]; then
    echo "data/index.json exists"
  else
    "${PY}" -m app.ingest.build
  fi
}

run_eval() {
  local file="$1" out="$2"
  if [ ! -f "${file}" ]; then
    echo "WARNING: ${file} missing, skipping"
    return 0
  fi
  "${EVALUATE}" --eval "${file}" --out "${out}" --no-cache
}

start_service() {
  if [ "${SKIP_DOCKER:-0}" = "1" ]; then
    "${PY}" -m uvicorn app.main:app --port "${PORT}" >/tmp/run_proofs_uvicorn.log 2>&1 &
    SERVER_PID=$!
  else
    docker compose up -d --build
  fi
  local i
  for i in $(seq 1 150); do
    if curl -fs "${URL}/health" >/dev/null 2>&1; then
      echo "service healthy after $((i * 2))s"
      return 0
    fi
    sleep 2
  done
  echo "service did not become healthy"
  return 1
}

stop_service() {
  if [ -n "${SERVER_PID}" ]; then
    kill "${SERVER_PID}" 2>/dev/null || true
    SERVER_PID=""
  elif [ "${SKIP_DOCKER:-0}" != "1" ]; then
    docker compose down
  fi
}

load_proof() {
  local requests="$1" out="$2"
  start_service
  local rc=0
  "${PY}" scripts/load_test.py --provider real --url "${URL}" --requests "${requests}" --out "${out}" || rc=$?
  stop_service
  return "${rc}"
}

step "keys" check_keys
step "build-index" build_index_if_missing

if [ "${QUICK}" = "1" ]; then
  mkdir -p reports/quick
  step "examples" "${EVALUATE}" --eval eval/scenarios.jsonl --only s01 s02 s03 --out reports/quick/examples --no-cache
  step "load-5" load_proof 5 reports/quick/load_test.txt
  step "hang" "${PY}" scripts/hang_test.py
else
  step "optimize" "${OPTIMIZE}" --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
  step "eval-dev" run_eval eval/scenarios.jsonl reports/eval_dev
  step "eval-heldout" run_eval eval/heldout.jsonl reports/eval_heldout
  step "eval-heldout2" run_eval eval/heldout2.jsonl reports/eval_heldout2
  step "examples" "${EVALUATE}" --eval eval/scenarios.jsonl --only s01 s02 s03 --out reports/examples/run --no-cache
  step "load-25" load_proof 25 reports/load_test.txt
  step "hang" "${PY}" scripts/hang_test.py
  step "finalize" "${PY}" scripts/finalize.py
fi

banner "SUMMARY"
if [ "${#FAILED[@]}" -eq 0 ]; then
  echo "ALL STEPS RAN. Now read the PASS/FAIL lines in reports/ (see PLAN.md section 6)."
else
  echo "FAILED STEPS: ${FAILED[*]}"
  echo "Re-run one step with the command shown in PLAN.md section 5."
  exit 1
fi
