#!/usr/bin/env bash
# Usage: scripts/smoke_test.sh [base_url]   (default http://localhost:8000)
# Waits for /ready (model download can take a few minutes on first start), then checks one prediction.
set -euo pipefail
BASE="${1:-http://localhost:8000}"

for i in $(seq 1 60); do
  if curl -fsS "$BASE/ready" >/dev/null 2>&1; then break; fi
  echo "waiting for $BASE/ready ($i/60)"; sleep 5
done
curl -fsS "$BASE/ready"; echo

LABEL=$(curl -fsS -X POST "$BASE/predict" -H 'Content-Type: application/json' \
  -d '{"text":"Company X misses earnings estimates, shares plunge 20%"}' \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["label"])')
echo "label=$LABEL"
test "$LABEL" = "negative"
curl -fsS "$BASE/metrics" | grep -q 'sentiment_predictions_total{label="negative"}'
echo "SMOKE TEST PASSED"
