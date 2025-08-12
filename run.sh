#!/usr/bin/env bash
set -euo pipefail

# -------- config you can tweak ----------
PYTHON=${PYTHON:-python3}
BACKEND_HOST=${BACKEND_HOST:-0.0.0.0}
BACKEND_PORT=${BACKEND_PORT:-8000}
FRONTEND_PORT=${FRONTEND_PORT:-5173}
MODELS_DIR=${MODELS_DIR:-models}
BACKEND_DIR=${BACKEND_DIR:-backend}
FRONTEND_DIR=${FRONTEND_DIR:-frontend}
UVICORN_MODULE=${UVICORN_MODULE:-backend.app:app}   # change if your app module is different
# ----------------------------------------

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

# -------- helper: kill on exit ----------
pids=()
cleanup() {
  echo ""
  echo "Shutting down…"
  for pid in "${pids[@]:-}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" || true
      wait "$pid" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT INT TERM

# -------- check models exist ------------
if ! ls "$MODELS_DIR"/bundle_*_features.pkl >/dev/null 2>&1 && \
   ! ls "$MODELS_DIR"/bundle_*_models.pkl >/dev/null 2>&1 && \
   ! ls "$MODELS_DIR"/*_5m_models.pkl >/dev/null 2>&1; then
  echo "WARNING: No saved model bundles found in '$MODELS_DIR/'."
  echo "The backend will start, but predictions may fail until you train & save bundles."
fi

# -------- Python venv for backend -------
if [ ! -d ".venv" ]; then
  echo "Creating virtualenv (.venv)…"
  $PYTHON -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

if [ -f "$BACKEND_DIR/requirements.txt" ]; then
  echo "Installing backend requirements…"
  pip install -U pip >/dev/null
  pip install -r "$BACKEND_DIR/requirements.txt"
fi

# -------- start backend -----------------
echo "Starting backend on http://$BACKEND_HOST:$BACKEND_PORT …"

# Environment:
#   RUN_MODE=serve  → your app must avoid retraining and only LOAD existing models
#   MODELS_DIR      → where saved bundles live; app should auto-pick latest per timeframe
export RUN_MODE=serve
export MODELS_DIR
export PYTHONUNBUFFERED=1

# Start uvicorn in background
uvicorn "$UVICORN_MODULE" --host "$BACKEND_HOST" --port "$BACKEND_PORT" --workers 1 &
pids+=($!)
BACK_PID=${pids[-1]}

# Wait for backend to accept connections (simple ping)
echo -n "Waiting for backend to be ready"
for i in {1..40}; do
  if curl -fs "http://$BACKEND_HOST:$BACKEND_PORT/docs" >/dev/null 2>&1; then
    echo " ✓"
    break
  fi
  echo -n "."
  sleep 0.5
done
echo ""

# -------- start frontend ----------------
echo "Starting frontend (Vite) on http://localhost:$FRONTEND_PORT …"
pushd "$FRONTEND_DIR" >/dev/null

if [ ! -d "node_modules" ]; then
  echo "Installing frontend deps…"
  npm install
fi

# Pass API base to frontend if needed
export VITE_API_BASE="http://$BACKEND_HOST:$BACKEND_PORT"

# Run Vite dev server in background
npm run dev -- --port "$FRONTEND_PORT" &
pids+=($!)
FRONT_PID=${pids[-1]}
popd >/dev/null

# -------- info banner -------------------
cat <<EOF

All set ✅

Backend:  http://$BACKEND_HOST:$BACKEND_PORT (RUN_MODE=serve, MODELS_DIR=$MODELS_DIR)
Frontend: http://localhost:$FRONTEND_PORT

• The dashboard polls /candles/{symbol} and calls /buy/{symbol}, /sell/{symbol}.
• Backend must LOAD existing model bundles at startup (no re-training).

Press Ctrl+C to stop both.

EOF

# -------- keep the script running -------
# Wait on both children; if one exits, keep the other until Ctrl+C
wait -n || true
wait || true
