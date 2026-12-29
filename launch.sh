#!/usr/bin/env bash
# ogp — launch editable opencode-go-proxy with .env loaded
set -euo pipefail

ENV_FILE="${OPENCODE_GO_PROXY_ENV:-$HOME/.config/opencode-go-proxy/.env}"

if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  . "$ENV_FILE"
  set +a
fi

# Guard: key must be present and CR-free (classic paste bug)
if [[ -z "${OPENCODE_GO_API_KEY:-}" ]]; then
  echo "ogp: OPENCODE_GO_API_KEY not set (looked in $ENV_FILE)" >&2
  exit 1
fi
if [[ "$OPENCODE_GO_API_KEY" == *$'\r'* ]]; then
  echo "ogp: OPENCODE_GO_API_KEY contains CR; run:" >&2
  echo "  sed -i 's/\\r\$//' $ENV_FILE" >&2
  exit 1
fi

# Guard: codex binary — prefer .env value, fall back to PATH
if [[ -z "${OPENCODE_GO_PROXY_CODEX_BIN:-}" || ! -x "${OPENCODE_GO_PROXY_CODEX_BIN}" ]]; then
  if command -v codex >/dev/null 2>&1; then
    OPENCODE_GO_PROXY_CODEX_BIN="$(command -v codex)"
    export OPENCODE_GO_PROXY_CODEX_BIN
  else
    echo "ogp: codex CLI not found and OPENCODE_GO_PROXY_CODEX_BIN unset/invalid" >&2
    exit 1
  fi
fi

exec "$HOME/src/opencode-go-proxy/.venv/bin/opencode-go-proxy" "$@"