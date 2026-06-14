#!/usr/bin/env bash
set -euo pipefail

REMOTE_HOST="${REMOTE_HOST:-Tang-3-Wu}"
REMOTE_DIR="${REMOTE_DIR:-/NAS/yesh/FDL}"
INCLUDE_CACHE="false"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --include-cache)
      INCLUDE_CACHE="true"
      shift
      ;;
    --host)
      REMOTE_HOST="$2"
      shift 2
      ;;
    --remote-dir)
      REMOTE_DIR="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ssh "$REMOTE_HOST" "mkdir -p '$REMOTE_DIR'"

EXCLUDES=(
  --exclude '.git/'
  --exclude '__pycache__/'
  --exclude '*.pyc'
  --exclude '.pytest_cache/'
  --exclude 'logs/'
  --exclude 'results/'
  --exclude 'checkpoints/'
)

if [[ "$INCLUDE_CACHE" != "true" ]]; then
  EXCLUDES+=(--exclude 'data/cache/')
fi

rsync -az --info=progress2 "${EXCLUDES[@]}" "$ROOT_DIR/" "$REMOTE_HOST:$REMOTE_DIR/"
