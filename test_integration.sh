#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "Running sgc integration test…"
python test_integration.py
echo "Done."
