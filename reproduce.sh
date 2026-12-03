#!/usr/bin/env bash
# Rebuilds the paper's tables and benchmark figure from data/ and checks the tables against the paper.
set -euo pipefail
cd "$(dirname "$0")"
"${PYTHON:-python3}" scripts/reproduce.py
