#!/usr/bin/env bash
# Run the test suite with coverage, mirroring CI.
set -euo pipefail
cd "$(dirname "$0")/.."
pytest --cov=resona --cov-report=term-missing "$@"
