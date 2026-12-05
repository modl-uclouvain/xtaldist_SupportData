#!/bin/bash
# Run the full test suite for the refactored xtaldist_inv pipeline.
# This script is meant to be run manually after the implementation is complete.
#
# Usage:
#   cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
#   bash run_tests.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR"
TEST_DIR="$PROJECT_DIR/tests"

cd "$PROJECT_DIR" || exit 1

echo "Running tests from $TEST_DIR"
python -m pytest "$TEST_DIR" -v
