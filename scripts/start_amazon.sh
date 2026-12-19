#!/usr/bin/env bash
# Compatibility entry point for existing developer commands.
set -euo pipefail
exec bash "$(dirname "$0")/start_backend.sh" "$@"
