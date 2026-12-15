#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
port=${1:-8765}
exec prlimit --as=8589934592 -- python3 -m http.server "$port" --bind 127.0.0.1

