#!/bin/sh
set -eu
dsh_runtime_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
export PATH="$dsh_runtime_root/node/bin:$dsh_runtime_root/node_modules/.bin:$PATH"
exec "$dsh_runtime_root/node/bin/node" "$dsh_runtime_root/node_modules/.bin/dsh" "$@"
