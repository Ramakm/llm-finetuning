#!/bin/sh
# torchrun pinned to this machine, so it also works when the hostname does not resolve.
#   scripts/launch.sh 2 scripts/ddp.py
n=$1; shift
here=$(cd "$(dirname "$0")" && pwd)
py=${PYTHON:-$here/../../.venv/bin/python}
exec "$py" -m torch.distributed.run --nproc-per-node "$n" --local-addr 127.0.0.1 \
  --master-addr 127.0.0.1 --master-port "${PORT:-29511}" "$@"
