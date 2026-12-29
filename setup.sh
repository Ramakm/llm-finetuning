#!/bin/sh
# One environment for all projects. Needs uv (https://docs.astral.sh/uv/) and, on a Mac, the Xcode command line tools.
set -e
cd "$(dirname "$0")"
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python cmake ninja
PATH="$PWD/.venv/bin:$PATH"
if [ "$(uname)" = Darwin ]; then        # some versions of the tools do not find their own C++ headers
  CXXFLAGS="-nostdinc++ -isystem $(xcrun --show-sdk-path)/usr/include/c++/v1"; export CXXFLAGS
fi
uv pip install --python .venv/bin/python -r requirements.txt
if [ ! -f third_party/llama.cpp/convert_hf_to_gguf.py ]; then    # the GGUF converter, at the version we tested
  mkdir -p third_party/llama.cpp && cd third_party/llama.cpp
  git init -q . && git remote add origin https://github.com/ggml-org/llama.cpp
  git sparse-checkout set --no-cone /convert_hf_to_gguf.py /conversion /gguf-py /LICENSE
  git fetch -q --depth 1 --filter=blob:none origin 333ab2e26dcde7a169f85dade54aa1de3845265d
  git checkout -q FETCH_HEAD
fi
echo "Ready. Next: ./run_all.sh, or .venv/bin/jupyter lab"
