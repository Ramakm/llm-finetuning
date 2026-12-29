#!/bin/sh
# Run every notebook again, in the order they depend on each other. Results are saved inside the notebooks.
#   ./run_all.sh            everything
#   ./run_all.sh 07 11      only these projects
set -e
cd "$(dirname "$0")"
root=$PWD
[ $# -gt 0 ] || set -- 00 01 02 03 04 05 06 07 08 09 10 11 12 13
for n in "$@"; do
  for nb in "$n"-*/*.ipynb; do
    case $nb in *colab*|*/exercises.ipynb) continue;; esac       # needs a GPU / runs after the main notebook
    echo "== $nb"
    (cd "$(dirname "$nb")" && "$root/.venv/bin/jupyter" nbconvert --to notebook --execute --inplace \
      --ExecutePreprocessor.timeout=3600 "$(basename "$nb")")
  done
  if [ -f "$(echo "$n"-*/exercises.ipynb)" ]; then
    echo "== $n exercises"
    (cd "$n"-* && "$root/.venv/bin/jupyter" nbconvert --to notebook --execute --inplace \
      --ExecutePreprocessor.timeout=3600 exercises.ipynb)
  fi
done
echo "All done."
