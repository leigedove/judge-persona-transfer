# source this before running any script: sets $PY and moves to the repository root
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PY="${PY:-python}"
export TOKENIZERS_PARALLELISM=false
cd "$ROOT"
