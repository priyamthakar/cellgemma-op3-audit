#!/usr/bin/env bash
# Cloud-neutral; launch from any directory after copying the repo and bundle.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
with_tahoex1=0
for arg in "$@"; do
  case "$arg" in
    --with-tahoex1) with_tahoex1=1 ;;
    *) echo "Unknown argument: $arg" >&2; exit 2 ;;
  esac
done
nvidia-smi
export HF_HUB_ENABLE_HF_TRANSFER=1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt 'transformers>=5.18.0' hf_transfer scikit-learn
python -c 'from transformers import Gemma4ForCausalLM; print(Gemma4ForCausalLM.__name__)'
if [[ "$with_tahoex1" == 1 ]]; then
  python -m venv .venv_tahoex1
  .venv_tahoex1/bin/python -m pip install --upgrade pip wheel setuptools
  # Separate interpreter: Tahoe/Composer requirements cannot downgrade Gemma's v5 stack.
  .venv_tahoex1/bin/python -m pip install torch packaging
  .venv_tahoex1/bin/python -m pip install tahoe-x1 mygene scikit-learn pandas numpy anndata --no-build-isolation
fi
python remote/preflight.py
