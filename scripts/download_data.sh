#!/usr/bin/env bash
# RAGTurk formal_5k alt kümesini ve turkish-law-corpus veri kümesini Hugging Face'ten sabit sürümleriyle indirir.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('metunlp/ragturk', repo_type='dataset', revision='86d35335d01b30869ab8eb392e380921fa1e2185', local_dir='data/ragturk', allow_patterns=['formal_5k/dataset/json/*'])
snapshot_download('CtnkyaABC/turkish-law-corpus', repo_type='dataset', revision='703183adbebea750908defc07301a63342ae9160', local_dir='data/turkish_law', allow_patterns=['corpus/*', 'benchmark/*', 'README.md'])
"
