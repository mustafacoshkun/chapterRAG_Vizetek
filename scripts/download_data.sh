#!/usr/bin/env bash
# RAGTurk formal_5k alt kümesini ve turkish-law-corpus veri kümesini Hugging Face'ten sabit sürümleriyle indirir; istek sınırına takılırsa bekleyip kaldığı yerden sürdürür.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -c "
import time
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
jobs = [
    ('metunlp/ragturk', '86d35335d01b30869ab8eb392e380921fa1e2185', 'data/ragturk', ['formal_5k/dataset/json/*']),
    ('CtnkyaABC/turkish-law-corpus', '703183adbebea750908defc07301a63342ae9160', 'data/turkish_law', ['corpus/*', 'benchmark/*', 'README.md']),
]
for repo, revision, target, patterns in jobs:
    for attempt in range(30):
        try:
            snapshot_download(repo, repo_type='dataset', revision=revision, local_dir=target, allow_patterns=patterns, max_workers=2)
            break
        except (HfHubHTTPError, LocalEntryNotFoundError):
            if attempt == 29:
                raise
            print(repo, 'istek sınırı, 5 dakika bekleniyor', flush=True)
            time.sleep(300)
"
