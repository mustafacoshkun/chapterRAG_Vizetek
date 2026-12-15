#!/usr/bin/env bash
# İki derlem için özgün ve ASCII sorgularla bütün koşuları sırasıyla yeniden üretir.
set -euo pipefail
cd "$(dirname "$0")/.."
CP="zemberek/build:zemberek/lib/*"

python3 src/prepare.py data/ragturk/formal_5k/dataset/json work/ragturk
python3 src/prepare_law.py data/turkish_law work/law

for name in ragturk law; do
  java -Xmx6g -cp "$CP" Lemmatize < work/$name/lemma_input.tsv > work/$name/lemma_output.tsv
  python3 src/make_ascii.py work/$name work/${name}_ascii
  java -Xmx4g -cp "$CP" Lemmatize < work/${name}_ascii/lemma_input.tsv > work/${name}_ascii/query_lemmas.tsv
  cat work/${name}_ascii/doc_lemmas.tsv work/${name}_ascii/query_lemmas.tsv > work/${name}_ascii/lemma_output.tsv
done

cd src
python3 run_pilot.py ../work/ragturk ../results/ragturk e5,tre5
python3 run_pilot.py ../work/law ../results/law e5,tre5
for name in ragturk law; do
  for f in ../work/$name/doc_emb_*.npy; do ln -sf "$(cd "$(dirname "$f")" && pwd)/$(basename "$f")" ../work/${name}_ascii/; done
done
python3 run_pilot.py ../work/ragturk_ascii ../results/ragturk_ascii e5,tre5
python3 run_pilot.py ../work/law_ascii ../results/law_ascii e5,tre5
python3 fold_check.py ../work/ragturk ../work/ragturk_ascii ../results/ragturk_ascii/fold_check.json
python3 fold_check.py ../work/law ../work/law_ascii ../results/law_ascii/fold_check.json
python3 prompt_check.py ../work/ragturk ../results/ragturk/tre5_prompt_check.json
python3 prompt_check.py ../work/law ../results/law/tre5_prompt_check.json
python3 overlap_check.py ../results/overlap_check.json ragturk ../work/ragturk turkish_law ../work/law
