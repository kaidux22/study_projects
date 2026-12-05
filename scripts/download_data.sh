#!/usr/bin/env bash
# Download lab5 corpora (verified URLs). Idempotent: skips existing non-empty files.
set -u
cd /home/aproshichev/bb_clones/study_projects
mkdir -p data/pikabu data/2ch data/wmt17 data/news_commentary
dl() { # url out
  local url="$1" out="$2"
  if [ -s "$out" ]; then echo "SKIP $out"; return; fi
  echo "GET $url"
  curl -sfL --retry 3 --retry-delay 5 "$url" -o "$out.part" && mv "$out.part" "$out" && echo "OK $out $(du -h "$out" | cut -f1)" || echo "FAIL $url"
}
dl "https://huggingface.co/datasets/aiplatforms/Pikabushnik-RuDataset/resolve/main/pikabu_rudataset.parquet" data/pikabu/pikabu_rudataset.parquet
dl "https://huggingface.co/datasets/Vikhrmodels/2ch-24-09-2024/resolve/main/data/train-00000-of-00002.parquet" data/2ch/train-00000-of-00002.parquet
dl "https://huggingface.co/datasets/Vikhrmodels/2ch-24-09-2024/resolve/main/data/train-00001-of-00002.parquet" data/2ch/train-00001-of-00002.parquet
dl "https://huggingface.co/datasets/wmt/wmt17/resolve/main/ru-en/test-00000-of-00001.parquet" data/wmt17/ru-en-test.parquet
dl "https://huggingface.co/datasets/wmt/wmt17/resolve/main/ru-en/validation-00000-of-00001.parquet" data/wmt17/ru-en-validation.parquet
# News Commentary en-ru parallel (HF Helsinki-NLP, v12). NOTE: statmt.org
# news-commentary-v12.{ru,en}.gz are NOT line-aligned (274920 vs 439046) — do not use.
dl "https://huggingface.co/datasets/Helsinki-NLP/news_commentary/resolve/main/en-ru/train-00000-of-00001.parquet" data/news_commentary/en-ru-train.parquet
echo DONE