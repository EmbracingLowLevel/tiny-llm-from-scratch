#!/usr/bin/env bash
# Download TinyStories (V2, GPT-4 stories). The full training file is 2.2 GB;
# the video used only its first 300 MB, which is plenty for a 50M model and one evening.
set -euo pipefail
mkdir -p data
B=https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main
curl -L -o data/valid.txt "$B/TinyStoriesV2-GPT4-valid.txt"
curl -L -r 0-299999999 -o data/train.txt "$B/TinyStoriesV2-GPT4-train.txt"   # drop -r ... for the full file
