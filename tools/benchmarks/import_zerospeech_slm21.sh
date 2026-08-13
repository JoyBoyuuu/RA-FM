#!/bin/bash
set -euo pipefail
WORKDIR=__RAFM_WORK__
PROJECT_DIR=$WORKDIR/flow-slm
DATA_ROOT=$PROJECT_DIR/external_data/zerospeech
ARCHIVE=$DATA_ROOT/downloads/sLM21.dataset.zip
APP_DIR=$DATA_ROOT/app
TMP_DIR=$DATA_ROOT/tmp
export APP_DIR TMP_DIR
[[ -s "$ARCHIVE" && -s "$APP_DIR/repo.json" ]]
mkdir -p "$TMP_DIR" "$DATA_ROOT/logs"
# zrc 0.9.4 probes online when repo.json is recent; the repository metadata was
# already cached on the login node, so keep this data-only import offline.
touch -d '8 days ago' "$APP_DIR/repo.json"
"$PROJECT_DIR/.venv-zrc/bin/zrc" datasets:import "$ARCHIVE" 2>&1 \
  | tee "$DATA_ROOT/logs/zrc_import.log"
[[ -s "$APP_DIR/datasets/sLM21-dataset/index.json" ]] || \
  find "$APP_DIR/datasets/sLM21-dataset" -name index.json -type f | rg -q .
