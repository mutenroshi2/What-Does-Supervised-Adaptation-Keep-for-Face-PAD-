#!/usr/bin/env bash
# Rerun probing_paired.py on all four backbones with per-sample score dumping
# for mlp2-sup. Probing numbers should reproduce the values you already have;
# the new output is scores_<tag>_mlp2-sup_s<seed>.npz for iso_metrics.py.
#
#   bash run_dumps.sh
#   tail -f logs/*.log        # watch progress

set -u
FEATS_DIR="${FEATS_DIR:?set FEATS_DIR to the folder holding the feats_*.npz caches}"
mkdir -p logs dumps
cd dumps || exit 1

run () {                       # run <tag> <features.npz>
  python ../probing_paired.py \
      --features "$2" \
      --seeds 5 \
      --dump-scores mlp2-sup \
      --tag "$1" \
      > "../logs/$1_dump.log" 2>&1 &
  echo "  started $1 (pid $!)"
}

echo "launching 4 backbones in parallel:"
run v2_clip    "$FEATS_DIR"/feats_all_v2_clip.npz
run v2_dino    "$FEATS_DIR"/feats_v2_dino.npz
run v2_resnet  "$FEATS_DIR"/feats_v2_resnet.npz
run v2_effnet  "$FEATS_DIR"/feats_v2_efficientnet.npz

wait
echo
echo "done. dumps written to dumps/ :"
ls -1 *.npz 2>/dev/null || echo "  NONE -- check logs/"