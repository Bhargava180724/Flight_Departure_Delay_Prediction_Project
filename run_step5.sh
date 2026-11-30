#!/usr/bin/env bash
# Step 5 (extra analysis). Two tracks run side by side; LightGBM / random forest are capped at 12 threads each
# so the two tracks share the 24 cores instead of fighting over them.
#   ./run_step5.sh launch    start both tracks in the background (logs in logs/step5/)
#   ./run_step5.sh status    which scripts finished, failed or are running
# Track A: run_ablation.py (analysis A)
# Track B: oof_predictions -> threshold (D) -> error_analysis (G) -> calibration (B) -> explain_shap (C)
#          -> time_drift (E) -> class_imbalance (H) -> pca_sweep (F)
cd "$(dirname "$0")" || exit 1
PY=${PY:-.venv312/bin/python}
mkdir -p logs/step5

case "$1" in
launch)
  $PY - <<'E'
import json
c = json.load(open('configs/modelling.json'))
for m in ("lightgbm", "random_forest"):
    c["models"][m]["params"]["n_jobs"] = 12
json.dump(c, open('/tmp/modelling_step5.json', 'w'), indent=2)
E
  export FDDP_CONFIG=/tmp/modelling_step5.json
  (
    $PY -u run_ablation.py > logs/step5/A_ablation.log 2>&1; echo "A_ablation rc=$?" >> logs/step5/status.txt
  ) &
  (
    for s in "oof_predictions:analysis/oof_predictions.py" "D_threshold:analysis/threshold.py" "G_error_analysis:analysis/error_analysis.py" \
             "B_calibration:analysis/calibration.py" "C_shap:analysis/explain_shap.py" "E_time_drift:analysis/time_drift.py" \
             "H_class_imbalance:analysis/class_imbalance.py" "F_pca_sweep:analysis/pca_sweep.py"; do
      name=${s%%:*}; script=${s#*:}
      $PY -u $script > logs/step5/$name.log 2>&1; echo "$name rc=$?" >> logs/step5/status.txt
    done
  ) &
  echo "launched; follow with ./run_step5.sh status"
  ;;
status)
  echo "finished:"; cat logs/step5/status.txt 2>/dev/null
  echo; echo "running:"; ps aux | grep -E "run_ablation|analysis/" | grep -v grep | awk '{print $13, $14}'
  ;;
*) echo "usage: $0 launch|status" ;;
esac
