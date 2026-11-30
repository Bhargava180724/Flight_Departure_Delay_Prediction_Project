#!/usr/bin/env bash
# Runs every handbook test with --overwrite (real retraining, no skipping) and writes the full output to logs/test_results/.
# Training happens in a sandbox copy of results/cv, so the real results are never modified. XGBoost runs on the GPU.
cd "$(dirname "$0")" || exit 1
PY=${PY:-.venv312/bin/python}
D=logs/test_results
SB=results/cv_testsandbox
mkdir -p "$D"
rm -f "$D"/*.txt
rm -rf "$SB" && cp -r results/cv "$SB"
REAL_BEFORE=$(sha256sum results/cv/*.csv)

$PY - <<'E'
import json
c = json.load(open('configs/modelling.json'))
c["output_dir"] = "results/cv_testsandbox"
c["models"]["xgboost"]["params"]["device"] = "cuda"
json.dump(c, open('/tmp/modelling_test.json', 'w'), indent=2)
p = json.load(open('configs/best_params.json'))
p["xgboost"]["device"] = "cuda"
json.dump(p, open('/tmp/best_params_test.json', 'w'), indent=2)
E

CFG="--config /tmp/modelling_test.json --overwrite"
run() { f=$1; shift
  { echo "# Command: python run_cv.py $* --overwrite   (sandbox: $SB, xgboost device=cuda)"
    echo "# Started: $(date)"; echo
    $PY run_cv.py $CFG "$@" 2>&1; rc=$?
    echo; echo "# Exit code: $rc"; echo "# Finished: $(date)"; } > "$D/$f"
}

{ echo "# git status"; git status; echo; echo "# git diff --stat"; git diff --stat; } > "$D/step1_git_status.txt" 2>&1
$PY verify_freeze.py > "$D/step2_verify_freeze.txt" 2>&1
$PY -m pytest -v > "$D/step3_pytest.txt" 2>&1
run step4_retrain_majority_logreg_xgboost.txt --models majority logreg xgboost
run step5_smoke_test.txt --models logreg --checkpoints T30 --folds 11 --seeds 0 --train-subsample 200000
run step6_overwrite.txt  --models logreg --checkpoints T30 --folds 11 --seeds 0 --train-subsample 200000
$PY -c "import pandas as pd; d=pd.read_csv('$SB/cv_T30.csv'); print(d.groupby(['model','variant']).size())" > "$D/step7_row_counts.txt" 2>&1

run gpu_test1_majority_logreg.txt --models majority logreg
run gpu_test2_lightgbm_T30_seed0.txt --models lightgbm --checkpoints T30 --seeds 0
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader >> "$D/gpu_test3_gpu_utilization.txt"; sleep 5; done ) & MON=$!
run gpu_test3_xgboost_best_params.txt --models xgboost --params /tmp/best_params_test.json
kill $MON
run gpu_test4_logreg_folds11_subsample.txt --models logreg --folds 11 --train-subsample 200000

{ echo "# Real results/cv untouched check (sha256 before vs after)"
  if [ "$REAL_BEFORE" == "$(sha256sum results/cv/*.csv)" ]; then echo "UNCHANGED"; else echo "CHANGED"; fi
  echo "$REAL_BEFORE"; } > "$D/step8_real_results_untouched.txt"
{ echo "# XGBoost on GPU"; $PY -c "
import xgboost as xgb, numpy as np, time
X=np.random.rand(200000,20);y=(X[:,0]+np.random.rand(200000)>1).astype(int)
t=time.time();xgb.XGBClassifier(device='cuda',tree_method='hist',n_estimators=100).fit(X,y);print('xgb cuda ok, fit seconds:',time.time()-t)"; nvidia-smi; } > "$D/extra_gpu_check.txt" 2>&1
rm -rf "$SB"
echo ALLDONE > /tmp/run_tests.done
