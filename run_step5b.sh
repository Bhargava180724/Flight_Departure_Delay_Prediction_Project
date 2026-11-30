#!/usr/bin/env bash
# Extra analysis across ALL models (analyses A and E; analysis C is analysis/efficiency.py, run first, alone, on an idle machine).
#   ./run_step5b.sh launch    run every (analysis, model, checkpoint) job, 6 at a time (GPU models take turns on the GPU)
#   ./run_step5b.sh status    how many jobs have finished
#   ./run_step5b.sh finish    build the tables and charts from the finished jobs
cd "$(dirname "$0")" || exit 1
PY=${PY:-.venv312/bin/python}
mkdir -p logs/step5b

case "$1" in
launch)
  $PY - <<'E'
import json
c = json.load(open('configs/modelling.json'))
for m in ("lightgbm", "random_forest"):
    c["models"][m]["params"]["n_jobs"] = 4
json.dump(c, open('/tmp/modelling_step5b.json', 'w'), indent=2)
E
  export FDDP_CONFIG=/tmp/modelling_step5b.json
  jobs=/tmp/step5b_jobs.txt; : > $jobs
  for m in adaboost gradient_boosting; do for ck in T30 T360; do
    echo "A_${m}_${ck}|$PY -u analysis/ablation_all_models.py --model $m --checkpoint $ck" >> $jobs
  done; done
  for m in adaboost gradient_boosting; do for ck in T30 T360; do
    echo "E_${m}_${ck}|$PY -u analysis/oof_all_models.py --model $m --checkpoint $ck" >> $jobs
  done; done
  for ck in T30 T360; do
    echo "A_random_forest_${ck}|$PY -u analysis/ablation_all_models.py --model random_forest --checkpoint $ck" >> $jobs
    echo "E_random_forest_${ck}|$PY -u analysis/oof_all_models.py --model random_forest --checkpoint $ck" >> $jobs
  done
  for ck in T30 T360; do for m in catboost xgboost; do
    echo "A_${m}_${ck}|flock /tmp/gpu.lock $PY -u analysis/ablation_all_models.py --model $m --checkpoint $ck" >> $jobs
  done; done
  for ck in T30 T360; do for m in logreg pca_logreg decision_tree; do
    echo "A_${m}_${ck}|$PY -u analysis/ablation_all_models.py --model $m --checkpoint $ck" >> $jobs
    echo "E_${m}_${ck}|$PY -u analysis/oof_all_models.py --model $m --checkpoint $ck" >> $jobs
  done; done
  nohup bash -c "cat $jobs | xargs -P 6 -d '\n' -I{} bash -c 'name=\${1%%|*}; cmd=\${1#*|}; eval \$cmd > logs/step5b/\$name.log 2>&1; echo \"\$name rc=\$?\" >> logs/step5b/status.txt' _ '{}'; echo ALLDONE >> logs/step5b/status.txt" > /dev/null 2>&1 &
  echo "launched $(wc -l < $jobs) jobs; follow with ./run_step5b.sh status"
  ;;
status)
  echo "finished: $(grep -c rc= logs/step5b/status.txt 2>/dev/null) jobs; failed: $(grep -c 'rc=[1-9]' logs/step5b/status.txt 2>/dev/null)"
  grep 'rc=[1-9]' logs/step5b/status.txt 2>/dev/null; grep ALLDONE logs/step5b/status.txt 2>/dev/null
  ;;
finish)
  export FDDP_CONFIG=/tmp/modelling_step5b.json
  $PY -u analysis/ablation_all_models.py --report > logs/step5b/A_report.log 2>&1
  $PY -u analysis/error_analysis_models.py > logs/step5b/E_report.log 2>&1
  tail -3 logs/step5b/A_report.log logs/step5b/E_report.log
  ;;
*) echo "usage: $0 launch|status|finish" ;;
esac
