#!/usr/bin/env bash
# Step 4: tuned cross-validation (5 folds x 3 seeds, both checkpoints, all 10 models, variant "tuned").
#   ./run_step4.sh launch   start 6 background processes, each with its own output folder results/cv_s4_<name>
#   ./run_step4.sh status   progress of each process
#   ./run_step4.sh merge    merge the folders into results/cv (drops exact duplicates) and rebuild summary.csv
# Separate folders keep processes from writing the same results file (handbook: one output folder per job).
# Note: models run side by side, so fit_seconds is inflated compared with a run on an idle machine.
cd "$(dirname "$0")" || exit 1
PY=${PY:-.venv312/bin/python}
mkdir -p logs/step4

mkcfg() {  # name, then optional "model=n_jobs" caps for multi-threaded CPU models
  name=$1; shift
  CAPS="$*" NAME=$name $PY - <<'E'
import json, os
c = json.load(open('configs/modelling.json'))
c["output_dir"] = f"results/cv_s4_{os.environ['NAME']}"
for cap in os.environ["CAPS"].split():
    m, n = cap.split("=")
    c["models"][m]["params"]["n_jobs"] = int(n)
json.dump(c, open(f"/tmp/modelling_s4_{os.environ['NAME']}.json", "w"), indent=2)
E
}

run_group() {  # name, models..., (T30 then T360 sequentially unless CKPTS is set)
  name=$1; shift
  for ck in ${CKPTS:-T30 T360}; do
    $PY -u run_cv.py --config /tmp/modelling_s4_$name.json --models "$@" --checkpoints $ck \
        --params configs/best_params_$ck.json --variant tuned
  done
}

case "$1" in
launch)
  mkcfg light; mkcfg gbm lightgbm=12 random_forest=12; mkcfg ada_T30; mkcfg ada_T360; mkcfg gb_T30; mkcfg gb_T360
  (run_group light majority logreg pca_logreg decision_tree xgboost catboost) > logs/step4/light_gpu.log 2>&1 &
  (run_group gbm lightgbm random_forest) > logs/step4/lightgbm_rf.log 2>&1 &
  (CKPTS=T30 run_group ada_T30 adaboost) > logs/step4/adaboost_T30.log 2>&1 &
  (CKPTS=T360 run_group ada_T360 adaboost) > logs/step4/adaboost_T360.log 2>&1 &
  (CKPTS=T30 run_group gb_T30 gradient_boosting) > logs/step4/gradient_boosting_T30.log 2>&1 &
  (CKPTS=T360 run_group gb_T360 gradient_boosting) > logs/step4/gradient_boosting_T360.log 2>&1 &
  echo "launched; follow with ./run_step4.sh status"
  ;;
status)
  for f in logs/step4/*.log; do echo "$(basename $f .log): $(grep -c ' ROC ' $f) fits done; last: $(grep ' ROC ' $f | tail -1 | cut -c1-110)"; done
  ;;
merge)
  $PY - <<'E'
import glob, os
import pandas as pd
for c in ["T30", "T360"]:
    files = [f"results/cv/cv_{c}.csv"] + sorted(glob.glob(f"results/cv_s4_*/cv_{c}.csv"))
    d = pd.concat([pd.read_csv(f, dtype={"fold": str}).assign(variant=lambda x: x["variant"] if "variant" in x else "default") for f in files if os.path.exists(f)])
    d["variant"] = d["variant"].fillna("default")
    d = d.drop_duplicates(["checkpoint", "model", "variant", "fold", "seed"], keep="last")
    d.to_csv(f"results/cv/cv_{c}.csv", index=False)
    print(c, d.groupby(["variant", "model"]).size().unstack(0).to_string())
E
  $PY run_cv.py --models majority --seeds 0 | tail -25
  ;;
*) echo "usage: $0 launch|status|merge" ;;
esac
