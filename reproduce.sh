#!/bin/bash
# Reproduces the results of the paper from the stored planner outputs and scores (results/p13a, results/p14b, results/p23, results/p23rt, results/p26, results/p30, results/p36, results/p44, results/splits).
# Usage: ./reproduce.sh <clean|detected|errors|latent|shift|confirm|synthetic|test|paper> [parallel jobs, default 2; about 5 GB of memory per job]
set -euo pipefail
cd "$(dirname "$0")"; [ -d supervisor ] || cd ..
stage=${1:?clean, detected, errors, latent, shift, confirm, synthetic, test or paper}; J=${2:-2}; PY=${PYTHON:-python3}; mkdir -p results/p3 results/p24 results/p26 results/cache logs
ALL="dd dp gtrs_dense hydra_mdp gtrs_aug"; SHIFT="dd dp gtrs_dense hydra_mdp"
each() { s=$1; shift; printf '%s\n' "$@" | xargs -P "$J" -I{} sh -c "$PY supervisor/$s.py {} > logs/${s}_{}.log 2>&1 || { echo FAILED $s {}; exit 255; }"; }
one() { echo "== $1"; $PY supervisor/$1.py > "logs/$1.log" 2>&1; }
clean() {
  echo "== run_rq (first version of the supervisor)"; $PY supervisor/run_rq.py unused 'results/p14b/q*/gtrs_q*.npz,results/p13a/dd_q*.npz' results/p3/rq12_main.json > logs/run_rq.log 2>&1
  for s in run_rq13 build_cache; do one $s; done
  for s in run_extra run_cluster run_baselines2; do echo "== $s"; each $s $ALL; done
  for s in run_frontier run_rq4 run_rq5 latency; do one $s; done
}
review() {     # additional exploratory analyses: loss without fallback failures, selected rules, ablation with the correlation-aware test, transfer with GTRS-DP
  echo "== run_review"; each run_review $ALL; echo "== run_types"; each run_types $ALL   # run_types: collisions and departures separately, separate bounds
  echo "== run_rq5 (correlation-aware test)"; CLUSTER=1 $PY supervisor/run_rq5.py > logs/run_rq5_cluster.log 2>&1
  echo "== run_rq4 (five planning models)"; FIVE=1 $PY supervisor/run_rq4.py > logs/run_rq4_five.log 2>&1
}
case $stage in
  clean) clean; review; for s in export_roc select_scenes repair_types fig_extra; do one $s; done ;;
  detected)   # the same analyses with a check that receives only the detected objects; the results go to results/detected/p3
    mv results/p3 results/p3_all; mv results/cache results/cache_all; mkdir -p results/p3 results/cache results/detected
    trap 'rm -rf results/detected/p3; mv results/p3 results/detected/p3; rm -rf results/cache; mv results/p3_all results/p3; mv results/cache_all results/cache' EXIT
    export RT_MODE=rt_cv_perc; clean ;;
  errors)     # the run-time check with errors in its inputs; one folder of results for each kind of error: results/pert/<kind>/p3
    mv results/p3 results/p3_all; mv results/cache results/cache_all; mkdir -p results/pert; trap 'rm -rf results/p3 results/cache; mv results/p3_all results/p3; mv results/cache_all results/cache' EXIT
    for m in obj map dyn all; do
      echo "== $m"; export RT_MODE=rt_p_$m; rm -rf results/p3 results/cache; mkdir -p results/p3 results/cache; one build_cache; each run_cluster $ALL; one run_frontier; for s in run_review run_single run_types; do each $s $ALL; done
      rm -rf results/pert/$m; mkdir -p results/pert/$m; cp -r results/p3 results/pert/$m/p3
    done ;;
  shift)
    echo "== run_rq3"; $PY supervisor/run_rq3.py --models > logs/rq3_models.log 2>&1
    printf '%s\n' $SHIFT | xargs -P "$J" -I{} sh -c "$PY supervisor/run_rq3.py results/p23 {} > logs/run_rq3_{}.log 2>&1 || exit 255"
    each run_rq3_shiftcal $SHIFT; each run_single $ALL ;;   # run_single: single test of the run-time check, original and degraded inputs
  confirm)   # final calibration on all 95 drives, then the evaluation on the new drives (needs the cache of stage clean)
    rm -rf results/cache/new; mkdir -p results/cache/new/scores results/cache/new/npz
    for f in $(find results/p30/newscore -name 'part_*.csv.gz'); do q=$(echo "$f" | grep -oE '/q[1-4]/' | tr -d /); ln -s "$PWD/$f" "results/cache/new/scores/part_${q}_$(basename "$f" | sed 's/^part_//')"; done
    for f in $(find results/p30/newscore -name '*.npz'); do ln -s "$PWD/$f" "results/cache/new/npz/$(echo "$f" | tr / _)"; done
    for s in "freeze" "eval results/cache/new"; do echo "== run_confirm $s"; $PY supervisor/run_confirm.py $s > "logs/run_confirm_${s%% *}.log" 2>&1; done 
    echo "== run_confirm_types"; $PY supervisor/run_confirm_types.py results/cache/new > logs/run_confirm_types.log 2>&1
    each run_definitions $ALL ;;   # static contacts and interventions that keep the chosen plan
  synthetic) one test_ltt_synthetic; one test_cluster_synthetic; one test_cluster_synthetic2 ;;
  latent) mkdir -p results/cache/latents; for f in results/p36/q*/dd/c*.npz; do ln -sf "$PWD/$f" "results/cache/latents/$(echo "$f" | tr / _)"; done; echo "== run_latent"; $PY supervisor/run_latent.py dd results/cache/latents > logs/run_latent.log 2>&1 ;;   # needs the cache of stage clean
  test) echo "== test_deploy"; each test_deploy $ALL ;;
  paper) [ -f results/detected/p3/frontier.json ] && [ -f results/pert/all/p3/types_dd.json ] || { echo 'run the stages clean, detected and errors first'; exit 2; }; $PY supervisor/failure_types.py; $PY paper_output/make_results.py
    for x in rq3_dd.json:make_shift confirm.json:make_confirm; do [ -f results/p3/${x%%:*} ] && $PY paper_output/${x##*:}.py || echo "skipped ${x##*:}: run the stages shift and confirm first"; done; $PY paper_output/make_time.py ;;
  *) echo "unknown stage $stage"; exit 2 ;;
esac
echo "done: $stage"
