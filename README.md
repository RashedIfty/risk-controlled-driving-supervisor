# Dependable Deep Learning Planning Models for Autonomous Vehicles through Fallback Aware Statistical Risk Control

Code for the paper. The supervisor decides in every scene whether a vehicle executes the plan of an end-to-end planning model or a fallback plan, and the calibration limits the rate of catastrophic executed plans.

## Data

The stored outputs, scores and results are on Zenodo: https://doi.org/10.5281/zenodo.25664713

Download all `results_*.zip` files and unzip them in the main folder of this repository. This creates the folder `results/`.

```bash
for f in results_*.zip; do unzip -q "$f"; done
```

## What you can reproduce

You can reproduce every table and data figure from the stored outputs of the planning models. This needs no GPU and no sensor data. Repeating the inference of the planning models needs a GPU and the NAVSIM data. The figures with camera images also need the NAVSIM data, and the stages do not create them.

```bash
pip install -r requirements.txt
./reproduce.sh clean        # RQ1, RQ2, RQ4, ablation, baselines and figure data
./reproduce.sh detected     # the same analyses with detected objects only
./reproduce.sh errors       # the run-time check with errors in its inputs (four kinds of errors)
./reproduce.sh latent       # internal features of DiffusionDrive (run `clean` first)
./reproduce.sh shift        # RQ3, degraded inputs
./reproduce.sh confirm      # fixed rules on the new drives
./reproduce.sh synthetic    # validity of the tests on synthetic data (two simulations)
./reproduce.sh test         # the reusable module against the experiments
./reproduce.sh paper        # tables and figures
```

The second argument sets the number of parallel jobs (default 2). Each job needs about 5 GB of memory. Run `clean` first, because all stages except `synthetic`, `detected` and `errors` read its results. The stage `paper` also reads the results of `detected`, `errors`, `shift` and `confirm`. The results are written to `results/p3` (stage `detected`: `results/detected/p3`, stage `errors`: `results/pert`), and the log of each script is written to `logs`.

## Contents

| Path | Content |
|---|---|
| `supervisor/` | Features, risk model, fallback plans, calibration, baselines and all experiments |
| `supervisor/deploy.py` | Reusable module: calibration and the decision in one scene |
| `supervisor/run_single.py` | Test of the run-time check as the only rule, for original and degraded inputs |
| `supervisor/run_types.py`, `supervisor/run_confirm_types.py` | Collisions and departures from the drivable area separately, and calibration with separate bounds |
| `supervisor/run_confirm.py` | Evaluation of the frozen rules on the new drives |
| `supervisor/run_definitions.py` | Rate of contacts with static objects and share of interventions that keep the chosen plan |
| `inference/` | Kaggle scripts for the inference of the planning models, the degraded inputs and the scoring. The account names are placeholders (`kaggle-user-1` to `-4`), and some scripts expect the folder layout of our project. The scripts are documentation of the procedure and need changes before a new run |
| `results/p13a`, `results/p14b` | Outputs and scores of the five planning models on the 12,146 navtest scenes |
| `results/p26` | Results of the run-time check on the navtest scenes, one batch for each planning model |
| `results/p44` | Results of the run-time check with errors in its inputs |
| `results/pert` | Evaluation with these errors: objects (`obj`), pose on the map (`map`), vehicle motion (`dyn`) and all three (`all`) |
| `results/p36` | Internal features of DiffusionDrive for the navtest scenes |
| `results/p23`, `results/p23rt` | Outputs and scores with degraded inputs, and the results of the run-time check for them |
| `results/p30` | Outputs and scores on the 1,474 scenes from new drives |
| `results/splits` | Split of the drives into training drives and calibration/test drives |
| `paper_output/make_results.py`, `make_shift.py`, `make_confirm.py`, `make_time.py` | Create the tables and data figures of the paper |
| `paper_output/make_photos.py` | Creates the two figures with camera images. The images are part of the OpenScene dataset and are not included |
| `supervisor/select_scenes.py`, `supervisor/select_degraded_scene.py` | Select the scenes for these figures with fixed rules |

## Names in the code and in the paper

| Paper | Code |
|---|---|
| F1 to F4 | `F1_pdm`, `F2_brake_chosen`, `F3_brake_pdm`, `F4_lowrisk` |
| F5 | `F6_rtclose` |
| F6 | `F7_rtsafe` |
| First version of the supervisor | `run_rq.py` |
| Revised supervisor | `run_rq13.py` |
| Correlation-aware test | `run_cluster.py` (key `deff_binomial`) |
| Selection with the highest score / the fewest interventions, correlation-aware test | `cluster_<model>.json`, key `deff_binomial` / `frontier.json`, keys `<alpha>\|deff` and `min` |
| Run-time check, all objects / detected objects only | score mode `rt_cv` / `rt_cv_perc` |
| Run-time check with errors in its inputs | score modes `rt_p_obj`, `rt_p_map`, `rt_p_dyn` and `rt_p_all`. The environment variable `RT_MODE` selects the mode |

The code also contains a fallback plan `F5_rtbest`, which only the first version of the supervisor uses.

## Repeating the inference

GTRS-DP samples its candidates from a diffusion process, and GTRS-Dense scores these candidates together with its fixed vocabulary. The plans of these two models therefore differ between runs in single scenes. In a repeated run on 8 scenes with degraded inputs, the plans of Hydra-MDP were identical, and the plans of GTRS-DP differed by 1.2 to 2.6 m on average at the end of the plan. The stored outputs reproduce the values in the paper. A new inference run gives slightly different values.

## Notes on the code

The code in `supervisor/` produced the results in the paper. Some comments name `ANALYSIS_PLAN.md` with a section number. This file is the internal analysis plan and log of the project and is not included.

## Licenses

The code has the MIT license (`LICENSE`). The outputs of the planning models and the scores are derived from OpenScene and nuPlan. NAVSIM distributes OpenScene under the license CC BY-NC-SA 4.0, and the stored outputs on Zenodo have the same license. The terms of nuPlan also apply to them. We do not distribute camera images, LiDAR data or maps. The published weights of the planning models are available from their authors.
