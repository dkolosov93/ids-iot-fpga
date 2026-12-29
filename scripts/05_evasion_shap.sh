#!/usr/bin/env bash
# Step 5: evasion attacks, adversarial training, SHAP explanations, float vs 4-bit SHAP, masking test.
# Run from the repository root. GPUS="0 1" uses those GPUs (default: CPU only); P = parallel cells.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=code PYTHONHASHSEED=0 N_FEATURES=36
PY=.venv/bin/python
for t in 2 8 34; do for f in 0 1 2; do
  fast=; [ $t = 34 ] && fast=1
  EVASION_TAG=_f$f EVASION_FAST=$fast $PY code/evasion.py $t $f
done; done
for f in 0 1 2; do EVASION_TAG=_val_f$f EVASION_FAST=1 EVASION_VAL=0.01 $PY code/evasion.py 2 $f; done  # validation threshold
$PY code/adv_train.py 8 0,1,2          # adversarial training, 8 classes
$PY code/evasion_budget.py 2           # allowed change in bytes / ms / TTL (Table 6)
$PY code/merge_ev.py
$PY code/evasion_above10.py            # detection on the attack flows above 10 packets (Section 5.5)
$PY code/explain.py                    # TreeSHAP of LightGBM -> results/shap
for t in 2 8 34; do for s in 42 43 44; do
  CUDA_VISIBLE_DEVICES= $PY code/shap_float_dnn.py $t $s
  .venv-finn/bin/python code/shap_w4.py $t $s
done; done
$PY code/faith.py && .venv-finn/bin/python code/faith.py w4   # masking test (Table 9)
$PY code/shap_local_alerts.py          # single-alert explanations (Figure 3)
$PY code/explain.py results/cv_39 results/shap_39   # 39-feature models: SHAP share of Number
$PY code/number_flip.py                # counterfactual window test (Sections 5.5, 6)
