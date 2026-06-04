#!/bin/bash
# Experiment: Madrid balanced + mo_bat_arb (w_e=0.00, w_c=0.80, w_w=0.20)
# Structural fix: removes CI-independent energy penalty for battery agent so
# the only gradient is the CI×energy cross-term, giving clean temporal arbitrage.
# SoC curriculum (uniform 30-70% init) retained from battery_model.py.
# Steps: 10M.  Run from dc-rl-bat-exp/ with sustaindc env active.
# Wrap with caffeinate: caffeinate -i bash run_bat_arb_madrid.sh

set -e
cd ~/FYP/FYP-DataCenter-Cooling/sustaindc/dc-rl-bat-exp
YAML="harl/configs/envs_cfgs/sustaindc.yaml"

sed -i '' "s/location:.*/location: ES_Madrid/"                     $YAML
sed -i '' "s/cintensity_file:.*/cintensity_file: 'ES_Madrid.csv'/" $YAML
sed -i '' "s/ls_reward:.*/ls_reward: 'mo_ls_balanced'/"            $YAML
sed -i '' "s/dc_reward:.*/dc_reward: 'mo_dc_balanced'/"            $YAML
sed -i '' "s/bat_reward:.*/bat_reward: 'mo_bat_arb'/"              $YAML

echo "============================================"
echo "ES_Madrid — battery arbitrage fix   START: $(date)"
echo "ls_reward:  mo_ls_balanced  (0.33/0.33/0.33)"
echo "dc_reward:  mo_dc_balanced  (0.33/0.33/0.33)"
echo "bat_reward: mo_bat_arb      (w_e=0.00, w_c=0.80, w_w=0.20)"
echo "SoC init:   uniform(0.30, 0.70) per episode reset"
echo "Steps:      10,000,000"
echo "============================================"

time python train_sustaindc.py \
    --algo happo \
    --exp_name "happo_ES_Madrid_balanced_bat_arb"

echo "============================================"
echo "DONE: $(date)"
echo "============================================"
