#!/bin/bash
# Experiment: Madrid balanced, battery agent uses CI-weighted reward (w_e=0.1, w_c=0.7, w_w=0.2)
# ls and dc agents keep standard balanced weights (0.33, 0.33, 0.33).
# Run from dc-rl-bat-exp/ with the sustaindc conda env active.
# Wrap with caffeinate: caffeinate -i bash run_bat_exp_madrid.sh

set -e
cd ~/FYP/FYP-DataCenter-Cooling/sustaindc/dc-rl-bat-exp
YAML="harl/configs/envs_cfgs/sustaindc.yaml"

sed -i '' "s/location:.*/location: ES_Madrid/"                    $YAML
sed -i '' "s/cintensity_file:.*/cintensity_file: 'ES_Madrid.csv'/" $YAML
sed -i '' "s/ls_reward:.*/ls_reward: 'mo_ls_balanced'/"           $YAML
sed -i '' "s/dc_reward:.*/dc_reward: 'mo_dc_balanced'/"           $YAML
sed -i '' "s/bat_reward:.*/bat_reward: 'mo_bat_balanced_ci'/"     $YAML

echo "============================================"
echo "ES_Madrid — balanced_batci   START: $(date)"
echo "ls_reward:  mo_ls_balanced"
echo "dc_reward:  mo_dc_balanced"
echo "bat_reward: mo_bat_balanced_ci  (w_e=0.10, w_c=0.70, w_w=0.20)"
echo "============================================"

time python train_sustaindc.py \
    --algo happo \
    --exp_name "happo_ES_Madrid_balanced_batci"

echo "============================================"
echo "DONE: $(date)"
echo "============================================"
