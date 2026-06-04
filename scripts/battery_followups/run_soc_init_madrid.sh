#!/bin/bash
# Experiment: Madrid balanced + non-zero initial SoC curriculum (30-70% uniform at reset)
# Battery reward: mo_bat_balanced_ci (w_e=0.10, w_c=0.70, w_w=0.20)
# Steps: 5M (half the standard run)
# Run from dc-rl-bat-exp/ with the sustaindc conda env active.
# Wrap with caffeinate: caffeinate -i bash run_soc_init_madrid.sh

set -e
cd ~/FYP/FYP-DataCenter-Cooling/sustaindc/dc-rl-bat-exp
YAML="harl/configs/envs_cfgs/sustaindc.yaml"

sed -i '' "s/location:.*/location: ES_Madrid/"                     $YAML
sed -i '' "s/cintensity_file:.*/cintensity_file: 'ES_Madrid.csv'/" $YAML
sed -i '' "s/ls_reward:.*/ls_reward: 'mo_ls_balanced'/"            $YAML
sed -i '' "s/dc_reward:.*/dc_reward: 'mo_dc_balanced'/"            $YAML
sed -i '' "s/bat_reward:.*/bat_reward: 'mo_bat_balanced_ci'/"      $YAML

echo "============================================"
echo "ES_Madrid — SoC-init curriculum   START: $(date)"
echo "ls_reward:  mo_ls_balanced"
echo "dc_reward:  mo_dc_balanced"
echo "bat_reward: mo_bat_balanced_ci  (w_e=0.10, w_c=0.70, w_w=0.20)"
echo "SoC init:   uniform(0.30, 0.70) per episode reset"
echo "Steps:      5,000,000"
echo "============================================"

time python train_sustaindc.py \
    --algo happo \
    --exp_name "happo_ES_Madrid_balanced_soc_init"

echo "============================================"
echo "DONE: $(date)"
echo "============================================"
