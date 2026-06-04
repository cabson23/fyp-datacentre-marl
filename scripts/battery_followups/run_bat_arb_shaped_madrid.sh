#!/bin/bash
# Experiment: Madrid balanced + mo_bat_arb_shaped
# Battery reward has an explicit per-step arbitrage signal:
#   arb = delta_E_norm * (0.5 - norm_CI)   (dominant at weight 1.5)
# Rewards (charge AND low CI) or (discharge AND high CI) directly,
# without waiting for the agent to discover temporal credit assignment.
# SoC curriculum (uniform 30-70% init) retained.
# Steps: 10M.  Run from dc-rl-bat-exp/ with sustaindc env active.
# Wrap with caffeinate: caffeinate -i bash run_bat_arb_shaped_madrid.sh

set -e
cd ~/FYP/FYP-DataCenter-Cooling/sustaindc/dc-rl-bat-exp
YAML="harl/configs/envs_cfgs/sustaindc.yaml"

sed -i '' "s/location:.*/location: ES_Madrid/"                     $YAML
sed -i '' "s/cintensity_file:.*/cintensity_file: 'ES_Madrid.csv'/" $YAML
sed -i '' "s/ls_reward:.*/ls_reward: 'mo_ls_balanced'/"            $YAML
sed -i '' "s/dc_reward:.*/dc_reward: 'mo_dc_balanced'/"            $YAML
sed -i '' "s/bat_reward:.*/bat_reward: 'mo_bat_arb_shaped'/"       $YAML

echo "============================================"
echo "ES_Madrid — shaped arbitrage reward   START: $(date)"
echo "ls_reward:  mo_ls_balanced"
echo "dc_reward:  mo_dc_balanced"
echo "bat_reward: mo_bat_arb_shaped"
echo "  arb_signal = delta_E_norm * (0.5 - norm_CI), weight 1.5"
echo "  carbon cross-term weight 0.60, water 0.10"
echo "SoC init:   uniform(0.30, 0.70) per episode reset"
echo "Steps:      10,000,000"
echo "============================================"

time python train_sustaindc.py \
    --algo happo \
    --exp_name "happo_ES_Madrid_balanced_bat_arb_shaped"

echo "============================================"
echo "DONE: $(date)"
echo "============================================"
