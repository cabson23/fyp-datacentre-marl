#!/bin/bash
# Train 3 Madrid energy-water sweep points sequentially: w45, w50, w55
# ~6.4h each, ~19h total. Run inside screen + caffeinate (see instructions).

cd ~/FYP/FYP-DataCenter-Cooling/sustaindc/dc-rl
YAML="harl/configs/envs_cfgs/sustaindc.yaml"

# Location + CI fixed once (Madrid throughout)
sed -i '' "s/location:.*/location: ES_Madrid/" $YAML
sed -i '' "s/cintensity_file:.*/cintensity_file: 'ES_Madrid.csv'/" $YAML

for preset in sweep_w45 sweep_w50 sweep_w55; do
    sed -i '' "s/ls_reward:.*/ls_reward: 'mo_ls_$preset'/" $YAML
    sed -i '' "s/dc_reward:.*/dc_reward: 'mo_dc_$preset'/" $YAML
    sed -i '' "s/bat_reward:.*/bat_reward: 'mo_bat_$preset'/" $YAML
    echo "============================================"
    echo "Training ES_Madrid - $preset   START: $(date)"
    echo "============================================"
    time python train_sustaindc.py --algo happo --exp_name "happo_ES_Madrid_$preset"
    echo "DONE $preset: $(date)"
done

echo "============================================"
echo "ALL 3 SWEEP POINTS COMPLETE: $(date)"
echo "============================================"
