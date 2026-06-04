#!/bin/bash
# Phase B Training Script - 10 European cities × 5 presets = 50 runs
# Estimated time: ~300 hours (12-13 days)
# Run with: conda activate sustaindc && ./run_phase_b_europe.sh

cd ~/FYP/FYP-DataCenter-Cooling/sustaindc/dc-rl
YAML="harl/configs/envs_cfgs/sustaindc.yaml"

set_config() {
    local loc=$1 preset=$2
    sed -i '' "s/location:.*/location: $loc/" $YAML
    sed -i '' "s/cintensity_file:.*/cintensity_file: '$loc.csv'/" $YAML
    sed -i '' "s/ls_reward:.*/ls_reward: 'mo_ls_$preset'/" $YAML
    sed -i '' "s/dc_reward:.*/dc_reward: 'mo_dc_$preset'/" $YAML
    sed -i '' "s/bat_reward:.*/bat_reward: 'mo_bat_$preset'/" $YAML
    echo "============================================"
    echo "Phase B: $loc — $preset"
    echo "Time: $(date)"
    echo "============================================"
}

CITIES=(NO_Oslo SE_Stockholm FR_Paris ES_Madrid DK_Copenhagen IT_Milan DE_Frankfurt NL_Amsterdam CZ_Prague PL_Warsaw)
PRESETS=(balanced energy carbon water eco)

RUN=0
TOTAL=50

for city in "${CITIES[@]}"; do
    for preset in "${PRESETS[@]}"; do
        RUN=$((RUN + 1))
        set_config "$city" "$preset"
        echo "Run $RUN/$TOTAL"
        python train_sustaindc.py --algo happo --exp_name "happo_${city}_${preset}"
    done
done

echo "============================================"
echo "Phase B Europe COMPLETE! Time: $(date)"
echo "$TOTAL/$TOTAL runs finished."
echo "============================================"
