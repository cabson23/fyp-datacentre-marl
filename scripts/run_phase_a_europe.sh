#!/bin/bash
# Phase A Training Script - 10 European cities, default rewards
# Estimated time: ~60 hours (2.5 days)
# Run with: conda activate sustaindc && ./run_phase_a_europe.sh

cd ~/FYP/FYP-DataCenter-Cooling/sustaindc/dc-rl
YAML="harl/configs/envs_cfgs/sustaindc.yaml"

set_config() {
    local loc=$1
    sed -i '' "s/location:.*/location: $loc/" $YAML
    sed -i '' "s/cintensity_file:.*/cintensity_file: '$loc.csv'/" $YAML
    sed -i '' "s/ls_reward:.*/ls_reward: 'default_ls_reward'/" $YAML
    sed -i '' "s/dc_reward:.*/dc_reward: 'default_dc_reward'/" $YAML
    sed -i '' "s/bat_reward:.*/bat_reward: 'default_bat_reward'/" $YAML
    echo "============================================"
    echo "Phase A: $loc"
    echo "Time: $(date)"
    echo "============================================"
}

# 1. Oslo, Norway — Hydro dominant, ~24 gCO2/kWh
set_config NO_Oslo
python train_sustaindc.py --algo happo --exp_name happo_NO_Oslo

# 2. Stockholm, Sweden — Hydro + nuclear, ~29 gCO2/kWh
set_config SE_Stockholm
python train_sustaindc.py --algo happo --exp_name happo_SE_Stockholm

# 3. Paris, France — Nuclear dominant, ~35 gCO2/kWh
set_config FR_Paris
python train_sustaindc.py --algo happo --exp_name happo_FR_Paris

# 4. Madrid, Spain — Wind + solar + gas, ~121 gCO2/kWh
set_config ES_Madrid
python train_sustaindc.py --algo happo --exp_name happo_ES_Madrid

# 5. Copenhagen, Denmark — Wind + gas, ~218 gCO2/kWh
set_config DK_Copenhagen
python train_sustaindc.py --algo happo --exp_name happo_DK_Copenhagen

# 6. Milan, Italy — Gas + renewables, ~270 gCO2/kWh
set_config IT_Milan
python train_sustaindc.py --algo happo --exp_name happo_IT_Milan

# 7. Frankfurt, Germany — Mixed post-nuclear, ~312 gCO2/kWh
set_config DE_Frankfurt
python train_sustaindc.py --algo happo --exp_name happo_DE_Frankfurt

# 8. Amsterdam, Netherlands — Gas + wind, ~329 gCO2/kWh
set_config NL_Amsterdam
python train_sustaindc.py --algo happo --exp_name happo_NL_Amsterdam

# 9. Prague, Czech Republic — Coal + nuclear, ~331 gCO2/kWh
set_config CZ_Prague
python train_sustaindc.py --algo happo --exp_name happo_CZ_Prague

# 10. Warsaw, Poland — Coal dominant, ~548 gCO2/kWh
set_config PL_Warsaw
python train_sustaindc.py --algo happo --exp_name happo_PL_Warsaw

echo "============================================"
echo "Phase A Europe COMPLETE! Time: $(date)"
echo "10/10 cities finished."
echo "============================================"
