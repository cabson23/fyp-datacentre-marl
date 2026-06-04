"""
Evaluation script for Phase A Europe - 10 European cities.
Runs each trained HAPPO model + ASHRAE baseline, collects metrics, outputs comparison CSV.

Usage:
    cd ~/FYP/FYP-DataCenter-Cooling/sustaindc/dc-rl
    python eval_phase_a_europe.py

Output:
    results/evaluation_europe/evaluation_summary.csv
    results/evaluation_europe/detailed_rl_{location}.csv
    results/evaluation_europe/detailed_baseline_{location}.csv
"""

import os
import sys
import glob
import json
import warnings
import numpy as np
import pandas as pd
from datetime import datetime

warnings.filterwarnings('ignore')
sys.path.insert(0, os.getcwd())

from harl.runners import RUNNER_REGISTRY
from harl.utils.trans_tools import _t2n
from utils.base_agents import BaseLoadShiftingAgent, BaseHVACAgent, BaseBatteryAgent

# ============================================================
# CONFIGURATION
# ============================================================
LOCATIONS = [
    'NO_Oslo', 'SE_Stockholm', 'FR_Paris', 'ES_Madrid', 'DK_Copenhagen',
    'IT_Milan', 'DE_Frankfurt', 'NL_Amsterdam', 'CZ_Prague', 'PL_Warsaw'
]
RESULTS_BASE = 'results/sustaindc'
ALGO = 'happo'
NUM_EVAL_EPISODES = 1  # 1 episode = 30 days of simulation
OUTPUT_DIR = 'results/evaluation_europe'

LOCATION_NAMES = {
    'NO_Oslo': 'Oslo, Norway',
    'SE_Stockholm': 'Stockholm, Sweden',
    'FR_Paris': 'Paris, France',
    'ES_Madrid': 'Madrid, Spain',
    'DK_Copenhagen': 'Copenhagen, Denmark',
    'IT_Milan': 'Milan, Italy',
    'DE_Frankfurt': 'Frankfurt, Germany',
    'NL_Amsterdam': 'Amsterdam, Netherlands',
    'CZ_Prague': 'Prague, Czech Republic',
    'PL_Warsaw': 'Warsaw, Poland',
}

CI_VALUES = {
    'NO_Oslo': 24, 'SE_Stockholm': 29, 'FR_Paris': 35, 'ES_Madrid': 121,
    'DK_Copenhagen': 218, 'IT_Milan': 270, 'DE_Frankfurt': 312,
    'NL_Amsterdam': 329, 'CZ_Prague': 331, 'PL_Warsaw': 548,
}


def find_model_path(location):
    """Find the latest seed folder for a given location."""
    base = os.path.join(RESULTS_BASE, location, ALGO, f'{ALGO}_{location}')
    seed_dirs = sorted(glob.glob(os.path.join(base, 'seed-*')))
    if not seed_dirs:
        print(f"  WARNING: No model found for {location} at {base}")
        return None
    return seed_dirs[-1]


def run_evaluation(location, model_path, use_baseline=False):
    """
    Run evaluation for a single location.
    Returns summary dict and timestep-level DataFrame.
    """
    mode = "BASELINE" if use_baseline else "RL"
    print(f"  Running {mode} evaluation for {location}...")

    config_path = os.path.join(model_path, 'config.json')
    with open(config_path, encoding='utf-8') as f:
        saved_config = json.load(f)

    algo_args = saved_config['algo_args']
    env_args = saved_config['env_args']
    main_args = saved_config['main_args']

    # Override settings for evaluation
    algo_args['train']['n_rollout_threads'] = 1
    algo_args['eval']['n_eval_rollout_threads'] = 1
    algo_args['train']['model_dir'] = os.path.join(model_path, 'models')
    algo_args['logger']['log_dir'] = OUTPUT_DIR
    algo_args['eval']['eval_episodes'] = NUM_EVAL_EPISODES
    algo_args['render']['use_render'] = False

    env_args['location'] = location
    env_args['cintensity_file'] = f'{location}.csv'
    
    # Also update the yaml on disk so the runner reads correct values
    yaml_path = os.path.join(os.getcwd(), 'harl/configs/envs_cfgs/sustaindc.yaml')
    if os.path.exists(yaml_path):
        with open(yaml_path, 'r') as f:
            yaml_content = f.read()
        import re
        yaml_content = re.sub(r'location:.*', f'location: {location}', yaml_content)
        yaml_content = re.sub(r'cintensity_file:.*', f"cintensity_file: '{location}.csv'", yaml_content)
        with open(yaml_path, 'w') as f:
            f.write(yaml_content)

    runner = RUNNER_REGISTRY[main_args["algo"]](main_args, algo_args, env_args)

    baseline_actors = {
        "agent_ls": BaseLoadShiftingAgent(),
        "agent_dc": BaseHVACAgent(),
        "agent_bat": BaseBatteryAgent(),
    }

    runner.prep_rollout()
    eval_episode = 0
    timestep_data = []

    eval_obs, eval_share_obs, eval_available_actions = runner.eval_envs.reset()
    eval_rnn_states = np.zeros(
        (1, runner.num_agents, runner.recurrent_n, runner.rnn_hidden_size),
        dtype=np.float32,
    )
    eval_masks = np.ones((1, runner.num_agents, 1), dtype=np.float32)

    timestep = 0
    episode_rewards = []

    while True:
        eval_actions_collector = []

        if use_baseline:
            for agent_id in range(runner.num_agents):
                agent_name = ['agent_ls', 'agent_dc', 'agent_bat'][agent_id]
                action = baseline_actors[agent_name].do_nothing_action_value
                eval_actions_collector.append(np.array([[action]]))
        else:
            for agent_id in range(runner.num_agents):
                eval_actions, temp_rnn_state = runner.actor[agent_id].act(
                    eval_obs[:, agent_id],
                    eval_rnn_states[:, agent_id],
                    eval_masks[:, agent_id],
                    eval_available_actions[:, agent_id]
                    if eval_available_actions[0] is not None else None,
                    deterministic=True,
                )
                eval_rnn_states[:, agent_id] = _t2n(temp_rnn_state)
                eval_actions_collector.append(_t2n(eval_actions))

        eval_actions = np.array(eval_actions_collector).transpose(1, 0, 2)

        (eval_obs, eval_share_obs, eval_rewards, eval_dones,
         eval_infos, eval_available_actions) = runner.eval_envs.step(eval_actions)

        # Collect per-timestep metrics
        for i in range(1):
            step_data = {'timestep': timestep, 'location': location, 'mode': mode}

            if len(eval_infos[i]) > 0:
                ls_info = eval_infos[i][0]
                step_data.update({
                    'ls_original_workload': ls_info.get('ls_original_workload', None),
                    'ls_shifted_workload': ls_info.get('ls_shifted_workload', None),
                    'ls_tasks_in_queue': ls_info.get('ls_tasks_in_queue', None),
                    'ls_tasks_dropped': ls_info.get('ls_tasks_dropped', None),
                })

            if len(eval_infos[i]) > 1:
                dc_info = eval_infos[i][1]
                step_data.update({
                    'dc_ITE_total_power_kW': dc_info.get('dc_ITE_total_power_kW', None),
                    'dc_HVAC_total_power_kW': dc_info.get('dc_HVAC_total_power_kW', None),
                    'dc_total_power_kW': dc_info.get('dc_total_power_kW', None),
                    'dc_crac_setpoint': dc_info.get('dc_crac_setpoint', None),
                    'dc_int_temperature': dc_info.get('dc_int_temperature', None),
                    'dc_water_usage': dc_info.get('dc_water_usage', None),
                    'outside_temp': dc_info.get('outside_temp', None),
                })

            if len(eval_infos[i]) > 2:
                bat_info = eval_infos[i][2]
                step_data.update({
                    'bat_CO2_footprint': bat_info.get('bat_CO2_footprint', None),
                    'bat_total_energy_with_battery_KWh': bat_info.get('bat_total_energy_with_battery_KWh', None),
                    'bat_total_energy_without_battery_KWh': bat_info.get('bat_total_energy_without_battery_KWh', None),
                    'bat_SOC': bat_info.get('bat_SOC', None),
                    'bat_avg_CI': bat_info.get('bat_avg_CI', None),
                })

            step_data['reward'] = float(np.sum(eval_rewards[i]))
            timestep_data.append(step_data)

        episode_rewards.append(float(np.sum(eval_rewards)))
        timestep += 1

        eval_dones_env = np.all(eval_dones, axis=1)
        eval_rnn_states[eval_dones_env == True] = np.zeros(
            ((eval_dones_env == True).sum(), runner.num_agents,
             runner.recurrent_n, runner.rnn_hidden_size),
            dtype=np.float32,
        )
        eval_masks = np.ones((1, runner.num_agents, 1), dtype=np.float32)
        eval_masks[eval_dones_env == True] = np.zeros(
            ((eval_dones_env == True).sum(), runner.num_agents, 1), dtype=np.float32
        )

        for eval_i in range(1):
            if eval_dones_env[eval_i]:
                eval_episode += 1

        if eval_episode >= NUM_EVAL_EPISODES:
            break

    runner.close()
    df = pd.DataFrame(timestep_data)

    summary = {
        'location': location,
        'location_name': LOCATION_NAMES[location],
        'mode': mode,
        'avg_total_power_kW': df['dc_total_power_kW'].mean(),
        'avg_ITE_power_kW': df['dc_ITE_total_power_kW'].mean(),
        'avg_HVAC_power_kW': df['dc_HVAC_total_power_kW'].mean(),
        'total_CO2_kg': df['bat_CO2_footprint'].sum(),
        'avg_CO2_per_step': df['bat_CO2_footprint'].mean(),
        'total_water_usage': df['dc_water_usage'].sum(),
        'avg_water_usage': df['dc_water_usage'].mean(),
        'total_tasks_dropped': df['ls_tasks_dropped'].iloc[-1] if 'ls_tasks_dropped' in df.columns else None,
        'tasks_in_queue': df['ls_tasks_in_queue'].iloc[-1] if 'ls_tasks_in_queue' in df.columns else None,
        'avg_outside_temp': df['outside_temp'].mean(),
        'avg_int_temperature': df['dc_int_temperature'].mean(),
        'avg_crac_setpoint': df['dc_crac_setpoint'].mean(),
        'avg_energy_with_bat': df['bat_total_energy_with_battery_KWh'].mean(),
        'avg_carbon_intensity': df['bat_avg_CI'].mean(),
        'total_reward': sum(episode_rewards),
        'avg_reward_per_step': np.mean(episode_rewards),
        'PUE': df['dc_total_power_kW'].mean() / df['dc_ITE_total_power_kW'].mean()
               if df['dc_ITE_total_power_kW'].mean() > 0 else None,
        'num_timesteps': len(df),
    }

    return summary, df


def main():
    print("=" * 70)
    print("SustainDC Phase A Europe - Evaluation")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 70)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_summaries = []

    for location in LOCATIONS:
        print(f"\n{'='*50}")
        print(f"Evaluating: {LOCATION_NAMES[location]} ({location})")
        print(f"{'='*50}")

        model_path = find_model_path(location)
        if model_path is None:
            print(f"  Skipping {location} - no model found")
            continue

        print(f"  Model path: {model_path}")

        # Run RL evaluation
        try:
            rl_summary, rl_df = run_evaluation(location, model_path, use_baseline=False)
            all_summaries.append(rl_summary)
            rl_df.to_csv(os.path.join(OUTPUT_DIR, f'detailed_rl_{location}.csv'), index=False)
            print(f"  RL  - Power: {rl_summary['avg_total_power_kW']:.1f} kW, "
                  f"CO2: {rl_summary['avg_CO2_per_step']:.1f}, "
                  f"Water: {rl_summary['avg_water_usage']:.1f}, "
                  f"PUE: {rl_summary['PUE']:.3f}")
        except Exception as e:
            print(f"  ERROR in RL evaluation: {e}")
            import traceback
            traceback.print_exc()

        # Run ASHRAE baseline evaluation
        try:
            bl_summary, bl_df = run_evaluation(location, model_path, use_baseline=True)
            all_summaries.append(bl_summary)
            bl_df.to_csv(os.path.join(OUTPUT_DIR, f'detailed_baseline_{location}.csv'), index=False)
            print(f"  BL  - Power: {bl_summary['avg_total_power_kW']:.1f} kW, "
                  f"CO2: {bl_summary['avg_CO2_per_step']:.1f}, "
                  f"Water: {bl_summary['avg_water_usage']:.1f}, "
                  f"PUE: {bl_summary['PUE']:.3f}")
        except Exception as e:
            print(f"  ERROR in baseline evaluation: {e}")
            import traceback
            traceback.print_exc()

    # Save summary
    if all_summaries:
        summary_df = pd.DataFrame(all_summaries)
        summary_path = os.path.join(OUTPUT_DIR, 'evaluation_summary.csv')
        summary_df.to_csv(summary_path, index=False)

        # Print comparison table
        print("\n" + "=" * 90)
        print("RESULTS SUMMARY: RL Agent vs ASHRAE Baseline — Phase A Europe")
        print("=" * 90)
        print(f"{'Location':<22} {'RL Power':>10} {'BL Power':>10} {'Power Δ':>8} "
              f"{'RL CO2':>10} {'BL CO2':>10} {'CO2 Δ':>8} "
              f"{'Water Δ':>8} {'RL PUE':>8} {'BL PUE':>8}")
        print("-" * 90)

        for location in LOCATIONS:
            rl_row = [s for s in all_summaries if s['location'] == location and s['mode'] == 'RL']
            bl_row = [s for s in all_summaries if s['location'] == location and s['mode'] == 'BASELINE']

            if rl_row and bl_row:
                rl = rl_row[0]
                bl = bl_row[0]

                power_imp = ((bl['avg_total_power_kW'] - rl['avg_total_power_kW']) / bl['avg_total_power_kW']) * 100
                co2_imp = ((bl['avg_CO2_per_step'] - rl['avg_CO2_per_step']) / bl['avg_CO2_per_step']) * 100
                water_imp = ((bl['total_water_usage'] - rl['total_water_usage']) / bl['total_water_usage']) * 100

                print(f"{LOCATION_NAMES[location]:<22} "
                      f"{rl['avg_total_power_kW']:>10.1f} {bl['avg_total_power_kW']:>10.1f} {power_imp:>+7.1f}% "
                      f"{rl['avg_CO2_per_step']:>10.1f} {bl['avg_CO2_per_step']:>10.1f} {co2_imp:>+7.1f}% "
                      f"{water_imp:>+7.1f}% "
                      f"{rl['PUE']:>8.3f} {bl['PUE']:>8.3f}")

        print("=" * 90)
        print(f"\nFull results saved to: {summary_path}")

    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
