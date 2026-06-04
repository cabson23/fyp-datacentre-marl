"""
Evaluation script for Phase B Europe - evaluates all 5 reward variants per city.
Runs each trained HAPPO model (5 presets per city), collects metrics.

Usage:
    python eval_phase_b_europe.py
    python eval_phase_b_europe.py --cities NO_Oslo SE_Stockholm   # specific cities only

Output:
    results/evaluation_phase_b/evaluation_summary.csv
    results/evaluation_phase_b/detailed_{location}_{preset}.csv
"""

import os
import sys
import glob
import json
import argparse
import warnings
import numpy as np
import pandas as pd
from datetime import datetime

warnings.filterwarnings('ignore')
sys.path.insert(0, os.getcwd())

from harl.runners import RUNNER_REGISTRY
from harl.utils.trans_tools import _t2n

ALL_LOCATIONS = [
    'NO_Oslo', 'SE_Stockholm', 'FR_Paris', 'ES_Madrid', 'DK_Copenhagen',
    'IT_Milan', 'DE_Frankfurt', 'NL_Amsterdam', 'CZ_Prague', 'PL_Warsaw'
]
PRESETS = ['balanced', 'energy', 'carbon', 'water', 'eco']
RESULTS_BASE = 'results/sustaindc'
ALGO = 'happo'
NUM_EVAL_EPISODES = 1
OUTPUT_DIR = 'results/evaluation_phase_b'

LOCATION_NAMES = {
    'NO_Oslo': 'Oslo', 'SE_Stockholm': 'Stockholm', 'FR_Paris': 'Paris',
    'ES_Madrid': 'Madrid', 'DK_Copenhagen': 'Copenhagen', 'IT_Milan': 'Milan',
    'DE_Frankfurt': 'Frankfurt', 'NL_Amsterdam': 'Amsterdam',
    'CZ_Prague': 'Prague', 'PL_Warsaw': 'Warsaw',
}


def find_model_path(location, preset):
    """Find the latest seed folder for a city+preset combination."""
    exp_name = f'{ALGO}_{location}_{preset}'
    base = os.path.join(RESULTS_BASE, location, ALGO, exp_name)
    seed_dirs = sorted(glob.glob(os.path.join(base, 'seed-*')))
    if not seed_dirs:
        return None
    return seed_dirs[-1]


def run_evaluation(location, preset, model_path):
    """Run RL evaluation for a specific city+preset."""
    print(f"  Evaluating {location} — {preset}...")

    config_path = os.path.join(model_path, 'config.json')
    with open(config_path, encoding='utf-8') as f:
        saved_config = json.load(f)

    algo_args = saved_config['algo_args']
    env_args = saved_config['env_args']
    main_args = saved_config['main_args']

    algo_args['train']['n_rollout_threads'] = 1
    algo_args['eval']['n_eval_rollout_threads'] = 1
    algo_args['train']['model_dir'] = os.path.join(model_path, 'models')
    algo_args['logger']['log_dir'] = OUTPUT_DIR
    algo_args['eval']['eval_episodes'] = NUM_EVAL_EPISODES
    algo_args['render']['use_render'] = False

    env_args['location'] = location
    env_args['cintensity_file'] = f'{location}.csv'

    # Update yaml so runner reads correct values
    yaml_path = os.path.join(os.getcwd(), 'harl/configs/envs_cfgs/sustaindc.yaml')
    if os.path.exists(yaml_path):
        with open(yaml_path, 'r') as f:
            yaml_content = f.read()
        import re
        yaml_content = re.sub(r'location:.*', f'location: {location}', yaml_content)
        yaml_content = re.sub(r'cintensity_file:.*', f"cintensity_file: '{location}.csv'", yaml_content)
        yaml_content = re.sub(r'ls_reward:.*', f"ls_reward: 'mo_ls_{preset}'", yaml_content)
        yaml_content = re.sub(r'dc_reward:.*', f"dc_reward: 'mo_dc_{preset}'", yaml_content)
        yaml_content = re.sub(r'bat_reward:.*', f"bat_reward: 'mo_bat_{preset}'", yaml_content)
        with open(yaml_path, 'w') as f:
            f.write(yaml_content)

    runner = RUNNER_REGISTRY[main_args["algo"]](main_args, algo_args, env_args)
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

        for i in range(1):
            step_data = {'timestep': timestep, 'location': location, 'preset': preset}
            if len(eval_infos[i]) > 0:
                ls_info = eval_infos[i][0]
                step_data.update({
                    'ls_tasks_in_queue': ls_info.get('ls_tasks_in_queue', None),
                    'ls_tasks_dropped': ls_info.get('ls_tasks_dropped', None),
                })
            if len(eval_infos[i]) > 1:
                dc_info = eval_infos[i][1]
                step_data.update({
                    'dc_ITE_total_power_kW': dc_info.get('dc_ITE_total_power_kW', None),
                    'dc_HVAC_total_power_kW': dc_info.get('dc_HVAC_total_power_kW', None),
                    'dc_total_power_kW': dc_info.get('dc_total_power_kW', None),
                    'dc_water_usage': dc_info.get('dc_water_usage', None),
                    'outside_temp': dc_info.get('outside_temp', None),
                })
            if len(eval_infos[i]) > 2:
                bat_info = eval_infos[i][2]
                step_data.update({
                    'bat_CO2_footprint': bat_info.get('bat_CO2_footprint', None),
                    'bat_avg_CI': bat_info.get('bat_avg_CI', None),
                })
            step_data['reward'] = float(np.sum(eval_rewards[i]))
            timestep_data.append(step_data)

        episode_rewards.append(float(np.sum(eval_rewards)))
        timestep += 1

        eval_dones_env = np.all(eval_dones, axis=1)
        eval_rnn_states[eval_dones_env == True] = np.zeros(
            ((eval_dones_env == True).sum(), runner.num_agents,
             runner.recurrent_n, runner.rnn_hidden_size), dtype=np.float32)
        eval_masks = np.ones((1, runner.num_agents, 1), dtype=np.float32)
        eval_masks[eval_dones_env == True] = np.zeros(
            ((eval_dones_env == True).sum(), runner.num_agents, 1), dtype=np.float32)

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
        'preset': preset,
        'avg_total_power_kW': df['dc_total_power_kW'].mean(),
        'avg_ITE_power_kW': df['dc_ITE_total_power_kW'].mean(),
        'avg_HVAC_power_kW': df['dc_HVAC_total_power_kW'].mean(),
        'total_CO2_kg': df['bat_CO2_footprint'].sum(),
        'avg_CO2_per_step': df['bat_CO2_footprint'].mean(),
        'total_water_usage': df['dc_water_usage'].sum(),
        'avg_water_usage': df['dc_water_usage'].mean(),
        'total_tasks_dropped': df['ls_tasks_dropped'].iloc[-1] if 'ls_tasks_dropped' in df.columns else None,
        'avg_carbon_intensity': df['bat_avg_CI'].mean(),
        'total_reward': sum(episode_rewards),
        'PUE': df['dc_total_power_kW'].mean() / df['dc_ITE_total_power_kW'].mean()
               if df['dc_ITE_total_power_kW'].mean() > 0 else None,
        'num_timesteps': len(df),
    }
    return summary, df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cities", nargs="+", default=ALL_LOCATIONS,
                        help="Which cities to evaluate (default: all 10)")
    args = parser.parse_args()

    print("=" * 70)
    print("SustainDC Phase B Europe - Evaluation")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"Cities: {', '.join(args.cities)}")
    print("=" * 70)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_summaries = []

    for location in args.cities:
        print(f"\n{'='*50}")
        print(f"City: {LOCATION_NAMES.get(location, location)}")
        print(f"{'='*50}")

        for preset in PRESETS:
            model_path = find_model_path(location, preset)
            if model_path is None:
                print(f"  {preset}: no model found, skipping")
                continue
            try:
                summary, df = run_evaluation(location, preset, model_path)
                all_summaries.append(summary)
                df.to_csv(os.path.join(OUTPUT_DIR, f'detailed_{location}_{preset}.csv'), index=False)
                print(f"  {preset:<10} Power: {summary['avg_total_power_kW']:>7.1f} kW, "
                      f"CO2: {summary['avg_CO2_per_step']:>8.1f}, "
                      f"Water: {summary['avg_water_usage']:>7.1f}, "
                      f"PUE: {summary['PUE']:.3f}")
            except Exception as e:
                print(f"  {preset}: ERROR — {e}")
                import traceback
                traceback.print_exc()

    if all_summaries:
        summary_df = pd.DataFrame(all_summaries)
        summary_path = os.path.join(OUTPUT_DIR, 'evaluation_summary.csv')
        summary_df.to_csv(summary_path, index=False)

        # Pretty print per-city tables
        print("\n" + "=" * 80)
        print("RESULTS: Phase B Europe — Multi-Objective Reward Variants")
        print("=" * 80)

        for location in args.cities:
            rows = [s for s in all_summaries if s['location'] == location]
            if not rows:
                continue
            print(f"\n{LOCATION_NAMES[location]}:")
            print(f"  {'Preset':<12} {'Power (kW)':>12} {'CO2/step':>12} {'Water (L)':>12} {'PUE':>8}")
            print(f"  {'-'*60}")
            for r in rows:
                print(f"  {r['preset']:<12} {r['avg_total_power_kW']:>12.1f} "
                      f"{r['avg_CO2_per_step']:>12.1f} {r['avg_water_usage']:>12.1f} "
                      f"{r['PUE']:>8.3f}")

        print(f"\n{'='*80}")
        print(f"Full results saved to: {summary_path}")

    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
