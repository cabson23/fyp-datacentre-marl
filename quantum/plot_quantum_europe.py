"""
Generate thesis figures from quantum_rl_europe results.

Usage:
    python plot_quantum_europe.py

Outputs to results/quantum_rl_europe/figures/
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = 'results/quantum_rl_europe'
FIG_DIR = os.path.join(RESULTS_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

CITY_ORDER = ['NO_Oslo', 'SE_Stockholm', 'FR_Paris', 'ES_Madrid', 'DK_Copenhagen',
              'IT_Milan', 'DE_Frankfurt', 'NL_Amsterdam', 'CZ_Prague', 'PL_Warsaw']
CITY_LABELS = ['Oslo', 'Stockholm', 'Paris', 'Madrid', 'Copenhagen',
               'Milan', 'Frankfurt', 'Amsterdam', 'Prague', 'Warsaw']
CI_VALUES = {
    'NO_Oslo': 24, 'SE_Stockholm': 29, 'FR_Paris': 35, 'ES_Madrid': 121,
    'DK_Copenhagen': 218, 'IT_Milan': 270, 'DE_Frankfurt': 312,
    'NL_Amsterdam': 329, 'CZ_Prague': 331, 'PL_Warsaw': 548,
}

plt.rcParams.update({
    'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 11,
    'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 9,
    'figure.dpi': 100, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'axes.spines.top': False, 'axes.spines.right': False,
})


def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name), bbox_inches='tight')
    plt.close(fig)
    print(f"  saved {name}")


def load_all_results():
    results = {}
    for city in CITY_ORDER:
        path = os.path.join(RESULTS_DIR, f'{city}.json')
        if os.path.exists(path):
            with open(path) as f:
                results[city] = json.load(f)
    return results


def fig01_training_curves_grid(results):
    """10-panel grid showing training curves per city."""
    fig, axes = plt.subplots(2, 5, figsize=(18, 8), sharey=False)
    axes = axes.flatten()
    for i, city in enumerate(CITY_ORDER):
        ax = axes[i]
        if city not in results:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(CITY_LABELS[i])
            continue
        r = results[city]
        # Smooth with moving average
        def smooth(x, w=20):
            return np.convolve(x, np.ones(w)/w, mode='valid')
        c_rewards = r['classical']['episode_rewards']
        q_rewards = r['quantum']['episode_rewards']
        ax.plot(smooth(c_rewards), label='Classical', color='#2E86AB', lw=1.5)
        ax.plot(smooth(q_rewards), label='Quantum', color='#A23B72', lw=1.5)
        baseline = r['baseline']['baseline_avg_reward']
        ax.axhline(baseline, color='gray', linestyle='--', lw=1, alpha=0.7, label='Baseline')
        ax.set_title(f"{CITY_LABELS[i]} (CI={CI_VALUES[city]})")
        ax.set_xlabel('Episode')
        if i % 5 == 0:
            ax.set_ylabel('Episode reward')
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(frameon=False, loc='lower right')
    plt.suptitle('Quantum vs Classical DQN training across 10 European cities (20-ep smoothed)', y=1.01, fontsize=14)
    plt.tight_layout()
    save(fig, 'q01_training_curves_grid.png')


def fig02_final_reward_comparison(results):
    """Bar chart: final reward across cities (classical vs quantum vs baseline)."""
    cities = [c for c in CITY_ORDER if c in results]
    classical = [results[c]['classical']['final_avg_reward'] for c in cities]
    quantum = [results[c]['quantum']['final_avg_reward'] for c in cities]
    baseline = [results[c]['baseline']['baseline_avg_reward'] for c in cities]
    labels = [CITY_LABELS[CITY_ORDER.index(c)] for c in cities]
    
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(cities))
    w = 0.27
    ax.bar(x - w, baseline, w, label='Baseline (do-nothing)', color='#888888')
    ax.bar(x, classical, w, label='Classical DQN', color='#2E86AB')
    ax.bar(x + w, quantum, w, label='Quantum DQN', color='#A23B72')
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha='right')
    ax.set_ylabel('Final episode reward (avg of last 50)')
    ax.set_title('Quantum vs Classical: Final performance across 10 European cities')
    ax.legend(frameon=False); ax.grid(axis='y', alpha=0.3)
    save(fig, 'q02_final_reward_comparison.png')


def fig03_co2_reduction(results):
    """Paired bar chart: CO2 reduction by city, sorted by CI."""
    cities = [c for c in CITY_ORDER if c in results]
    classical_co2, quantum_co2 = [], []
    for c in cities:
        bl = results[c]['baseline']['baseline_avg_co2']
        cl = results[c]['classical']['final_avg_co2']
        qu = results[c]['quantum']['final_avg_co2']
        classical_co2.append((bl - cl) / bl * 100 if bl > 0 else 0)
        quantum_co2.append((bl - qu) / bl * 100 if bl > 0 else 0)
    labels = [f"{CITY_LABELS[CITY_ORDER.index(c)]}\n(CI={CI_VALUES[c]})" for c in cities]

    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(cities)); w = 0.38
    bars_c = ax.bar(x - w/2, classical_co2, w, label='Classical', color='#2E86AB')
    bars_q = ax.bar(x + w/2, quantum_co2, w, label='Quantum', color='#A23B72')

    for b in list(bars_c) + list(bars_q):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, h + 0.5, f'{h:.1f}',
                ha='center', va='bottom', fontsize=8)

    ax.axhline(0, color='black', lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('CO₂ reduction vs baseline (%)')
    ax.set_title('Carbon emission reduction by city (sorted by grid carbon intensity)')
    ax.legend(frameon=False); ax.grid(axis='y', alpha=0.3)

    ymax = max(max(classical_co2), max(quantum_co2))
    ax.set_ylim(0, ymax * 1.15)

    save(fig, 'q03_co2_reduction.png')


def fig04_parameter_efficiency(results):
    """Param count vs final performance — the key efficiency comparison."""
    if not results:
        return
    first = list(results.values())[0]
    classical_params = first['classical']['n_parameters']
    quantum_params = first['quantum']['n_parameters']
    
    cities = [c for c in CITY_ORDER if c in results]
    classical_perf = [results[c]['classical']['final_avg_reward'] for c in cities]
    quantum_perf = [results[c]['quantum']['final_avg_reward'] for c in cities]
    
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter([classical_params] * len(cities), classical_perf, s=120,
               color='#2E86AB', edgecolor='black', label='Classical (1,315 params)', zorder=3)
    ax.scatter([quantum_params] * len(cities), quantum_perf, s=120,
               color='#A23B72', edgecolor='black', label='Quantum (31 params)', zorder=3)
    
    # Annotate cities
    for i, c in enumerate(cities):
        label = CITY_LABELS[CITY_ORDER.index(c)]
        ax.annotate(label, (classical_params, classical_perf[i]),
                    xytext=(10, 0), textcoords='offset points', fontsize=8, color='#2E86AB')
        ax.annotate(label, (quantum_params, quantum_perf[i]),
                    xytext=(10, 0), textcoords='offset points', fontsize=8, color='#A23B72')
    
    ax.set_xscale('log')
    ax.set_xlabel('Trainable parameters (log scale)')
    ax.set_ylabel('Final episode reward')
    ax.set_title(f'Parameter efficiency: {classical_params/quantum_params:.0f}× fewer params')
    ax.legend(frameon=False); ax.grid(True, which='both', alpha=0.3)
    save(fig, 'q04_parameter_efficiency.png')


def fig05_training_time_comparison(results):
    """Wall-clock training time comparison."""
    cities = [c for c in CITY_ORDER if c in results]
    classical_t = [results[c]['classical']['training_time_sec'] for c in cities]
    quantum_t = [results[c]['quantum']['training_time_sec'] for c in cities]
    labels = [CITY_LABELS[CITY_ORDER.index(c)] for c in cities]
    
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(cities)); w = 0.4
    ax.bar(x - w/2, classical_t, w, label='Classical DQN', color='#2E86AB')
    ax.bar(x + w/2, quantum_t, w, label='Quantum DQN', color='#A23B72')
    ax.set_yscale('log')
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha='right')
    ax.set_ylabel('Training time (seconds, log scale)')
    ratio = np.mean([q/c for q, c in zip(quantum_t, classical_t) if c > 0])
    ax.set_title(f'Training wall-clock: Quantum ~{ratio:.0f}× slower (simulation overhead)')
    ax.legend(frameon=False); ax.grid(axis='y', alpha=0.3)
    save(fig, 'q05_training_time.png')


def fig06_co2_reduction_vs_ci(results):
    """Does carbon-aware learning correlate with grid CI variance?"""
    cities = [c for c in CITY_ORDER if c in results]
    ci_vals = [CI_VALUES[c] for c in cities]
    classical_co2 = []
    quantum_co2 = []
    for c in cities:
        bl = results[c]['baseline']['baseline_avg_co2']
        cl = results[c]['classical']['final_avg_co2']
        qu = results[c]['quantum']['final_avg_co2']
        classical_co2.append((bl - cl) / bl * 100 if bl > 0 else 0)
        quantum_co2.append((bl - qu) / bl * 100 if bl > 0 else 0)
    
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(ci_vals, classical_co2, s=100, color='#2E86AB', edgecolor='black',
               label='Classical', zorder=3)
    ax.scatter(ci_vals, quantum_co2, s=100, color='#A23B72', edgecolor='black',
               label='Quantum', marker='s', zorder=3)
    for i, c in enumerate(cities):
        label = CITY_LABELS[CITY_ORDER.index(c)]
        ax.annotate(label, (ci_vals[i], classical_co2[i]),
                    xytext=(7, 4), textcoords='offset points', fontsize=8)
    ax.axhline(0, color='black', lw=0.6)
    ax.set_xlabel('Grid CI (gCO₂/kWh)')
    ax.set_ylabel('CO₂ reduction vs baseline (%)')
    ax.set_title('Carbon savings vs grid CI: do dirtier grids show more learnable signal?')
    ax.legend(frameon=False); ax.grid(True, alpha=0.3)
    save(fig, 'q06_co2_vs_ci.png')


def fig07_violation_comparison(results):
    """ASHRAE violations: classical vs quantum (baseline = 0 by construction, omitted)."""
    cities = [c for c in CITY_ORDER if c in results]
    classical_v = [results[c]['classical']['final_avg_violations'] for c in cities]
    quantum_v = [results[c]['quantum']['final_avg_violations'] for c in cities]
    labels = [CITY_LABELS[CITY_ORDER.index(c)] for c in cities]

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(cities)); w = 0.38
    bars_c = ax.bar(x - w/2, classical_v, w, label='Classical', color='#2E86AB')
    bars_q = ax.bar(x + w/2, quantum_v, w, label='Quantum', color='#A23B72')

    for b in list(bars_c) + list(bars_q):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, h + 0.03, f'{h:.2f}',
                ha='center', va='bottom', fontsize=8)

    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha='right')
    ax.set_ylabel('ASHRAE violations per episode (lower is better)')
    ax.set_title('ASHRAE temperature violations across the ten European cities')
    ax.legend(frameon=False); ax.grid(axis='y', alpha=0.3)

    ymax = max(max(classical_v), max(quantum_v))
    ax.set_ylim(0, ymax * 1.18)

    save(fig, 'q07_violations.png')


def fig08_summary_table(results):
    """Create a publication-ready summary table as a figure."""
    cities = [c for c in CITY_ORDER if c in results]
    if not cities:
        return
    
    headers = ['City', 'CI', 'Baseline\nReward', 'Classical\nReward', 'Quantum\nReward',
               'Classical\nCO₂ saved', 'Quantum\nCO₂ saved']
    rows = []
    for c in cities:
        r = results[c]
        bl_co2 = r['baseline']['baseline_avg_co2']
        cl_co2 = r['classical']['final_avg_co2']
        qu_co2 = r['quantum']['final_avg_co2']
        cl_sav = (bl_co2 - cl_co2) / bl_co2 * 100 if bl_co2 > 0 else 0
        qu_sav = (bl_co2 - qu_co2) / bl_co2 * 100 if bl_co2 > 0 else 0
        rows.append([
            CITY_LABELS[CITY_ORDER.index(c)],
            CI_VALUES[c],
            f"{r['baseline']['baseline_avg_reward']:.2f}",
            f"{r['classical']['final_avg_reward']:.2f}",
            f"{r['quantum']['final_avg_reward']:.2f}",
            f"{cl_sav:+.1f}%",
            f"{qu_sav:+.1f}%",
        ])
    
    fig, ax = plt.subplots(figsize=(12, 0.6 * len(rows) + 1.5))
    ax.axis('off')
    table = ax.table(cellText=rows, colLabels=headers, loc='center',
                     cellLoc='center', colColours=['#e0e0e0']*len(headers))
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.5)
    ax.set_title('Quantum vs Classical DQN: Summary across 10 European cities')
    save(fig, 'q08_summary_table.png')

def fig09_co2_gap(results):
    """Diverging bar chart: Quantum minus Classical CO2 reduction, by CI."""
    cities = [c for c in CITY_ORDER if c in results]
    gaps = []
    for c in cities:
        bl = results[c]['baseline']['baseline_avg_co2']
        cl = results[c]['classical']['final_avg_co2']
        qu = results[c]['quantum']['final_avg_co2']
        cl_red = (bl - cl) / bl * 100 if bl > 0 else 0
        qu_red = (bl - qu) / bl * 100 if bl > 0 else 0
        gaps.append(qu_red - cl_red)
    labels = [f"{CITY_LABELS[CITY_ORDER.index(c)]}\n(CI={CI_VALUES[c]})" for c in cities]

    fig, ax = plt.subplots(figsize=(12, 5.5))
    colors = ['#2E8B57' if g >= 0 else '#C0392B' for g in gaps]
    bars = ax.bar(range(len(cities)), gaps, color=colors, edgecolor='black', lw=0.5)

    for b, g in zip(bars, gaps):
        offset = 0.4 if g >= 0 else -0.4
        va = 'bottom' if g >= 0 else 'top'
        ax.text(b.get_x() + b.get_width()/2, g + offset, f'{g:+.1f}',
                ha='center', va=va, fontsize=9)

    ax.axhline(0, color='black', lw=0.8)
    ax.set_xticks(range(len(cities)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Quantum − Classical CO₂ reduction (percentage points)')
    ax.set_title('Quantum performance gap relative to classical, by grid carbon intensity')
    ax.grid(axis='y', alpha=0.3)

    ymax = max(abs(min(gaps)), abs(max(gaps))) * 1.25
    ax.set_ylim(-ymax, ymax)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2E8B57', edgecolor='black', label='Quantum better'),
        Patch(facecolor='#C0392B', edgecolor='black', label='Classical better'),
    ]
    ax.legend(handles=legend_elements, frameon=False, loc='upper right')

    save(fig, 'q09_co2_gap.png')


def main():
    results = load_all_results()
    print(f"Loaded results for {len(results)} cities")
    if not results:
        print("No results found. Run train_quantum_europe.py first.")
        return
    
    fig01_training_curves_grid(results)
    fig02_final_reward_comparison(results)
    fig03_co2_reduction(results)
    fig04_parameter_efficiency(results)
    fig05_training_time_comparison(results)
    fig06_co2_reduction_vs_ci(results)
    fig07_violation_comparison(results)
    fig08_summary_table(results)
    fig09_co2_gap(results)
    
    print(f"\nAll figures in {FIG_DIR}/")


if __name__ == "__main__":
    main()
