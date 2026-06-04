"""
Thesis figure generator v4 - unified Pareto scatter replaces panel grid.

Outputs to: results/thesis_figures_final/
"""

import os
import glob
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

warnings.filterwarnings('ignore')

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False

try:
    from scipy.spatial import ConvexHull
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

# ---- Configuration ----
PHASE_A_CSV = 'results/evaluation_europe/evaluation_summary.csv'
PHASE_B_CSV = 'results/evaluation_phase_b/evaluation_summary.csv'
COST_CSV = 'results/cost_analysis/cost_summary.csv'
TRAINING_RESULTS_BASE = 'results/sustaindc'
OUTPUT_DIR = 'results/thesis_figures_final'
os.makedirs(OUTPUT_DIR, exist_ok=True)

CITY_ORDER = ['NO_Oslo', 'SE_Stockholm', 'FR_Paris', 'ES_Madrid', 'DK_Copenhagen',
              'IT_Milan', 'DE_Frankfurt', 'NL_Amsterdam', 'CZ_Prague', 'PL_Warsaw']
CITY_LABELS = ['Oslo', 'Stockholm', 'Paris', 'Madrid', 'Copenhagen',
               'Milan', 'Frankfurt', 'Amsterdam', 'Prague', 'Warsaw']
CI_VALUES = {
    'NO_Oslo': 24, 'SE_Stockholm': 29, 'FR_Paris': 35, 'ES_Madrid': 121,
    'DK_Copenhagen': 218, 'IT_Milan': 270, 'DE_Frankfurt': 312,
    'NL_Amsterdam': 329, 'CZ_Prague': 331, 'PL_Warsaw': 548,
}
CITY_COORDS = {
    'NO_Oslo': (59.91, 10.75), 'SE_Stockholm': (59.33, 18.06),
    'FR_Paris': (48.86, 2.35), 'ES_Madrid': (40.42, -3.70),
    'DK_Copenhagen': (55.68, 12.57), 'IT_Milan': (45.46, 9.19),
    'DE_Frankfurt': (50.11, 8.68), 'NL_Amsterdam': (52.37, 4.90),
    'CZ_Prague': (50.08, 14.43), 'PL_Warsaw': (52.23, 21.01),
}

# Per-city colours -- matplotlib tab10, assigned in ascending-CI order so
# they match the grid carbon intensity figure (Fig 3.2). Madrid is red in
# both figures, Warsaw cyan, Oslo blue, etc.
CITY_COLORS = {
    'NO_Oslo':       '#1f77b4',
    'SE_Stockholm':  '#ff7f0e',
    'FR_Paris':      '#2ca02c',
    'ES_Madrid':     '#d62728',
    'DK_Copenhagen': '#9467bd',
    'IT_Milan':      '#8c564b',
    'DE_Frankfurt':  '#e377c2',
    'NL_Amsterdam':  '#7f7f7f',
    'CZ_Prague':     '#bcbd22',
    'PL_Warsaw':     '#17becf',
}

PRESETS = ['balanced', 'energy', 'carbon', 'water', 'eco']
PRESET_COLORS = {
    'balanced': '#2E86AB',
    'energy': '#A23B72',
    'carbon': '#3A9D23',
    'water': '#3DA5D9',
    'eco': '#73BFB8',
}

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 100,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'grid.linewidth': 0.5,
    'grid.alpha': 0.3,
    'lines.linewidth': 1.5,
    'text.usetex': False,
})


def save(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  saved {name}")


# ============================================================
# Training log loader (HARL progress.txt mixed format)
# ============================================================

LINE_PATTERN = re.compile(r'^(\d+),(-?\d+\.?\d*(?:[eE][-+]?\d+)?)\s*$')


def find_training_log(city, phase='A'):
    if phase == 'A':
        exp_pattern = f'happo_{city}'
    else:
        exp_pattern = f'happo_{city}_balanced'

    base = os.path.join(TRAINING_RESULTS_BASE, city, 'happo', exp_pattern)
    if not os.path.isdir(base):
        return None

    seed_dirs = sorted(glob.glob(os.path.join(base, 'seed-*')))
    if not seed_dirs:
        return None

    log_path = os.path.join(seed_dirs[-1], 'progress.txt')
    if not os.path.exists(log_path):
        return None

    steps, rewards = [], []
    with open(log_path) as f:
        for line in f:
            m = LINE_PATTERN.match(line.strip())
            if m:
                steps.append(int(m.group(1)))
                rewards.append(float(m.group(2)))

    if not steps:
        return None
    return np.array(steps, dtype=float), np.array(rewards, dtype=float)


# ============================================================
# FIGURE 4.1 - TRAINING CONVERGENCE
# ============================================================

def fig_training_convergence():
    fig, ax = plt.subplots(figsize=(8, 5))

    # Legend ordered by ascending CI; colours pinned per city to match Fig 3.2.
    ci_sorted_cities = sorted(CITY_ORDER, key=lambda c: CI_VALUES[c])

    found = 0
    for city in ci_sorted_cities:
        log = find_training_log(city, phase='A')
        if log is None:
            print(f"  WARN: no training log for {city}")
            continue
        steps, rewards = log
        rewards_smooth = pd.Series(rewards).rolling(window=50, min_periods=1).mean()
        color = CITY_COLORS[city]
        label = f"{CITY_LABELS[CITY_ORDER.index(city)]} (CI={CI_VALUES[city]})"
        ax.plot(steps / 1e6, rewards_smooth, color=color, label=label, linewidth=1.3)
        found += 1

    if found == 0:
        print("  No logs found - skipping figure 4.1")
        plt.close(fig)
        return

    ax.set_xlabel('Training step (millions)')
    ax.set_ylabel('Smoothed episode reward')
    ax.set_title('Phase A training convergence across the ten locations')
    ax.legend(loc='lower right', frameon=False, ncol=2, fontsize=8)
    ax.grid(True, alpha=0.3)
    save(fig, 'fig_4_1_training_convergence.png')


# ============================================================
# FIGURE 4.2 - PHASE A SAVINGS
# ============================================================

def fig_phase_a_savings(df):
    rows = []
    for city in CITY_ORDER:
        rl = df[(df['location'] == city) & (df['mode'] == 'RL')]
        bl = df[(df['location'] == city) & (df['mode'] == 'BASELINE')]
        if rl.empty or bl.empty:
            continue
        rl, bl = rl.iloc[0], bl.iloc[0]
        rows.append({
            'city': CITY_LABELS[CITY_ORDER.index(city)],
            'power': (bl['avg_total_power_kW'] - rl['avg_total_power_kW']) / bl['avg_total_power_kW'] * 100,
            'co2': (bl['avg_CO2_per_step'] - rl['avg_CO2_per_step']) / bl['avg_CO2_per_step'] * 100,
            'water': (bl['total_water_usage'] - rl['total_water_usage']) / bl['total_water_usage'] * 100,
        })
    plot_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(plot_df))
    w = 0.26

    ax.bar(x - w, plot_df['power'], w, label='Power',
           color='#2E86AB', edgecolor='black', linewidth=0.5)
    ax.bar(x, plot_df['co2'], w, label=r'CO$_2$',
           color='#3A9D23', edgecolor='black', linewidth=0.5)
    bars_water = ax.bar(x + w, plot_df['water'], w, label='Water',
                        color='#3DA5D9', edgecolor='black', linewidth=0.5)

    for i, val in enumerate(plot_df['water']):
        if val < 0:
            bars_water[i].set_hatch('///')
            bars_water[i].set_alpha(0.7)

    ax.axhline(0, color='black', lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df['city'], rotation=30, ha='right')
    ax.set_ylabel('Improvement vs ASHRAE (%)')
    ax.legend(frameon=False, loc='upper left', ncol=3)
    ax.grid(axis='y', alpha=0.3)
    save(fig, 'fig_4_2_phase_a_savings.png')


# ============================================================
# FIGURE 4.3 - GEOGRAPHIC CO2
# ============================================================

def fig_geographic_co2(df):
    if not HAS_CARTOPY:
        print("  WARN: cartopy not available - skipping fig_4_3")
        return
    from matplotlib.colors import LogNorm

    rl = df[df['mode'] == 'RL']
    co2_vals = {}
    for city in CITY_ORDER:
        row = rl[rl['location'] == city]
        if not row.empty:
            co2_vals[city] = row['avg_CO2_per_step'].iloc[0] / 1000

    proj = ccrs.PlateCarree()
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection=proj)
    ax.set_extent([-12, 32, 36, 70], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, color='#f5f5f5', edgecolor='black', linewidth=0.4)
    ax.add_feature(cfeature.OCEAN, color='#d6e9f5')
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, color='gray')
    ax.add_feature(cfeature.COASTLINE, linewidth=0.4)

    cmap = plt.get_cmap('RdYlGn_r')
    norm = LogNorm(vmin=min(co2_vals.values()), vmax=max(co2_vals.values()))

    for city, co2 in co2_vals.items():
        lat, lon = CITY_COORDS[city]
        ax.scatter(lon, lat, s=400, c=[cmap(norm(co2))],
                   edgecolor='black', linewidth=1.2, zorder=5,
                   transform=ccrs.PlateCarree())
        label = CITY_LABELS[CITY_ORDER.index(city)]
        offset = (12, 6)
        if city in ['DK_Copenhagen', 'NL_Amsterdam']:
            offset = (12, -12)
        if city == 'CZ_Prague':
            offset = (12, -16)
        ax.annotate(f"{label}\n{co2:.1f} kg",
                    (lon, lat), xytext=offset,
                    textcoords='offset points',
                    fontsize=9, fontweight='bold',
                    transform=ccrs.PlateCarree())

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, orientation='horizontal',
                        fraction=0.05, pad=0.05, aspect=30)
    cbar.set_label(r'Avg. CO$_2$ per step (kg, log scale)')
    save(fig, 'fig_4_3_geographic_co2.png')


# ============================================================
# FIGURE 4.4a - UNIFIED PARETO SCATTER (replaces panel grid)
# ============================================================

def fig_pareto_unified(df):
    """
    Single-panel scatter showing all 50 (city x preset) operating points
    in the (power, CO2) plane. CO2 on log scale to handle 23x variation.
    Convex hulls around per-preset clusters reveal the three-regime structure.
    """
    fig, ax = plt.subplots(figsize=(10, 6.5))

    for preset in PRESETS:
        sub = df[df['preset'] == preset]
        if sub.empty:
            continue
        x = sub['avg_total_power_kW'].values
        y = sub['avg_CO2_per_step'].values / 1000  # to kg
        color = PRESET_COLORS[preset]

        ax.scatter(x, y, s=80, color=color, edgecolor='black',
                   linewidth=0.6, label=preset, zorder=3, alpha=0.9)

        # Convex hull around cluster (skip if scipy missing or too few points)
        if HAS_SCIPY and len(x) >= 3:
            points = np.column_stack([x, y])
            try:
                hull = ConvexHull(points)
                hull_x = points[hull.vertices, 0]
                hull_y = points[hull.vertices, 1]
                hull_x = np.append(hull_x, hull_x[0])
                hull_y = np.append(hull_y, hull_y[0])
                ax.fill(hull_x, hull_y, color=color, alpha=0.12, zorder=2)
                ax.plot(hull_x, hull_y, color=color, alpha=0.4,
                        linewidth=0.8, zorder=2)
            except Exception:
                pass  # Hull can fail on collinear points

    ax.set_yscale('log')
    ax.set_xlabel('Power (kW)')
    ax.set_ylabel(r'CO$_2$ per step (kg, log scale)')
    ax.legend(frameon=False, loc='upper left', title='Preset', title_fontsize=9)
    ax.grid(True, which='both', alpha=0.3)

    save(fig, 'fig_4_4a_pareto_unified.png')


# ============================================================
# FIGURE 4.4b - PRESET DEVIATION HEATMAP
# ============================================================

def fig_preset_heatmap(df):
    metrics = [('avg_total_power_kW', 'Power deviation (%)'),
               ('avg_water_usage', 'Water deviation (%)')]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    ci_sorted = sorted(CITY_ORDER, key=lambda c: CI_VALUES[c])
    ci_sorted_labels = [CITY_LABELS[CITY_ORDER.index(c)] for c in ci_sorted]

    for ax_idx, (col, label) in enumerate(metrics):
        ax = axes[ax_idx]
        matrix = np.full((len(PRESETS), len(ci_sorted)), np.nan)
        for j, city in enumerate(ci_sorted):
            sub = df[df['location'] == city]
            bl = sub[sub['preset'] == 'balanced']
            if bl.empty:
                continue
            baseline = bl[col].iloc[0]
            for i, preset in enumerate(PRESETS):
                row = sub[sub['preset'] == preset]
                if not row.empty:
                    matrix[i, j] = (row[col].iloc[0] - baseline) / baseline * 100

        vmax = np.nanmax(np.abs(matrix))
        if vmax == 0 or np.isnan(vmax):
            vmax = 1
        im = ax.imshow(matrix, aspect='auto', cmap='RdBu_r', vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(len(ci_sorted_labels)))
        ax.set_xticklabels(ci_sorted_labels, rotation=30, ha='right', fontsize=8)
        ax.set_yticks(range(len(PRESETS)))
        ax.set_yticklabels(PRESETS, fontsize=9)

        for i in range(len(PRESETS)):
            for j in range(len(ci_sorted)):
                v = matrix[i, j]
                if not np.isnan(v):
                    text_color = 'black' if abs(v) < vmax * 0.6 else 'white'
                    ax.text(j, i, f'{v:+.1f}', ha='center', va='center',
                            fontsize=8, color=text_color)

        plt.colorbar(im, ax=ax, label=label, fraction=0.04, pad=0.02)
        ax.set_title(label.replace(' (%)', ''), fontsize=10)

    plt.tight_layout()
    save(fig, 'fig_4_4b_preset_heatmap.png')


# ============================================================
# FIGURE 4.5 - COST vs CO2 PARETO
# ============================================================

def fig_cost_vs_co2(cost_df, phase_a_df, phase_b_df):
    points = []
    for city in CITY_ORDER:
        bl_cost_row = cost_df[(cost_df['city'] == city) &
                              (cost_df['preset'] == 'ASHRAE_baseline')]
        if bl_cost_row.empty:
            continue
        baseline_cost = bl_cost_row['total_cost_eur'].iloc[0]

        bl_co2_row = phase_a_df[(phase_a_df['location'] == city) &
                                (phase_a_df['mode'] == 'BASELINE')]
        if bl_co2_row.empty:
            continue
        baseline_co2 = bl_co2_row['avg_CO2_per_step'].iloc[0]

        for _, row in cost_df[(cost_df['city'] == city) &
                              (cost_df['preset'] != 'ASHRAE_baseline')].iterrows():
            preset = row['preset']
            cost_change = (baseline_cost - row['total_cost_eur']) / baseline_cost * 100

            if preset == 'RL_default':
                ph = phase_a_df[(phase_a_df['location'] == city) &
                                (phase_a_df['mode'] == 'RL')]
                marker_label = 'Phase A RL'
                marker_color = '#444444'
            else:
                ph = phase_b_df[(phase_b_df['location'] == city) &
                                (phase_b_df['preset'] == preset)]
                marker_label = preset
                marker_color = PRESET_COLORS.get(preset, 'gray')

            if ph.empty:
                continue
            co2_change = (baseline_co2 - ph['avg_CO2_per_step'].iloc[0]) / baseline_co2 * 100

            points.append({
                'city': city,
                'strategy': marker_label,
                'cost_change': cost_change,
                'co2_change': co2_change,
                'color': marker_color,
            })

    if not points:
        print("  No data for cost vs CO2 - skipping")
        return

    pdf = pd.DataFrame(points)
    fig, ax = plt.subplots(figsize=(9, 6))

    for strategy in pdf['strategy'].unique():
        sub = pdf[pdf['strategy'] == strategy]
        color = sub['color'].iloc[0]
        ax.scatter(sub['cost_change'], sub['co2_change'],
                   s=110, color=color, edgecolor='black', linewidth=0.6,
                   label=strategy, alpha=0.85, zorder=3)

    ax.axhline(0, color='black', lw=0.6, linestyle='--', alpha=0.5)
    ax.axvline(0, color='black', lw=0.6, linestyle='--', alpha=0.5)

    ax.text(0.85, 0.97, 'Win-win\n(cheaper, less CO2)',
            transform=ax.transAxes, ha='right', va='top',
            fontsize=9, alpha=0.6, style='italic',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#e8f5e9', edgecolor='none'))
    ax.text(0.03, 0.03, 'Lose-lose\n(costlier, more CO2)',
            transform=ax.transAxes, ha='left', va='bottom',
            fontsize=9, alpha=0.6, style='italic',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#ffebee', edgecolor='none'))

    ax.set_xlabel('Electricity cost reduction vs ASHRAE (%)')
    ax.set_ylabel(r'CO$_2$ reduction vs ASHRAE (%)')
    ax.legend(frameon=False, loc='center left', bbox_to_anchor=(1.02, 0.5))
    ax.grid(True, alpha=0.3)
    save(fig, 'fig_4_5_cost_vs_co2.png')


# ============================================================
# RUN ALL
# ============================================================

def main():
    print(f"Output: {OUTPUT_DIR}\n")

    df_a = pd.read_csv(PHASE_A_CSV) if os.path.exists(PHASE_A_CSV) else None
    df_b = pd.read_csv(PHASE_B_CSV) if os.path.exists(PHASE_B_CSV) else None
    cost = pd.read_csv(COST_CSV) if os.path.exists(COST_CSV) else None

    print("4.1 Training convergence:")
    fig_training_convergence()

    print("\n4.2 Phase A savings:")
    if df_a is not None:
        fig_phase_a_savings(df_a)

    print("\n4.3 Geographic CO2:")
    if df_a is not None:
        fig_geographic_co2(df_a)

    print("\n4.4a Unified Pareto scatter:")
    if df_b is not None:
        fig_pareto_unified(df_b)

    print("\n4.4b Preset heatmap:")
    if df_b is not None:
        fig_preset_heatmap(df_b)

    print("\n4.5 Cost vs CO2:")
    if df_a is not None and df_b is not None and cost is not None:
        fig_cost_vs_co2(cost, df_a, df_b)

    print(f"\nDone. Figures in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()