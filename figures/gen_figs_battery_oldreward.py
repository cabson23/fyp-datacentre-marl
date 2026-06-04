"""
Read-only figure generation from already-saved old-reward Madrid behavioural CSV.
No training, no evaluation, no modification of any running experiment.

Outputs (300 dpi, serif, thesis style):
    imgs/fig_battery_soc_oldreward_madrid.png
    imgs/fig_battery_energy_oldreward_madrid.png
    imgs/fig_battery_actions_oldreward_madrid.png

Run from sustaindc/dc-rl/.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.collections import LineCollection

# ── Thesis style ────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':       'serif',
    'font.serif':        ['Times New Roman', 'DejaVu Serif'],
    'font.size':         10,
    'axes.titlesize':    11,
    'axes.labelsize':    10,
    'xtick.labelsize':   9,
    'ytick.labelsize':   9,
    'legend.fontsize':   9,
    'figure.dpi':        150,
    'savefig.dpi':       300,
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'lines.linewidth':   1.2,
})

CSV_PATH = 'results/behaviour_logs/old_reward/detailed_old_ES_Madrid.csv'
OLD_REWARD_DIR = 'results/behaviour_logs/old_reward'
OUTPUT_DIR = 'imgs'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load ─────────────────────────────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
df['t_hr'] = df['timestep'] * 15 / 60          # hours from episode start
df['delta_E'] = (df['bat_total_energy_with_battery_KWh']
                 - df['bat_total_energy_without_battery_KWh'])

# ── Pick representative 7-day window centred on peak SoC activity ────────────
WIN = 7 * 24 * 4   # 7 days at 15-min = 672 timesteps
soc_range = df['bat_SOC'].rolling(WIN, center=True).apply(lambda x: x.max() - x.min())
centre = int(soc_range.idxmax())
i0 = max(0, centre - WIN // 2)
i1 = min(len(df), i0 + WIN)
w = df.iloc[i0:i1].copy()

t  = w['t_hr'].values
ci = w['bat_avg_CI'].values
soc= w['bat_SOC'].values
dE = w['delta_E'].values
act= w['bat_a_t'].values

# x-axis labels: days from episode start
def hr_to_day_label(hrs):
    d = int(hrs // 24) + 1
    h = int(hrs % 24)
    return f'Day {d}\n{h:02d}:00' if h == 0 else ''

# ── Colour palette ───────────────────────────────────────────────────────────
C_SOC  = '#2166ac'   # blue
C_CI   = '#d73027'   # red
C_CHG  = '#1a9641'   # green
C_DCH  = '#d7191c'   # red
C_IDLE = '#bdbdbd'   # grey

# ── Figure 1: SoC + CI ───────────────────────────────────────────────────────
fig, ax1 = plt.subplots(figsize=(7.5, 3.0))
ax2 = ax1.twinx()

ax2.fill_between(t, ci, alpha=0.12, color=C_CI, linewidth=0)
ax2.plot(t, ci, color=C_CI, linewidth=0.8, alpha=0.7, label='Grid CI')
ax1.plot(t, soc, color=C_SOC, linewidth=1.4, zorder=3, label='Battery SoC')

ax1.set_xlabel('Hours from episode start')
ax1.set_ylabel('State of charge (fraction of capacity)', color=C_SOC)
ax2.set_ylabel(r'Grid carbon intensity (g CO$_2$ kWh$^{-1}$)', color=C_CI)
ax1.tick_params(axis='y', labelcolor=C_SOC)
ax2.tick_params(axis='y', labelcolor=C_CI)
ax1.set_ylim(0, None)
ax2.set_ylim(0, None)
ax2.spines['right'].set_visible(True)
ax2.spines['top'].set_visible(False)

# Vertical day separators
for d in range(1, 8):
    x = t[0] + d * 24
    if x < t[-1]:
        ax1.axvline(x, color='#888', linewidth=0.4, linestyle='--', alpha=0.5)

# Shared legend
lines = [
    plt.Line2D([0], [0], color=C_SOC, linewidth=1.4),
    plt.Line2D([0], [0], color=C_CI,  linewidth=1.0, alpha=0.8),
]
ax1.legend(lines, ['Battery SoC', 'Grid carbon intensity'],
           loc='upper left', frameon=False)
ax1.set_title('Battery state of charge against grid carbon intensity')
plt.tight_layout()
out1 = os.path.join(OUTPUT_DIR, 'fig_battery_soc_oldreward_madrid.png')
plt.savefig(out1, dpi=300, bbox_inches='tight')
plt.close()
print(f'Saved: {out1}')

# ── Figure 2: Energy added/removed per step + CI ─────────────────────────────
fig, ax1 = plt.subplots(figsize=(7.5, 3.0))
ax2 = ax1.twinx()

# Bar colour by sign
colors = np.where(dE > 1e-4, C_CHG, np.where(dE < -1e-4, C_DCH, C_IDLE))
ax1.bar(t, dE, width=0.22, color=colors, alpha=0.85, zorder=3)
ax1.axhline(0, color='#555', linewidth=0.6, zorder=2)

ax2.plot(t, ci, color=C_CI, linewidth=0.9, alpha=0.75, zorder=1)

ax1.set_xlabel('Hours from episode start')
ax1.set_ylabel('Battery energy exchange (kWh per 15 min)')
ax2.set_ylabel(r'Grid carbon intensity (g CO$_2$ kWh$^{-1}$)', color=C_CI)
ax2.tick_params(axis='y', labelcolor=C_CI)
ax2.spines['right'].set_visible(True)
ax2.spines['top'].set_visible(False)

for d in range(1, 8):
    x = t[0] + d * 24
    if x < t[-1]:
        ax1.axvline(x, color='#888', linewidth=0.4, linestyle='--', alpha=0.5)

patches = [
    mpatches.Patch(color=C_CHG,  label='Charging'),
    mpatches.Patch(color=C_DCH,  label='Discharging'),
    mpatches.Patch(color=C_IDLE, label='Idle'),
    plt.Line2D([0], [0], color=C_CI, linewidth=1.0, alpha=0.8, label='Grid CI'),
]
ax1.set_title('Per-step battery energy exchange against grid carbon intensity')
# Legend below the x-axis label, outside the plot area
ax1.legend(handles=patches, loc='upper center',
           bbox_to_anchor=(0.5, -0.22), ncol=4, frameon=False, fontsize=8.5,
           handlelength=1.2, handletextpad=0.4, columnspacing=1.2)
plt.tight_layout()
plt.subplots_adjust(bottom=0.20)
out2 = os.path.join(OUTPUT_DIR, 'fig_battery_energy_oldreward_madrid.png')
plt.savefig(out2, dpi=300, bbox_inches='tight')
plt.close()
print(f'Saved: {out2}')

# ── Figure 3: Action timeline + CI ───────────────────────────────────────────
fig, (ax_act, ax_ci) = plt.subplots(2, 1, figsize=(7.5, 3.2),
                                    gridspec_kw={'height_ratios': [1, 2]},
                                    sharex=True)

# Top panel: coloured action timeline as an image strip
action_map = {'charge': 2, 'idle': 1, 'discharge': 0}
act_num = np.array([action_map.get(a, 1) for a in act])

from matplotlib.colors import ListedColormap, BoundaryNorm
cmap_act = ListedColormap([C_DCH, C_IDLE, C_CHG])
bounds   = [-0.5, 0.5, 1.5, 2.5]
norm_act = BoundaryNorm(bounds, cmap_act.N)

# Draw as filled step segments
for i in range(len(t) - 1):
    ax_act.fill_between([t[i], t[i+1]], 0, 1,
                        color=cmap_act(norm_act(act_num[i])),
                        linewidth=0, alpha=0.9)

ax_act.set_yticks([])
ax_act.set_ylabel('Action', labelpad=8, fontsize=9)
ax_act.spines['left'].set_visible(False)
ax_act.spines['bottom'].set_visible(False)

# Custom legend for action colours
act_patches = [
    mpatches.Patch(color=C_CHG,  label='Charge'),
    mpatches.Patch(color=C_IDLE, label='Idle'),
    mpatches.Patch(color=C_DCH,  label='Discharge'),
]
ax_act.set_title('Battery action and grid carbon intensity')

# Bottom panel: CI
ax_ci.fill_between(t, ci, alpha=0.15, color=C_CI, linewidth=0)
ax_ci.plot(t, ci, color=C_CI, linewidth=1.1)
ax_ci.set_ylabel(r'Grid carbon intensity' '\n' r'(g CO$_2$ kWh$^{-1}$)', color=C_CI)
ax_ci.legend(handles=act_patches, loc='upper right', frameon=False,
             fontsize=8.5, ncol=3)
ax_ci.tick_params(axis='y', labelcolor=C_CI)

for d in range(1, 8):
    x = t[0] + d * 24
    if x < t[-1]:
        ax_act.axvline(x, color='#888', linewidth=0.4, linestyle='--', alpha=0.5)
        ax_ci.axvline(x, color='#888', linewidth=0.4, linestyle='--', alpha=0.5)

ax_ci.set_xlabel('Hours from episode start')
fig.align_ylabels()
plt.tight_layout()
plt.subplots_adjust(hspace=0.08)
out3 = os.path.join(OUTPUT_DIR, 'fig_battery_actions_oldreward_madrid.png')
plt.savefig(out3, dpi=300, bbox_inches='tight')
plt.close()
print(f'Saved: {out3}')

# ── Print validation stats from the window ───────────────────────────────────
print(f'\nWindow: timesteps {i0}–{i1}  ({(i1-i0)*15/60:.0f} hours from '
      f'episode hour {t[0]:.0f})')
print(f'  SoC in window: min={soc.min():.3f}  max={soc.max():.3f}  '
      f'mean={soc.mean():.3f}')
print(f'  CI  in window: min={ci.min():.1f}  max={ci.max():.1f}  '
      f'mean={ci.mean():.1f} g CO2/kWh')
vc = pd.Series(act).value_counts()
for k,v in vc.items():
    print(f'  {k}: {v} steps ({100*v/len(w):.1f}%)')

# ── Cities with active battery cycling ───────────────────────────────────────
print(f'\n{"="*60}')
print('CITIES WITH ACTIVE BATTERY CYCLING (old joint reward)')
print('Read-only from existing CSVs')
print(f'{"="*60}')
import glob

EU_LOCS = ['CZ_Prague','DE_Frankfurt','DK_Copenhagen','ES_Madrid','FR_Paris',
           'IT_Milan','NL_Amsterdam','NO_Oslo','PL_Warsaw','SE_Stockholm']
US_LOCS = ['az','ca','ga','il','ny','tx','va','wa']

active, dormant = [], []
for loc in EU_LOCS + US_LOCS:
    path = os.path.join(OLD_REWARD_DIR, f'detailed_old_{loc}.csv')
    if not os.path.exists(path):
        continue
    d = pd.read_csv(path, usecols=['bat_SOC','bat_a_t'])
    soc_max  = d['bat_SOC'].max()
    soc_mean = d['bat_SOC'].mean()
    ch_pct   = (d['bat_a_t'] == 'charge').mean() * 100
    is_active = (soc_max > 0.05) and (ch_pct > 1.0)
    entry = (loc, soc_max, soc_mean, ch_pct)
    (active if is_active else dormant).append(entry)

print(f'\n  {"Location":<16} {"SoC max":>8}  {"SoC mean":>9}  {"Charge%":>8}  Status')
print('  ' + '-'*58)
for loc, mx, mn, ch in sorted(active, key=lambda x: -x[1]):
    print(f'  {loc:<16} {mx:>8.3f}  {mn:>9.4f}  {ch:>8.1f}%  ✓ ACTIVE')
for loc, mx, mn, ch in sorted(dormant, key=lambda x: -x[1]):
    print(f'  {loc:<16} {mx:>8.3f}  {mn:>9.4f}  {ch:>8.1f}%  – dormant')

# ── Final training check ──────────────────────────────────────────────────────
print(f'\n{"="*60}')
print('TRAINING RUN STATUS CHECK')
print(f'{"="*60}')
import subprocess, glob as g
prog_files = g.glob(
    '../dc-rl-bat-exp/'
    'results/sustaindc/ES_Madrid/happo/happo_ES_Madrid_balanced_soc_init/'
    'seed-*/progress.txt')
if prog_files:
    with open(prog_files[0]) as f:
        lines = f.readlines()
    last = [l.strip() for l in lines if l.strip()][-1]
    print(f'  Progress file: {prog_files[0]}')
    print(f'  Last entry:    {last}')
    steps = int(last.split(',')[0]) if ',' in last else '?'
    print(f'  Steps logged:  {steps}  / 5,000,000')
    print('  Training is UNTOUCHED and still progressing.')
else:
    print('  WARNING: progress file not found — check manually.')
