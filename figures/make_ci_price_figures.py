"""
CI-price coincidence figures for thesis section 4.5 (all 10 cities).

Demonstrates the mechanism behind the cost finding: on nine of ten European
grids, high carbon-intensity hours coincide with high-price hours (merit-order
dispatch), so carbon-aware control is also cost-aware. Hydro-dominated Norway
is the exception, consistent with the Phase B physical-limit finding.

Produces:
  fig_4_6a_ci_price_scatter.png   - 2x5 grid, hourly price vs CI, all 10 cities
  fig_4_6b_ci_price_daily.png     - dual-axis 24h profiles, dirty vs clean
  fig_4_6c_r_summary.png          - r vs grid CI, all 10 cities in one view

Uses numpy (np.corrcoef) for correlation - NO scipy dependency.

Run from dc-rl directory:
    python make_ci_price_figures.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CI_DIR = 'data/CarbonIntensity'
PRICE_DIR = 'new_data/data/Prices'
OUT_DIR = 'results/thesis_figures_final'
os.makedirs(OUT_DIR, exist_ok=True)

CITY_ORDER = ['NO_Oslo', 'SE_Stockholm', 'FR_Paris', 'ES_Madrid', 'DK_Copenhagen',
              'IT_Milan', 'DE_Frankfurt', 'NL_Amsterdam', 'CZ_Prague', 'PL_Warsaw']
CITY_LABELS = {
    'NO_Oslo': 'Oslo', 'SE_Stockholm': 'Stockholm', 'FR_Paris': 'Paris',
    'ES_Madrid': 'Madrid', 'DK_Copenhagen': 'Copenhagen', 'IT_Milan': 'Milan',
    'DE_Frankfurt': 'Frankfurt', 'NL_Amsterdam': 'Amsterdam',
    'CZ_Prague': 'Prague', 'PL_Warsaw': 'Warsaw',
}
CI_VALUES = {
    'NO_Oslo': 24, 'SE_Stockholm': 29, 'FR_Paris': 35, 'ES_Madrid': 121,
    'DK_Copenhagen': 218, 'IT_Milan': 270, 'DE_Frankfurt': 312,
    'NL_Amsterdam': 329, 'CZ_Prague': 331, 'PL_Warsaw': 548,
}
# All 10 cities in the scatter grid now
SCATTER_CITIES = CITY_ORDER
# Daily-profile contrast (dirty vs clean)
DAILY_CITIES = ['ES_Madrid', 'NO_Oslo']   # Madrid has strongest coupling; Oslo weakest

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 10,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
    'figure.dpi': 100, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'grid.linewidth': 0.5, 'grid.alpha': 0.3,
    'text.usetex': False,
})


def save(fig, name):
    fig.savefig(os.path.join(OUT_DIR, name), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  saved {name}")


def load_ci(city):
    path = os.path.join(CI_DIR, f'{city}.csv')
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    ci_col = None
    for cand in ['avg_CI', 'carbon_intensity', 'Carbon Intensity', 'CI']:
        if cand in df.columns:
            ci_col = cand
            break
    if ci_col is None:
        for c in df.columns:
            if 'ci' in c.lower() or 'carbon' in c.lower():
                ci_col = c
                break
    if ci_col is None:
        print(f"  WARN: no CI column in {path}; columns={list(df.columns)}")
        return None
    ts_col = None
    for c in df.columns:
        if any(k in c.lower() for k in ['time', 'date']):
            ts_col = c
            break
    ci = pd.to_numeric(df[ci_col], errors='coerce')
    if ts_col is not None:
        idx = pd.to_datetime(df[ts_col], errors='coerce', utc=True)
        return pd.Series(ci.values, index=idx).dropna()
    idx = pd.date_range('2024-01-01 00:00', periods=len(ci), freq='h', tz='UTC')
    return pd.Series(ci.values, index=idx).dropna()


def load_price(city):
    path = os.path.join(PRICE_DIR, f'{city}_prices_2024.csv')
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    price_col = 'price_eur_mwh' if 'price_eur_mwh' in df.columns else df.columns[-1]
    ts_col = 'timestamp' if 'timestamp' in df.columns else df.columns[0]
    idx = pd.to_datetime(df[ts_col], errors='coerce', utc=True)
    price = pd.to_numeric(df[price_col], errors='coerce')
    return pd.Series(price.values, index=idx).dropna()


def align(ci, price):
    merged = pd.DataFrame({'ci': ci, 'price': price}).dropna()
    return merged['ci'].values, merged['price'].values


def compute_all_r():
    results = {}
    for city in CITY_ORDER:
        ci = load_ci(city)
        price = load_price(city)
        if ci is None or price is None:
            continue
        ci_v, price_v = align(ci, price)
        if len(ci_v) < 10:
            continue
        results[city] = np.corrcoef(ci_v, price_v)[0, 1]
    return results


def fig_scatter():
    """2x5 grid: all 10 cities, hourly price vs CI, with Pearson r."""
    fig, axes = plt.subplots(2, 5, figsize=(18, 7.5))
    axes = axes.flatten()
    for i, city in enumerate(SCATTER_CITIES):
        ax = axes[i]
        ci = load_ci(city)
        price = load_price(city)
        if ci is None or price is None:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(CITY_LABELS[city])
            continue
        ci_v, price_v = align(ci, price)
        r = np.corrcoef(ci_v, price_v)[0, 1] if len(ci_v) > 1 else float('nan')
        if len(ci_v) > 3000:
            sel = np.random.RandomState(0).choice(len(ci_v), 3000, replace=False)
            cx, px = ci_v[sel], price_v[sel]
        else:
            cx, px = ci_v, price_v
        ax.scatter(cx, px, s=5, alpha=0.22, color='#2E86AB', edgecolor='none')
        ax.set_title(f"{CITY_LABELS[city]} (CI {CI_VALUES[city]}): r={r:.2f}", fontsize=10)
        if i >= 5:
            ax.set_xlabel('Carbon intensity (gCO2/kWh)', fontsize=9)
        if i % 5 == 0:
            ax.set_ylabel('Price (EUR/MWh)', fontsize=9)
        ax.grid(True, alpha=0.3)
    plt.suptitle('Hourly day-ahead price vs carbon intensity, 2024 (each point one hour)',
                 y=1.01, fontsize=13)
    plt.tight_layout()
    save(fig, 'fig_4_6a_ci_price_scatter.png')


def fig_daily_profile():
    """Dual-axis 24h profiles: strongest-coupling vs weakest-coupling grid."""
    fig, axes = plt.subplots(1, len(DAILY_CITIES), figsize=(7 * len(DAILY_CITIES), 4.5))
    if len(DAILY_CITIES) == 1:
        axes = [axes]
    for ax, city in zip(axes, DAILY_CITIES):
        ci = load_ci(city)
        price = load_price(city)
        if ci is None or price is None:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(CITY_LABELS[city])
            continue
        ci_by_hour = ci.groupby(ci.index.hour).mean()
        price_by_hour = price.groupby(price.index.hour).mean()
        hours = ci_by_hour.index.values
        ci_v, price_v = align(ci, price)
        r = np.corrcoef(ci_v, price_v)[0, 1] if len(ci_v) > 1 else float('nan')
        color_ci, color_price = '#A23B72', '#2E86AB'
        ax.plot(hours, ci_by_hour.values, color=color_ci, marker='o',
                markersize=4, linewidth=1.8)
        ax.set_xlabel('Hour of day (UTC)')
        ax.set_ylabel('Mean carbon intensity (gCO2/kWh)', color=color_ci)
        ax.tick_params(axis='y', labelcolor=color_ci)
        ax.set_xticks(range(0, 24, 3))
        ax.grid(True, alpha=0.3)
        ax2 = ax.twinx()
        ax2.spines['top'].set_visible(False)
        ax2.plot(hours, price_by_hour.values, color=color_price, marker='s',
                 markersize=4, linewidth=1.8)
        ax2.set_ylabel('Mean day-ahead price (EUR/MWh)', color=color_price)
        ax2.tick_params(axis='y', labelcolor=color_price)
        ax.set_title(f"{CITY_LABELS[city]} (CI {CI_VALUES[city]}): hourly r={r:.2f}", fontsize=11)
    plt.suptitle('Mean daily profiles: CI and price track together on coupled grids',
                 y=1.02, fontsize=12)
    plt.tight_layout()
    save(fig, 'fig_4_6b_ci_price_daily.png')


def fig_daily_profile_grid():
    """2x5 grid: dual-axis 24h mean profiles (CI + price) for all 10 cities."""
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()
    color_ci, color_price = '#A23B72', '#2E86AB'
    for i, city in enumerate(CITY_ORDER):
        ax = axes[i]
        ci = load_ci(city)
        price = load_price(city)
        if ci is None or price is None:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(CITY_LABELS[city])
            continue
        ci_by_hour = ci.groupby(ci.index.hour).mean()
        price_by_hour = price.groupby(price.index.hour).mean()
        hours = ci_by_hour.index.values
        ci_v, price_v = align(ci, price)
        r = np.corrcoef(ci_v, price_v)[0, 1] if len(ci_v) > 1 else float('nan')

        ax.plot(hours, ci_by_hour.values, color=color_ci, marker='o',
                markersize=3, linewidth=1.5)
        ax.tick_params(axis='y', labelcolor=color_ci, labelsize=8)
        ax.set_xticks(range(0, 24, 6))
        ax.tick_params(axis='x', labelsize=8)
        ax.grid(True, alpha=0.3)

        ax2 = ax.twinx()
        ax2.spines['top'].set_visible(False)
        ax2.plot(hours, price_by_hour.values, color=color_price, marker='s',
                 markersize=3, linewidth=1.5)
        ax2.tick_params(axis='y', labelcolor=color_price, labelsize=8)

        ax.set_title(f"{CITY_LABELS[city]} (CI {CI_VALUES[city]}): r={r:.2f}", fontsize=10)
        if i >= 5:
            ax.set_xlabel('Hour (UTC)', fontsize=9)
        if i % 5 == 0:
            ax.set_ylabel('CI (gCO2/kWh)', color=color_ci, fontsize=8)
        if i % 5 == 4:
            ax2.set_ylabel('Price (EUR/MWh)', color=color_price, fontsize=8)

    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([0], [0], color=color_ci, marker='o', label='Carbon intensity'),
        Line2D([0], [0], color=color_price, marker='s', label='Day-ahead price'),
    ]
    fig.legend(handles=legend_elems, loc='upper center', ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.03))
    plt.suptitle('Mean daily profiles of carbon intensity and price, all ten grids',
                 y=1.06, fontsize=13)
    plt.tight_layout()
    save(fig, 'fig_4_6d_ci_price_daily_grid.png')


def fig_r_summary(results):
    """All 10 cities in one view: CI-price correlation r vs grid CI, annotated
    so the figure states its own conclusion."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    cmap = plt.cm.RdYlGn_r
    cis = [CI_VALUES[c] for c in CITY_ORDER if c in results]
    rs = [results[c] for c in CITY_ORDER if c in results]
    cities = [c for c in CITY_ORDER if c in results]
    norm = plt.Normalize(min(cis), max(cis))

    # Shaded band over the nine-grid cluster, with crisp dashed edges
    ax.axhspan(0.53, 0.82, color='#3A9D23', alpha=0.08, zorder=0)
    ax.axhline(0.53, color='gray', linestyle='--', linewidth=0.7, alpha=0.5, zorder=0)
    ax.axhline(0.82, color='gray', linestyle='--', linewidth=0.7, alpha=0.5, zorder=0)

    # Per-city label offsets (dx, dy in points, ha) to prevent overlaps.
    # Amsterdam/Prague nearly coincide -> push one up, one down.
    # Copenhagen/Milan are close -> Copenhagen up-left, Milan down-right.
    label_off = {
        'SE_Stockholm': (7, 6, 'left'),
        'FR_Paris': (7, -13, 'left'),
        'ES_Madrid': (7, 6, 'left'),
        'DK_Copenhagen': (-7, 9, 'right'),
        'IT_Milan': (8, -13, 'left'),
        'DE_Frankfurt': (8, 7, 'left'),
        'NL_Amsterdam': (9, 9, 'left'),
        'CZ_Prague': (9, -15, 'left'),
        'PL_Warsaw': (-8, 6, 'right'),
    }
    for c, ci, r in zip(cities, cis, rs):
        ax.scatter(ci, r, s=160, color=cmap(norm(ci)), edgecolor='black',
                   linewidth=1.0, zorder=3)
        # Label each point except Oslo, which gets its own callout
        if c != 'NO_Oslo':
            dx, dy, ha = label_off.get(c, (7, 5, 'left'))
            ax.annotate(CITY_LABELS[c], (ci, r), xytext=(dx, dy),
                        textcoords='offset points', fontsize=8.5,
                        fontweight='bold', ha=ha)

    # Band label (the conclusion) in the empty upper-mid region of the band
    ax.text(400, 0.755, 'nine grids,  r = 0.55-0.81',
            ha='center', va='center', fontsize=11, fontweight='bold',
            color='#2C6E2C', style='italic')

    # Oslo callout with an arrow pointing to its point
    ax.annotate('Norway: hydro-dominated,\ndecoupled, r = 0.19',
                xy=(24, 0.195), xytext=(120, 0.34),
                fontsize=9.5, fontweight='bold', color='#333333',
                arrowprops=dict(arrowstyle='->', color='#333333', lw=1.3))

    ax.set_xlabel('Grid carbon intensity (gCO2/kWh)')
    ax.set_ylabel('CI-price Pearson correlation (r)')
    ax.set_title('Carbon intensity and electricity price are coupled on nine of ten grids',
                 fontsize=12)
    ax.set_ylim(0, 1.0)
    ax.set_xlim(-20, 590)
    ax.grid(True, alpha=0.3)
    save(fig, 'fig_4_6c_r_summary.png')


def main():
    print(f"Output: {OUT_DIR}")
    results = compute_all_r()
    print("\nCI-price Pearson r (all cities):")
    print(f"  {'City':<12} {'CI':>5} | {'r':>6}")
    print("  " + "-" * 28)
    for city in CITY_ORDER:
        if city in results:
            print(f"  {CITY_LABELS[city]:<12} {CI_VALUES[city]:>5} | {results[city]:>+6.3f}")
        else:
            print(f"  {CITY_LABELS[city]:<12} {CI_VALUES[city]:>5} | MISSING")

    print("\nGenerating figures:")
    fig_scatter()
    fig_daily_profile()
    fig_daily_profile_grid()
    fig_r_summary(results)

    if results:
        non_oslo = {k: v for k, v in results.items() if k != 'NO_Oslo'}
        if non_oslo:
            print(f"\nThesis prose: across nine grids r ranges {min(non_oslo.values()):.2f}-"
                  f"{max(non_oslo.values()):.2f}; Norway (hydro) is the outlier at "
                  f"{results.get('NO_Oslo', float('nan')):.2f}.")
    print("\nDone.")


if __name__ == "__main__":
    main()