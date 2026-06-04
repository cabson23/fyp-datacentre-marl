#!/usr/bin/env python3
"""Final Pareto options A (single-city absolute) and B (all-city deviation+frontier)."""
import pandas as pd, numpy as np, os
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size':11,'font.family':'serif','figure.dpi':120,
    'savefig.dpi':300,'savefig.bbox':'tight','axes.grid':True,'grid.alpha':0.3})
OUT='imgs'; os.makedirs(OUT,exist_ok=True)
df=pd.read_csv('results/evaluation_phase_b/phase_b_totals.csv')
presets=['balanced','energy','carbon','water','eco']
labels={'balanced':'Balanced','energy':'Energy-priority','carbon':'Carbon-priority',
        'water':'Water-priority','eco':'Eco'}
colours={'balanced':'#444444','energy':'#1f77b4','carbon':'#2ca02c',
         'water':'#d62728','eco':'#ff7f0e'}

# Intermediate water-weight sweep points for Madrid (energy MWh, water ML)
SWEEP_MADRID = [
    ('w40', 933.2,  3.976),
    ('w45', 941.2,  3.955),
    ('w50', 974.4,  3.902),
    ('w55', 1080.5, 3.729),
]

def pareto_front(xs, ys):
    pts=sorted(range(len(xs)), key=lambda i:(xs[i],ys[i]))
    front=[]; best_y=np.inf
    for i in pts:
        if ys[i] < best_y - 1e-9:
            front.append(i); best_y=ys[i]
    return front

# ---------- OPTION A: single city, absolute energy vs water ----------
def option_A(city):
    sub=df[df.city==city]
    x=(sub['total_power_kwh']/1e3).values
    y=(sub['total_water_l']/1e6).values
    ps=list(sub['preset'].values)
    fig,ax=plt.subplots(figsize=(7.5,6))
    for i,p in enumerate(ps):
        ax.scatter(x[i],y[i],c=colours[p],s=95,edgecolors='white',
                   linewidths=0.7,zorder=3,label=labels[p])
    # Sweep points (Madrid only) as open diamond markers
    sx, sy, sl = [], [], []
    if city == 'Madrid':
        for lbl, ex, wy in SWEEP_MADRID:
            sx.append(ex); sy.append(wy); sl.append(lbl)
        ax.scatter(sx, sy, facecolors='none', edgecolors='#2E86AB',
                   linewidths=1.3, s=90, marker='D', zorder=4, label='Weight sweep')
        for i, lbl in enumerate(sl):
            ax.annotate(lbl, (sx[i], sy[i]), fontsize=8.5,
                        xytext=(6, 4), textcoords='offset points')
    # Pareto front across named presets + sweep points
    all_x = list(x) + sx
    all_y = list(y) + sy
    fr=sorted(pareto_front(all_x, all_y), key=lambda i: all_x[i])
    ax.plot([all_x[i] for i in fr], [all_y[i] for i in fr],
            'k--', lw=1.2, zorder=2, label='Pareto frontier')
    ax.set_xlabel('Total energy (MWh)')
    ax.set_ylabel('Total water (ML)')
    ax.set_title(f'{city}: empirical energy-water Pareto frontier')
    # de-dup legend
    h,l=ax.get_legend_handles_labels()
    seen={}; H=[]; L=[]
    for hi,li in zip(h,l):
        if li not in seen: seen[li]=1; H.append(hi); L.append(li)
    ax.legend(H,L,frameon=True,loc='upper right',fontsize=8.5)
    fig.tight_layout(); fig.savefig(f'{OUT}/fig_pareto_A_{city}.png'); plt.close(fig)
    print(f'A {city}')

# ---------- OPTION B: all cities, deviation space, frontier + regimes ----------
def option_B():
    fig,ax=plt.subplots(figsize=(8,6))
    allx,ally=[],[]
    for p in presets:
        s=df[df.preset==p]
        allx+=list(s['dev_water_pct'].values); ally+=list(s['dev_power_pct'].values)
        ax.scatter(s['dev_water_pct'],s['dev_power_pct'],c=colours[p],
                   label=labels[p],s=55,alpha=0.9,edgecolors='white',linewidths=0.6,zorder=3)
    fr=sorted(pareto_front(allx,ally),key=lambda i:allx[i])
    ax.plot([allx[i] for i in fr],[ally[i] for i in fr],'k--',lw=1.2,zorder=2,label='Pareto frontier')
    ax.axhline(0,color='grey',lw=0.5,zorder=1); ax.axvline(0,color='grey',lw=0.5,zorder=1)
    ax.annotate('Regime 1:\nbalanced / energy / carbon',xy=(-0.15,0.3),
                xytext=(-2.8,3.4),fontsize=8.5,ha='left',
                arrowprops=dict(arrowstyle='->',color='grey',lw=0.7))
    ax.text(-4.2,7.0,'Regime 2: eco',fontsize=8.5,color=colours['eco'])
    ax.text(-7.9,18.6,'Regime 3:\nwater-priority',fontsize=8.5,color=colours['water'])
    ax.set_xlabel('Water deviation from balanced (%)')
    ax.set_ylabel('Power deviation from balanced (%)')
    ax.set_title('Empirical Pareto frontier across all ten cities')
    ax.legend(frameon=True,loc='center left',bbox_to_anchor=(1.01,0.5),fontsize=9)
    fig.tight_layout(); fig.savefig(f'{OUT}/fig_pareto_B_allcities.png'); plt.close(fig)
    print('B')

option_A('Madrid'); option_A('Warsaw'); option_B()
