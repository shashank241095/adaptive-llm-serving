#!/usr/bin/env python3
"""Separate polished exports, retaining all original figure files."""
from historical_common import *
def draw(out):
    m=read_json(out/'reports/modeled_sensitivity.json');a=m['current_rps'];b=m['target_rps'];c=m['frozen_cost_sec'];obs=m['observer_approx_sec'];t=m['v2_threshold_total_sec'];economic=m['economic_break_even_total_sec'];plt=plotting();import numpy as np
    def stay(x):return a*x
    def greedy(x):return a*np.minimum(obs,x)+b*np.maximum(0,x-obs-c)
    x=np.linspace(300,3600,400);lo=np.linspace(300,t,150);hi=np.linspace(t,3600,150)
    fig,ax=plt.subplots(figsize=(6.2,3.3),layout='constrained');ax.plot(x/60,b*x,'--',color=COLORS['static_best'],label='Static-Best');ax.plot(x/60,stay(x),':',color=COLORS['static_current'],label='Static-Current');ax.plot(x/60,greedy(x),'-.',color=COLORS['greedy'],label='Greedy');ax.plot(lo/60,stay(lo),color=COLORS['ours'],linewidth=1.8,label='V2');ax.plot(hi/60,greedy(hi),color=COLORS['ours'],linewidth=1.8);ax.plot(t/60,stay(t),marker='o',markerfacecolor='white',markeredgecolor=COLORS['ours'],markersize=4);ax.plot(t/60,greedy(t),marker='o',color=COLORS['ours'],markersize=4);ax.axvline(economic/60,color='#777777',linestyle=':',label='Economic break-even');ax.axvline(t/60,color='#0072B2',linestyle=':',label='V2 threshold');ax.set(xlabel='Total offered duration (min)',ylabel='Modeled successful completions');ax.grid(alpha=.18);ax.legend(frameon=False,ncol=2,fontsize=7);save_plot(fig,out,'modeled_duration_sensitivity_polished');plt.close(fig)
    rows=read_csv(out/'data/historical_switch_costs.csv');fig,ax=plt.subplots(figsize=(6.3,3.6),layout='constrained');y=range(len(rows));ax.barh(y,[number(r['total_sec']) for r in rows],color='#B3B3B3',label='Total');ax.barh(y,[number(r['model_health_ready_sec']) for r in rows],color='#0072B2',label='Model health ready');ax.set_yticks(list(y),[TL[r['source_topology']]+' → '+TL[r['target_topology']] for r in rows]);ax.invert_yaxis();ax.set_xlabel('Elapsed time (s)');ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,1.16),ncol=2);save_plot(fig,out,'historical_switch_readiness_polished');plt.close(fig)
    rows=read_csv(out/'data/historical_characterization.csv')
    for field,label,name in [('drain_rps','Drain-adjusted throughput (req/s)','historical_characterization_throughput_polished'),('p95_sec','Successful-request P95 (s)','historical_characterization_latency_polished')]:
        fig,axes=plt.subplots(2,2,figsize=(7,4.8),layout='constrained')
        for ax,w in zip(axes.flat,WORK):
            for topo in TOPOS:
                rr=sorted([r for r in rows if r['topology']==topo and r['workload']==w],key=lambda r:number(r['offered_rps']));ax.plot([number(r['offered_rps']) for r in rr],[number(r[field]) for r in rr],marker='o',markersize=3,color=TC[topo],label=TL[topo]);
            ax.set_title(WL[w]);ax.set_ylim(bottom=0);ax.grid(alpha=.2)
        fig.supxlabel('Offered requests/s',fontsize=9);fig.supylabel(label,fontsize=9);h,l=axes.flat[0].get_legend_handles_labels();fig.legend(h,l,loc='outside upper center',ncol=3,frameon=False);save_plot(fig,out,name);plt.close(fig)
    write_json(out/'reports/figure_polish.json',{'status':'PASS','notes':['Original exports retained.','Exact model threshold with open stay endpoint and closed switch endpoint; no interpolation across discontinuity.','Historical charts unchanged numerically.']});print('14 PASS: four polished figures')
def main():
    root,out=paths(__doc__);draw(out)
if __name__=='__main__':main()
