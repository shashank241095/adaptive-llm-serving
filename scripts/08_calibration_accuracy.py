#!/usr/bin/env python3
"""Compare same-window calibration with sustained live no-switch rates; model errors separately."""
from historical_common import *
def main():
    root,out=paths(__doc__); m=read_csv(out/'data/focused_v2_metrics.csv'); bins=read_csv(out/'data/focused_v2_60s.csv');cal=read_json(root/FOCUSED/'calibration.json')['rates']['long_long']; rows=[]
    for r in m:
        if boolean(r['switch']):continue
        h,p=r['horizon'],r['policy'];duration=number(r['duration_sec']);t=r['initial_topology'];require(t==r['final_topology'],'No-switch topology mismatch');frozen=number(cal[t]);early=number(r['rps_60_150']);rr=[x for x in bins if (x['horizon'],x['policy'])==(h,p) and number(x['start_sec'])>=duration-300];require(len(rr)==5,'Expected five final one-minute bins');late=sum(integer(x['successful']) for x in rr)/300
        rows.append(dict(horizon=h,policy=p,topology=t,frozen_rps=frozen,matched_60_150_rps=early,last_300_sec_rps=late,full_window_rps=number(r['within_rps']),matched_error_pct=100*(early/frozen-1),last_300_error_pct=100*(late/frozen-1)))
    require(len(rows)==4,'Expected four no-switch runs');write_csv(out/'data/calibration_accuracy.csv',rows);plt=plotting();fig,ax=plt.subplots(figsize=(6.4,3.3),layout='constrained');x=range(len(rows))
    for i,(field,label,color) in enumerate([('frozen_rps','Frozen (60–150 s)','#626262'),('matched_60_150_rps','Live (60–150 s)','#0072B2'),('last_300_sec_rps','Live (last 300 s)','#009E73')]):ax.bar([j+(i-1)*.25 for j in x],[r[field] for r in rows],width=.25,label=label,color=color)
    ax.set_xticks(list(x),[r['horizon'].title()+'\n'+LABEL[r['policy']] for r in rows],fontsize=8);ax.set_ylabel('Completion throughput (req/s)');ax.set_ylim(0,max(r['last_300_sec_rps'] for r in rows)*1.25);ax.legend(frameon=False,fontsize=7);ax.grid(axis='y',alpha=.2);save_plot(fig,out,'calibration_early_vs_sustained');plt.close(fig)
    table_tex(out/'tables/calibration_accuracy.tex',['Run','Frozen','Matched','Last 300 s'],[[r['horizon'].title()+' / '+LABEL[r['policy']],*[f'{r[k]:.3f}' for k in ['frozen_rps','matched_60_150_rps','last_300_sec_rps']]] for r in rows]);report(out,'calibration_accuracy',rows,['Only no-switch live runs used for equivalent-window comparison.','Last 300 s is descriptive, not equivalent to initial calibration window.','Frozen calibration never modified.']);print('08 PASS: four matched no-switch runs')
if __name__=='__main__':main()
