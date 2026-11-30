#!/usr/bin/env python3
"""Historical directed transition times and separately labeled final live/setup transitions."""
from historical_common import *
def main():
    root,out=paths(__doc__); src=root/'analysis/reconfiguration/reconfiguration_runs.csv'; rows=[]
    for r in read_csv(src):
        a,b=r['from_topology'],r['to_topology']; total=number(r['total_reconfiguration_sec']); ready=number(r['model_health_ready_sec']); require(a!=b and 0<=ready<=total+.1,'Invalid transition')
        rows.append(dict(source_topology=a,target_topology=b,total_sec=total,model_health_ready_sec=ready,source=str(src.relative_to(root)),source_sha256=sha(src)))
    require(len(rows)==6 and len({(r['source_topology'],r['target_topology']) for r in rows})==6,'Expected six unique directed pairs'); write_csv(out/'data/historical_switch_costs.csv',rows)
    plt=plotting(); import numpy as np
    mat=np.full((3,3),np.nan)
    for r in rows:mat[TOPOS.index(r['source_topology']),TOPOS.index(r['target_topology'])]=r['total_sec']
    fig,ax=plt.subplots(figsize=(4.6,3.5),layout='constrained'); im=ax.imshow(mat,cmap='Blues',vmin=0,vmax=float(np.nanmax(mat))*1.1)
    ax.set_xticks(range(3),[TL[t] for t in TOPOS]); ax.set_yticks(range(3),[TL[t] for t in TOPOS]); ax.set(xlabel='Target topology',ylabel='Source topology')
    for i in range(3):
        for j in range(3):ax.text(j,i,'—' if i==j else f'{mat[i,j]:.1f}',ha='center',va='center',color='white' if i!=j and mat[i,j]>.6*np.nanmax(mat) else 'black')
    fig.colorbar(im,ax=ax,label='Reconfiguration duration (s)'); save_plot(fig,out,'historical_switch_heatmap');plt.close(fig)
    # Model-ready time is a cumulative checkpoint, not a separate additive duration.
    fig,ax=plt.subplots(figsize=(6.3,3.6),layout='constrained'); labels=[TL[r['source_topology']]+' → '+TL[r['target_topology']] for r in rows]; y=range(len(rows));ax.barh(y,[r['total_sec'] for r in rows],color='#B3B3B3',label='Total');ax.barh(y,[r['model_health_ready_sec'] for r in rows],color='#0072B2',label='Model health ready');ax.set_yticks(list(y),labels);ax.invert_yaxis();ax.set_xlabel('Elapsed time (s)');ax.legend(frameon=False);save_plot(fig,out,'historical_switch_readiness');plt.close(fig)
    cal=read_json(root/FOCUSED/'calibration.json'); m=read_csv(out/'data/focused_v2_metrics.csv'); entries=[dict(label='Frozen calibration',context='calibration',duration_sec=number(cal['switch_costs']['two_tp2->four_replicas']),direction='Two TP2 → Four replicas')]
    for r in m:
        if boolean(r['switch']):entries.append(dict(label=r['horizon'].title()+' / '+LABEL[r['policy']],context='live within workload',duration_sec=number(r['switch_elapsed_sec']),direction='Two TP2 → Four replicas'))
    setup=root/FOCUSED/'runs/long_ours_rep01/setup_switches.csv'
    for r in read_csv(setup):
        require(boolean(r['success']),'Failed setup switch');entries.append(dict(label='V2 Long setup',context='setup outside workload',duration_sec=number(r['total_switch_sec']),direction=TL[r['from_topology']]+' → '+TL[r['to_topology']]))
    write_csv(out/'data/final_switch_contexts.csv',entries);table_tex(out/'tables/final_switch_contexts.tex',['Context','Direction','Seconds'],[[r['label'],r['direction'].replace(' → ',' to '),f"{r['duration_sec']:.2f}"] for r in entries]);report(out,'historical_reconfiguration',rows,['One historical observation per directed pair.','Cumulative readiness and total are overlapping, not additive.','Final calibration outer elapsed and live harness times are separate from reverse setup timing.']);print('05 PASS: six historical directions; final switch contexts')
if __name__=='__main__':main()
