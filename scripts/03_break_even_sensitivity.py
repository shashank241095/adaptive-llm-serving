#!/usr/bin/env python3
"""Deterministic model-based sensitivity, not live GPU measurements."""
from common import *

def main():
    root,out=paths(__doc__); src=root/FOCUSED; cal=read_json(src/'calibration.json'); protocol=read_json(src/'protocol.json')
    rates=cal['rates']['long_long']; a=number(rates['two_tp2']); b=number(rates['four_replicas']); c=number(cal['switch_costs']['two_tp2->four_replicas']); safety=number(cal['safety_factor']); require(b>a>0 and c>0,'Invalid frozen calibration')
    # Original modeled_predictions.csv uses a 70-second observer approximation.
    obs=70.; require(number(protocol['safety_factor'])==safety,'Safety factor mismatch')
    def score(duration,cost): return a*min(obs,duration)+b*max(0,duration-obs-cost)
    def threshold(cost,ar=a,br=b): return safety*br*cost/(br-ar) if br>ar else float('inf')
    def stay(d): return a*d
    def switch(d,cost=c): return d-obs>=threshold(cost)
    # Reconcile the original frozen predictions before any additional modeling.
    for r in read_csv(src/'modeled_predictions.csv'):
        d=number(r['duration_sec']); p=r['policy']; expected=b*d if p=='static_best' else score(d,c) if p=='greedy' or (p=='ours' and switch(d)) else stay(d)
        require(abs(expected-number(r['predicted_successful']))<=.0051,f'Frozen prediction mismatch {r}')
    plt=plotting(); duration_rows=[]
    for d in range(300,3601,30):
        duration_rows.append(dict(duration_sec=d,static_current=stay(d),static_best=b*d,greedy=score(d,c),v2=score(d,c) if switch(d) else stay(d),v2_switch=switch(d)))
    write_csv(out/'data/modeled_duration_sensitivity.csv',duration_rows)
    fig,ax=plt.subplots(figsize=(6.2,3.3),layout='constrained'); x=[r['duration_sec']/60 for r in duration_rows]
    for p,style in [('static_best','--'),('static_current',':'),('greedy','-.'),('v2','-')]: ax.plot(x,[r[p] for r in duration_rows],label=LABEL.get(p,'V2'),color=COLORS['ours' if p=='v2' else p],linestyle=style,linewidth=1.6)
    ax.axvline((obs+b*c/(b-a))/60,color='#777777',linestyle=':',label='Economic break-even'); ax.axvline((obs+threshold(c))/60,color='#0072B2',linestyle=':',label='V2 switch threshold'); ax.set(xlabel='Total offered duration (min)',ylabel='Modeled successful completions'); ax.grid(alpha=.18); ax.legend(frameon=False,ncol=2,fontsize=7); save_plot(fig,out,'modeled_duration_sensitivity'); plt.close(fig)
    rows=[]
    for d in (900,1800):
        for factor in [i/20 for i in range(10,41)]:
            # Frozen decision unchanged; actual cost differs from calibration.
            actual=c*factor; action=switch(d); ours=score(d,actual) if action else stay(d)
            rows.append(dict(duration_sec=d,actual_cost_factor=factor,actual_cost_sec=actual,v2_switch=action,v2=ours,static_current=stay(d),greedy=score(d,actual),v2_vs_static_pct=100*(ours/stay(d)-1)))
    write_csv(out/'data/modeled_switch_cost_sensitivity.csv',rows)
    fig,ax=plt.subplots(figsize=(5.6,3.0),layout='constrained')
    for d,color in [(900,'#D55E00'),(1800,'#0072B2')]:
        rr=[r for r in rows if r['duration_sec']==d]; ax.plot([r['actual_cost_sec'] for r in rr],[r['v2_vs_static_pct'] for r in rr],label=f'{d/60:.0f} min',color=color)
    ax.axhline(0,color='#777777',linestyle=':'); ax.axvline(c,color='#777777',linestyle='--',label='Frozen cost'); ax.set(xlabel='Realized switch cost (s)',ylabel='Modeled V2 vs. Static-Current (%)'); ax.grid(alpha=.18); ax.legend(frameon=False); save_plot(fig,out,'modeled_switch_cost_sensitivity'); plt.close(fig)
    # Two independent uncertainty factors: estimated duration and estimated rate gain.
    rows=[]
    for d in (900,1800):
        for i in range(-50,51,5):
            for j in range(-50,51,5):
                hint=d*(1+i/100); est_b=b*(1+j/100); action=hint-obs>=threshold(c,a,est_b); ours=score(d,c) if action else stay(d); optimal=max(stay(d),score(d,c))
                rows.append(dict(duration_sec=d,duration_est_error_pct=i,target_rate_est_error_pct=j,v2_switch=action,modeled_successes=ours,regret=optimal-ours))
    write_csv(out/'data/modeled_estimation_sensitivity.csv',rows)
    fig,axes=plt.subplots(1,2,figsize=(7,3.1),layout='constrained',sharey=True)
    for ax,d in zip(axes,(900,1800)):
        grid=[[next(r['regret'] for r in rows if r['duration_sec']==d and r['target_rate_est_error_pct']==j and r['duration_est_error_pct']==i) for i in range(-50,51,5)] for j in range(-50,51,5)]
        max_regret=max(r['regret'] for r in rows); im=ax.imshow(grid,origin='lower',extent=[-52.5,52.5,-52.5,52.5],aspect='auto',cmap='cividis',vmin=0,vmax=max_regret or 1); ax.set_title(f'{d/60:.0f} min workload'); ax.set_xlabel('Duration hint error (%)'); ax.set_ylabel('Target capacity estimate error (%)'); ax.plot(0,0,'+',color='white',markersize=8)
    fig.colorbar(im,ax=axes,label='Modeled lost completions vs. best action'); save_plot(fig,out,'modeled_estimation_sensitivity'); plt.close(fig)
    summary={'data_kind':'deterministic_model_not_measurement','current_rps':a,'target_rps':b,'frozen_cost_sec':c,'safety_factor':safety,'observer_approx_sec':obs,'economic_break_even_remaining_sec':b*c/(b-a),'v2_threshold_remaining_sec':threshold(c),'economic_break_even_total_sec':obs+b*c/(b-a),'v2_threshold_total_sec':obs+threshold(c),'assumptions':['Constant completion rates','Zero service during reconfiguration','No warmup or drain modeling','One change from Two TP2 to Four Replicas','Prediction-error grid changes estimates only; actual capacity fixed','Regret relative to best stay/switch action with same initial topology'],'source_sha256':{'calibration.json':sha(src/'calibration.json'),'protocol.json':sha(src/'protocol.json'),'modeled_predictions.csv':sha(src/'modeled_predictions.csv')}}
    write_json(out/'reports/modeled_sensitivity.json',summary); table_tex(out/'tables/modeled_break_even.tex',['Quantity','Seconds'],[['Frozen switching cost',f'{c:.2f}'],['Economic break-even (remaining)',f'{b*c/(b-a):.2f}'],['V2 threshold (remaining)',f'{threshold(c):.2f}']]); print('MODELED SENSITIVITY COMPLETE',summary['v2_threshold_remaining_sec'])
if __name__=='__main__': main()
