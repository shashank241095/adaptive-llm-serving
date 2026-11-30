#!/usr/bin/env python3
"""Compare later allocations using identical 90–150 s completion interval; retain diagnostic context."""
from historical_common import *
def main():
    root,out=paths(__doc__); rows=capacity_rows(root);write_csv(out/'data/hardware_capacity_windows.csv',rows);plt=plotting()
    groups=sorted({(r['workload'],r['topology'],r['arrival_rps']) for r in rows}); paired=[g for g in groups if len({r['allocation'] for r in rows if (r['workload'],r['topology'],r['arrival_rps'])==g})==2]; require(paired,'No matched allocations')
    fig,ax=plt.subplots(figsize=(7,3.6),layout='constrained'); x=list(range(len(paired)))
    for j,alloc in enumerate(['Allocation 2','Allocation 3']):
        vals=[]
        for g in paired:
            rr=[r for r in rows if (r['workload'],r['topology'],r['arrival_rps'])==g and r['allocation']==alloc];require(len(rr)==1,'Duplicate allocation cell');vals.append(rr[0]['common_90_150_rps'])
        ax.bar([i+(j-.5)*.34 for i in x],vals,width=.34,label=alloc,color=['#626262','#0072B2'][j])
    ax.set_xticks(x,[f'{WL[w]}\n{TL[t]}\n{r:g} offered RPS' for w,t,r in paired],fontsize=8);ax.set_ylabel('Completions/s, seconds 90–150');ax.grid(axis='y',alpha=.2);ax.legend(frameon=False);save_plot(fig,out,'hardware_matched_windows');plt.close(fig)
    # Same short-short 60 RPS 30 s protocol; backend tokens/sec is per-request, not cluster throughput.
    diag=[]
    for label,rel in [('Allocation 1',CHAR/'two_tp2/trial_01/raw/short_short__60rps.csv'),('Allocation 2 / default',Path('results/tp2_diagnostics/20261125_062323/raw/short_short__60rps.csv')),('Allocation 2 / sampler off',Path('results/tp2_diagnostics/sampler_off_20261125_063756/raw/short_short__60rps.csv'))]:
        p=root/rel;rr=read_csv(p);ok=[r for r in rr if boolean(r['success'])];tps=[number(r['backend_tokens_per_second']) for r in ok if r['backend_tokens_per_second'] not in ('','None','null')];require(len(rr)==1800 and tps,'Invalid diagnostic');diag.append(dict(label=label,offered=len(rr),successful=len(ok),backend_tps_samples=len(tps),median_backend_tps=median(tps),source=str(rel),source_sha256=sha(p)))
    write_csv(out/'data/tp2_diagnostic_comparison.csv',diag);fig,ax=plt.subplots(figsize=(5.8,3),layout='constrained');bars=ax.bar([r['label'].replace(' / ','\n') for r in diag],[r['median_backend_tps'] for r in diag],color=['#626262','#0072B2','#009E73']);ax.bar_label(bars,fmt='%.1f',padding=3);ax.set_ylim(0,max(r['median_backend_tps'] for r in diag)*1.2);ax.set_ylabel('Median backend output tokens/s');save_plot(fig,out,'hardware_tp2_diagnostics');plt.close(fig)
    report(out,'hardware_variability',rows,['Matched common completion window; duration and configuration can still differ across allocations.','Unmatched cells not plotted in paired bars.','Diagnostics use reported backend per-request metric, not aggregate throughput.','No causal claim about hardware, topology links or sampler.']);print('06 PASS: matched windows and TP2 diagnostics')
if __name__=='__main__':main()
