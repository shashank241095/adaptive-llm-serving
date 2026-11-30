#!/usr/bin/env python3
"""Reconcile 75 original characterization summaries against request counts; plot historical metrics."""
from historical_common import *
def main():
    root,out=paths(__doc__); rows=[]
    for t in TOPOS:
        base=root/CHAR/t/'trial_01'; sr=read_csv(base/'summary.csv'); require(len(sr)==25,f'{t}: expected 25 rows')
        for r in sr:
            raw=base/'raw'/f"{r['workload']}__{number(r['arrival_rate_rps']):g}rps.csv"
            n,ok,reject,fail=audit_counts(read_csv(raw),[r[k] for k in ['requests_generated','successful_requests','rejected_429','other_failures']],raw)
            elapsed=number(r['total_benchmark_time_sec']); rate=number(r['drain_adjusted_throughput_rps'])
            require(abs(rate-ok/elapsed)<=.03,f'{raw}: rounded drain throughput mismatch')
            rows.append(dict(topology=t,workload=r['workload'],offered_rps=number(r['arrival_rate_rps']),duration_sec=number(r['test_duration_sec']),prompt_tokens=integer(r['prompt_tokens_target']),output_tokens=integer(r['max_output_tokens']),offered=n,successful=ok,rejected=reject,failures=fail,admission_pct=100*ok/n,drain_rps=rate,p95_sec=number(r['p95_e2e_ms'])/1000,source=str(raw.relative_to(root)),source_sha256=sha(raw)))
    require(len({(r['topology'],r['workload'],r['offered_rps']) for r in rows})==75,'Duplicate characterization cell')
    write_csv(out/'data/historical_characterization.csv',rows); plt=plotting()
    for field,label,name in [('drain_rps','Drain-adjusted throughput (req/s)','historical_characterization_throughput'),('p95_sec','Successful-request P95 (s)','historical_characterization_latency')]:
        fig,axes=plt.subplots(2,2,figsize=(7,5),layout='constrained')
        for ax,w in zip(axes.flat,WORK):
            for t in TOPOS:
                rr=sorted([r for r in rows if r['topology']==t and r['workload']==w],key=lambda r:r['offered_rps']); ax.plot([r['offered_rps'] for r in rr],[r[field] for r in rr],marker='o',markersize=3,color=TC[t],label=TL[t])
            ax.set(title=WL[w],xlabel='Offered requests/s',ylabel=label); ax.grid(alpha=.2); ax.set_ylim(bottom=0)
        h,l=axes.flat[0].get_legend_handles_labels(); fig.legend(h,l,loc='outside lower center',ncol=3,frameon=False); save_plot(fig,out,name); plt.close(fig)
    report(out,'historical_characterization',rows,['Historical first allocation only; single trial per cell.','Drain-adjusted throughput includes drain in elapsed time; not steady-state capacity.','P95 from archived summary; request counts independently reconciled.']); print('04 PASS: 75 characterization cells')
if __name__=='__main__':main()
