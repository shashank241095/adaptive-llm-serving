#!/usr/bin/env python3
"""Publication plots from independently audited V2 request data."""
from common import *

def main():
    _,out=paths(__doc__); require(read_json(out/'reports/focused_v2_audit.json')['status']=='PASS','Run audit first')
    metrics=read_csv(out/'data/focused_v2_metrics.csv'); bins=read_csv(out/'data/focused_v2_60s.csv'); lat=read_csv(out/'data/focused_v2_success_latency.csv')
    plt=plotting(); lookup={(r['horizon'],r['policy']):r for r in metrics}; groups={'short':['static_best','ours','greedy'],'long':['static_best','ours','static_current']}
    fig,axes=plt.subplots(1,2,figsize=(7.0,3.0),layout='constrained')
    for ax,(h,policies) in zip(axes,groups.items()):
        values=[integer(lookup[h,p]['within']) for p in policies]; bars=ax.bar([LABEL[p] for p in policies],values,color=[COLORS[p] for p in policies],width=.68)
        ax.bar_label(bars,fmt='%d',padding=3,fontsize=8); ax.set_ylim(0,max(values)*1.18); ax.set_title(f'({"a" if h=="short" else "b"}) {h.title()} ({lookup[h,"ours"]["duration_sec"]} s)'); ax.set_ylabel('Successful completions'); ax.tick_params(axis='x',labelsize=8); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    save_plot(fig,out,'v2_policy_comparison'); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7.0,3.0),layout='constrained',sharey=True)
    for ax,(h,policies) in zip(axes,groups.items()):
        for p in policies:
            rows=[r for r in bins if (r['horizon'],r['policy'])==(h,p)]; ax.stairs([number(r['completion_rps']) for r in rows],[number(rows[0]['start_sec'])/60]+[number(r['end_sec'])/60 for r in rows],label=LABEL[p],color=COLORS[p],linewidth=1.5)
            r=lookup[h,p]
            if boolean(r['switch']):
                start=number(r['observation_elapsed_sec'])/60; end=start+number(r['switch_elapsed_sec'])/60; ax.axvspan(start,end,color=COLORS[p],alpha=.10,label='Switch interval')
        ax.set_title(h.title()+' horizon'); ax.set_xlabel('Time since offer start (min)'); ax.set_ylabel('Completions/s (60 s bins)'); ax.set_ylim(bottom=0); ax.grid(alpha=.18); ax.legend(loc='lower right',frameon=False,fontsize=7)
    save_plot(fig,out,'v2_completion_timeline'); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7.0,3.0),layout='constrained',sharex=True,sharey=True)
    for ax,(h,policies) in zip(axes,groups.items()):
        for p in policies:
            x=sorted(number(r['latency_ms'])/1000 for r in lat if (r['horizon'],r['policy'])==(h,p)); y=[(i+1)/len(x) for i in range(len(x))]; ax.step(x,y,where='post',label=LABEL[p],color=COLORS[p],linewidth=1.4)
        ax.set_title(h.title()+' horizon'); ax.set_xlabel('Successful-request latency (s)'); ax.set_ylabel('Empirical cumulative fraction'); ax.set_ylim(0,1.02); ax.grid(alpha=.18); ax.legend(loc='lower right',frameon=False,fontsize=7)
    save_plot(fig,out,'v2_success_latency_ecdf'); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7.0,3.2),layout='constrained',sharey=True)
    status=[('including_drain','HTTP 200','#0072B2'),('http_429','HTTP 429','#B3B3B3'),('http_503','HTTP 503','#D55E00'),('other_status','Other','#222222')]
    for ax,(h,policies) in zip(axes,groups.items()):
        bottom=[0.]*len(policies)
        for field,label,color in status:
            vals=[100*number(lookup[h,p][field])/number(lookup[h,p]['offered']) for p in policies]
            if field=='other_status' and not any(vals): continue
            ax.bar([LABEL[p] for p in policies],vals,bottom=bottom,color=color,label=label,width=.68); bottom=[a+b for a,b in zip(bottom,vals)]
        ax.set_title(h.title()+' horizon'); ax.set_ylim(0,100); ax.set_ylabel('All offered requests (%)'); ax.tick_params(axis='x',labelsize=8)
    handles,labels=axes[1].get_legend_handles_labels(); fig.legend(handles,labels,loc='outside lower center',ncol=len(labels),frameon=False)
    save_plot(fig,out,'v2_http_outcomes'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.4,3.2),layout='constrained'); names=[r['horizon'].title()+' / '+LABEL[r['policy']] for r in metrics]; y=list(range(len(metrics)))
    ax.scatter([number(r['predicted_within']) for r in metrics],y,label='Frozen model',marker='x',color='#626262',zorder=3); ax.scatter([number(r['within']) for r in metrics],y,label='Measured',color='#0072B2',zorder=3)
    for i,r in enumerate(metrics): ax.plot([number(r['predicted_within']),number(r['within'])],[i,i],color='#B3B3B3',zorder=1)
    ax.set_yticks(y,names); ax.invert_yaxis(); ax.set_xlabel('Successful completions within window'); ax.grid(axis='x',alpha=.2); ax.legend(frameon=False); save_plot(fig,out,'v2_prediction_vs_measured'); plt.close(fig)
    print('PLOTS COMPLETE: five figures, each PDF/SVG/PNG')
if __name__=='__main__': main()
