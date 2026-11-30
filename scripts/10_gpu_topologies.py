#!/usr/bin/env python3
"""Three historical topology layouts on four GPUs; final experiment uses only first two."""
from diagram_common import *
def draw(out):
    plt,fig,ax=canvas(7.2,3.25)
    for j,(title,groups,subtitle,color) in enumerate([('Four replicas',[[0],[1],[2],[3]],'4 engines × TP1',BLUE),('Two TP2',[[0,1],[2,3]],'2 engines × TP2',ORANGE),('TP4',[[0,1,2,3]],'1 engine × TP4',GREEN)]):
        x=1+33*j;ax.text(x+15.5,94,title,ha='center',fontsize=11,fontweight='bold',color=INK);ax.text(x+15.5,86,subtitle,ha='center',fontsize=9,color=GREY)
        node(ax,x+4,66,23,12,'Scheduler','',GREY,8.5)
        for group in groups:
            start=group[0]; w=7.0*len(group)-.8; gx=x+1.8+7*start; mid=gx+w/2
            ax.add_patch(FancyBboxPatch((gx,19),w,31,boxstyle='round,pad=0.3,rounding_size=1',edgecolor=color,facecolor='white',linewidth=1.3))
            ax.text(mid,45,'TP'+str(len(group)),ha='center',va='center',fontsize=8,fontweight='bold',color=color)
            for i in group:
                px=x+1.8+7*i+.4
                ax.add_patch(FancyBboxPatch((px,25),5.4,13,boxstyle='round,pad=0.1,rounding_size=.5',facecolor=color,edgecolor=color,alpha=.14));ax.text(px+2.7,31.5,f'G{i}',ha='center',va='center',fontsize=8,color=INK)
            arrow(ax,(x+15.5,66),(mid,50),color=color)
        ax.text(x+15.5,8,'Final V2 scope' if j<2 else 'Historical only',ha='center',fontsize=8,color=GREY)
    save_plot(fig,out,'architecture_gpu_topologies');plt.close(fig)
def main():
    root,out=paths(__doc__);sources=verify_source(root,out,['experiments/final_comparison/run_focused_v2.py','experiments/final_comparison/run_policy_trial.py']);p=read_json(root/FOCUSED/'protocol.json');require(set(p['calibration_topologies'])=={'four_replicas','two_tp2'},'Unexpected topology scope');draw(out);write_json(out/'reports/architecture_gpu_topologies.json',{'status':'PASS','kind':'conceptual_vector_diagram','source_sha256':sources,'notes':['Logical engine grouping; G0–G3 are GPU indices. No physical interconnect speed or bandwidth implied.','Only four_replicas and two_tp2 were calibrated in the final focused protocol.']});print('10 PASS: GPU layouts')
if __name__=='__main__':main()
