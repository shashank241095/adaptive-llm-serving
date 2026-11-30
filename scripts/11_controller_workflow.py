#!/usr/bin/env python3
"""Focused V2 decision logic: deterministic vector flowchart."""
from diagram_common import *
def draw(out,cal):
    plt,fig,ax=canvas(6.8,4.6)
    node(ax,26,86,48,10,'Observe workload','Stable offered rate and workload class',GREEN)
    node(ax,26,68,48,12,'Select candidate topology','Maximum frozen completion rate')
    node(ax,26,49,48,13,'Positive estimated rate gain?','Candidate differs from current topology')
    node(ax,26,29,48,14,'Remaining time sufficient?',r'$\widehat{T}_{rem}\ \geq\ \alpha\,G_t C/(G_t-G_c)$')
    node(ax,26,7,48,12,'SWITCH','Reconfigure and verify readiness',GREEN)
    node(ax,79,33,19,22,'STAY','Retain current\ntopology',ORANGE,8.5)
    for a,b in [((50,86),(50,80)),((50,68),(50,62)),((50,49),(50,43)),((50,29),(50,19))]:arrow(ax,a,b,color=BLUE)
    arrow(ax,(74,55),(79,49),color=ORANGE);arrow(ax,(74,36),(79,39),color=ORANGE)
    for x,y,t in [(52,46,'Yes'),(52,24,'Yes'),(76,56,'No'),(76,32,'No')]:ax.text(x,y,t,fontsize=8,color=GREY)
    ax.text(2,38,f"Safety factor α = {cal['safety_factor']:.2f}\nFrozen cost C\nKnown duration hint\nminus observation time",fontsize=8,color=INK,va='top',linespacing=1.5)
    save_plot(fig,out,'architecture_v2_workflow');plt.close(fig)
def main():
    root,out=paths(__doc__); sources=verify_source(root,out,['experiments/final_comparison/run_focused_v2.py','experiments/final_comparison/run_policy_trial_v2.py']);cal=read_json(root/FOCUSED/'calibration.json');require(number(cal['safety_factor'])==1.25,'Unexpected safety factor');draw(out,cal);write_json(out/'reports/architecture_v2_workflow.json',{'status':'PASS','kind':'conceptual_vector_diagram','source_sha256':sources,'notes':['Simplified focused V2 decision path; duration hint supplied, not learned.','Threshold accounts for zero-service switching assumption and positive rate gain.']});print('11 PASS: V2 workflow')
if __name__=='__main__':main()
