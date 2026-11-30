#!/usr/bin/env python3
"""Produce manuscript table inputs exclusively from audited derived CSVs."""
from common import *
from statistics import mean

def build(out,protocol):
    for name in ('focused_v2_audit','historical_characterization','historical_reconfiguration','hardware_variability','historical_v1','calibration_accuracy'):
        require(read_json(out/'reports'/f'{name}.json')['status']=='PASS',f'{name} not audited')
    rows=read_csv(out/'data/focused_v2_metrics.csv'); require(len(rows)==6,'Expected six final runs')
    order={'static_best':0,'ours':1,'greedy':2,'static_current':2}; rows.sort(key=lambda r:(0 if r['horizon']=='short' else 1,order[r['policy']]))
    outrows=[]
    for r in rows:
        n=integer(r['offered']); within=integer(r['within']); ok=integer(r['including_drain']); reject=integer(r['http_429']); fail=integer(r['http_503']); require(ok+reject+fail==n and within<=ok,'Outcome mismatch')
        outrows.append(dict(horizon=r['horizon'],policy=LABEL[r['policy']],initial_topology=r['initial_topology'],offered=n,completed_within=within,completed_including_drain=ok,completion_rps=number(r['within_rps']),completion_pct=100*within/n,http_429=reject,http_503=fail,p95_success_sec=number(r['p95_ms'])/1000,switch_sec=number(r['switch_elapsed_sec'])))
    write_csv(out/'tables/manuscript_v2_full.csv',outrows)
    table_tex(out/'tables/manuscript_v2_performance.tex',['Horizon','Policy','Within','Req/s','P95 (s)'],[[r['horizon'].title(),r['policy'],r['completed_within'],f"{r['completion_rps']:.3f}",f"{r['p95_success_sec']:.2f}"] for r in outrows])
    table_tex(out/'tables/manuscript_v2_outcomes.tex',['Horizon','Policy','200','429','503','Switch (s)'],[[r['horizon'].title(),r['policy'],r['completed_including_drain'],r['http_429'],r['http_503'],f"{r['switch_sec']:.2f}" if r['switch_sec'] else '--'] for r in outrows])
    table_tex(out/'tables/manuscript_protocol.tex',['Parameter','Value'],[['Model','Qwen3-8B'],['Offered requests/s',protocol['offered_rps']],['Input tokens',protocol['prompt_tokens']],['Output tokens',protocol['output_tokens']],['Short duration (s)',protocol['duration_sec']['short']],['Long duration (s)',protocol['duration_sec']['long']],['Safety factor',protocol['safety_factor']],['Repetitions per cell',1]])
    write_json(out/'reports/publication_tables.json',{'status':'PASS','rows':len(outrows),'source_sha256':{p:sha(out/p) for p in ['data/focused_v2_metrics.csv','reports/focused_v2_audit.json']},'notes':['HTTP 200 includes drain; within-window completions exclude drain.','P95 over successful requests only, nearest rank.','Setup excluded. Static-Best preconfigured. One repetition per focused cell.']})
    print('12 PASS: manuscript tables')
def main():
    root,out=paths(__doc__); build(out,read_json(root/FOCUSED/'protocol.json'))
if __name__=='__main__':main()
