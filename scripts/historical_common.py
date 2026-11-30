"""Helpers for historical analysis; use Batch 1 common.py without modifying it."""
from common import *
from collections import Counter
from statistics import mean,median
TOPOS=['four_replicas','two_tp2','tp4']
TL={'four_replicas':'Four replicas','two_tp2':'Two TP2','tp4':'TP4'}
TC=dict(zip(TOPOS,['#0072B2','#D55E00','#009E73']))
WORK=['short_short','short_long','long_short','long_long']
WL={w:w.replace('_',' / ').title() for w in WORK}
CHAR=Path('results/final_blackwell/characterization')
V1=Path('results/final_comparison')

def counts(rows):
    ok=sum(boolean(r['success']) for r in rows)
    rejected=sum(r['status_code']=='429' for r in rows)
    return len(rows),ok,rejected,len(rows)-ok-rejected

def audit_counts(rows,expected,label):
    actual=counts(rows)
    require(actual==tuple(map(integer,expected)),f'{label}: counts {actual} != {expected}')
    return actual

def capacity_rows(root):
    sets=[('Allocation 2','steady', 'results/steady_state_validation/20261125_054430',90,210),('Allocation 2','screening','results/final_capacity_screening/20261125_064444',60,150),('Allocation 3','capacity','results/capacity_283bcdd0c5ba',60,150),('Allocation 3','long-long','results/long_long_283bcdd0c5ba',60,150)]
    result=[]
    for alloc,phase,folder,lo,hi in sets:
        for r in read_csv(root/folder/'summary.csv'):
            raw=root/folder/f"{r['topology']}_{r['workload']}_{number(r['arrival_rps']):g}_requests.csv"
            rr=read_csv(raw); audit_counts(rr,[r[k] for k in ['requests','successful','rejected_429','failures']],raw)
            ok=[number(x['finish_sec']) for x in rr if boolean(x['success'])]
            steady=sum(lo<=t<hi for t in ok)/(hi-lo)
            require(abs(steady-number(r['steady_rps']))<=.0011,f'{raw}: steady rate mismatch {steady} != {r["steady_rps"]}')
            result.append(dict(allocation=alloc,phase=phase,topology=r['topology'],workload=r['workload'],arrival_rps=number(r['arrival_rps']),duration_sec=number(r['duration_sec']),requests=len(rr),successful=len(ok),native_start_sec=lo,native_end_sec=hi,native_steady_rps=steady,common_90_150_rps=sum(90<=t<150 for t in ok)/60,common_60_150_rps=sum(60<=t<150 for t in ok)/90,drain_rps=number(r['drain_rps']),source=str(raw.relative_to(root)),source_sha256=sha(raw)))
    return result

def report(out,name,rows,notes):
    write_json(out/'reports'/f'{name}.json',dict(status='PASS',rows=len(rows),notes=notes))
