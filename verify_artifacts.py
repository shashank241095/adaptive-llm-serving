#!/usr/bin/env python3
"""Verify checksums, archived research outputs, and original request-level CSVs."""
from pathlib import Path
import csv, json, math, sys
from collections import defaultdict

sys.dont_write_bytecode = True
from scripts.manifest import verify as verify_manifest
from scripts.verify_raw import verify as verify_original_requests
ROOT = Path(__file__).resolve().parent

def rows(name):
    with (ROOT / 'data' / name).open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))

def require(condition, detail):
    if not condition: raise ValueError(detail)

def pct(a,b): return (a/b-1)*100

print(f'PASS: checked the SHA-256 inventory for {verify_manifest()} files.', flush=True)
runs=rows('focused_v2_metrics.csv')
require(len(runs)==6,'Expected six focused runs')
keys=['offered','within','including_drain','http_429','http_503','other_status','token_mismatches']
expected=[97200,26481,28010,58924,10266,0,0]
require([sum(int(r[k]) for r in runs) for k in keys]==expected,'Focused totals mismatch')
lookup={(r['horizon'],r['policy']):r for r in runs}
lat=defaultdict(list); bins=defaultdict(list)
for r in rows('focused_v2_success_latency.csv'): lat[r['horizon'],r['policy']].append(r)
for r in rows('focused_v2_60s.csv'): bins[r['horizon'],r['policy']].append(r)
for key,r in lookup.items():
    require(int(r['offered'])==sum(int(r[k]) for k in ['including_drain','http_429','http_503','other_status']),f'Outcome mismatch: {key}')
    samples=lat[key]; require(len(samples)==int(r['including_drain']),f'Latency count mismatch: {key}')
    require(len({x['request_id'] for x in samples})==len(samples),f'Duplicate success ID: {key}')
    within=sum(0<=float(x['finish_sec'])<float(r['duration_sec']) for x in samples)
    require(within==int(r['within']),f'Within-window count mismatch: {key}')
    require(sum(int(x['successful']) for x in bins[key])==within,f'Bin count mismatch: {key}')
    x=sorted(float(s['latency_ms']) for s in samples)
    for q,field in [(0.5,'p50_ms'),(.95,'p95_ms'),(.99,'p99_ms')]:
        require(math.isclose(x[math.ceil(q*len(x))-1],float(r[field]),abs_tol=1e-6),f'{field} mismatch: {key}')
short= pct(int(lookup['short','ours']['within']),int(lookup['short','greedy']['within']))
long= pct(int(lookup['long','ours']['within']),int(lookup['long','static_current']['within']))
p95=-pct(float(lookup['long','ours']['p95_ms']),float(lookup['long','static_current']['p95_ms']))
require([round(x,2) for x in (short,long,p95)]==[65.87,20.56,47.08],'Headline metrics mismatch')
hist=rows('historical_characterization.csv'); v1=rows('historical_v1_metrics.csv')
require(len(hist)==75 and sum(int(r['offered']) for r in hist)==47790,'Historical characterization mismatch')
require(len(v1)==8 and sum(int(r['offered']) for r in v1)==288000,'Historical V1 mismatch')
require(len(rows('historical_switch_costs.csv'))==6,'Transition count mismatch')
model=json.loads((ROOT/'reports/modeled_sensitivity.json').read_text()); threshold=model['target_rps']*model['frozen_cost_sec']/(model['target_rps']-model['current_rps'])
require(math.isclose(threshold,model['economic_break_even_remaining_sec']),'Model threshold mismatch')
for f,n in [('modeled_duration_sensitivity.csv',111),('modeled_switch_cost_sensitivity.csv',62),('modeled_estimation_sensitivity.csv',882)]: require(len(rows(f))==n,f'{f} length mismatch')
for duration,expected_correct in [(900,400),(1800,250)]:
    subset=[r for r in rows('modeled_estimation_sensitivity.csv') if int(r['duration_sec'])==duration]
    require(len(subset)==441 and sum(abs(float(r['regret']))<1e-6 for r in subset)==expected_correct,'Regret grid mismatch')
with (ROOT/'tables/figure_index.csv').open(newline='', encoding='utf-8') as stream:
    assets = {row['asset'] for row in csv.DictReader(stream)}
require(len(assets)==20,'Expected 20 selected paper figures')
for extension in ('pdf', 'svg', 'png'):
    require({path.stem for path in (ROOT/'figures'/extension).glob(f'*.{extension}')}==assets,
            f'{extension} figure inventory mismatch')
verify_original_requests(ROOT)
print('PASS: derived data, modeled grid dimensions, and all 20 paper figures in PDF, SVG and PNG.')
print(f'Within-window improvements: {short:.2f}% and {long:.2f}%; successful-request P95 reduction: {p95:.2f}%.')
