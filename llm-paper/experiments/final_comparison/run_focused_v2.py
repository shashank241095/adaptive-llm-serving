#!/usr/bin/env python3
"""Focused, two-topology V2 validation. Uses the existing V2 decision and traffic code."""
import argparse
import asyncio
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from unittest.mock import patch

ROOT = Path('/workspace/llm-paper')
OUT = ROOT / 'results/focused_v2_283bcdd0c5ba'
CAL_ROOT = OUT / 'calibration'
CAL = CAL_ROOT / 'analysis/adaptive_policy_v2'
FOUR, TWO = 'four_replicas', 'two_tp2'
TOPOLOGIES = (FOUR, TWO)
EXPECTED = {'short_short': 60, 'short_long': 16, 'long_long': 12}
# Fixed order reduces avoidable setup transitions. One repetition per cell.
PLAN = [('short', 'ours'), ('long', 'static_current'), ('short', 'greedy'),
        ('short', 'static_best'), ('long', 'static_best'), ('long', 'ours')]
DURATION = {'short': 900, 'long': 1800}
SAFETY = 1.25
OBS = 70

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)

def csv_rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    tmp.replace(path)

def calibration():
    report = ROOT / 'results/wrap_283bcdd0c5ba/corrected/decision.json'
    ref = json.loads(report.read_text())
    assert ref['smoke_test_passed'] and not ref['issues'], ref
    rates, costs, evidence = {}, {}, []
    for name, direction in [('capacity_283bcdd0c5ba', (TWO, FOUR)),
                            ('long_long_283bcdd0c5ba', (FOUR, TWO))]:
        directory = ROOT / 'results' / name
        for row in csv_rows(directory / 'summary.csv'):
            w, t = row['workload'], row['topology']
            assert w in EXPECTED and t in TOPOLOGIES, row
            assert int(row['arrival_rps']) == EXPECTED[w], row
            assert row['valid'].lower() == 'true', row
            assert int(row['failures']) == int(row['invalid_tokens']) == 0, row
            assert int(row['requests']) == int(row['arrival_rps']) * int(row['duration_sec']), row
            assert int(row['requests']) == int(row['successful']) + int(row['rejected_429']), row
            assert t not in rates.setdefault(w, {}), row
            value = float(row['steady_rps'])
            assert math.isfinite(value) and 0 < value <= EXPECTED[w], row
            rates[w][t] = value
        meta = json.loads((directory / 'measured_switch.json').read_text())
        transitions = [x for x in csv_rows(directory / 'switches.csv')
                       if x['success'].lower() == 'true' and
                       (x['from_topology'], x['to_topology']) == direction]
        assert len(transitions) == 1, transitions
        elapsed = float(meta['elapsed_sec'])
        assert math.isfinite(elapsed) and elapsed > 0
        assert abs(elapsed - float(transitions[0]['total_switch_sec'])) < 30
        key = '->'.join(direction)
        costs[key] = elapsed
        evidence.append({'directory': name, 'original_metadata': meta,
                         'verified_direction': key, 'switch_log': transitions[0]})
    assert set(rates) == set(EXPECTED)
    assert all(set(x) == set(TOPOLOGIES) for x in rates.values())
    assert rates == ref['rates'] and costs == ref['switch_costs'], 'Corrected report differs from raw evidence'
    assert all(rates[w][FOUR] > rates[w][TWO] for w in rates), 'Protocol requires measured four-replica dominance'
    CAL.mkdir(parents=True, exist_ok=True)
    write_csv(CAL/'topology_policy.csv', [dict(workload=w, arrival_rate_rps=EXPECTED[w], **rates[w]) for w in EXPECTED])
    write_csv(CAL/'switch_costs_frozen.csv', [dict(from_topology=k.split('->')[0], to_topology=k.split('->')[1], effective_switch_sec=c) for k,c in costs.items()])
    write_csv(CAL/'switch_aware_policy.csv', [dict(current_topology=k.split('->')[0], target_topology=k.split('->')[1], switch_cost_sec=c) for k,c in costs.items()])
    dump(OUT/'calibration.json', {'rates': rates, 'switch_costs': costs, 'evidence': evidence, 'safety_factor': SAFETY})
    return rates, costs

def modeled(rates, costs):
    g = rates['long_long']; c = costs[TWO+'->'+FOUR]
    result = []
    for horizon, d in DURATION.items():
        for policy in ('static_best','static_current','greedy','ours'):
            do = policy == 'greedy' or (policy == 'ours' and d-OBS >= SAFETY*g[FOUR]*c/(g[FOUR]-g[TWO]))
            score = (g[FOUR]*d if policy == 'static_best' else
                     g[TWO]*min(OBS,d) + g[FOUR]*max(0,d-OBS-c) if do else g[TWO]*d)
            result.append({'horizon': horizon, 'policy': policy, 'duration_sec': d, 'predicted_switch': do, 'predicted_successful': round(score,2)})
    write_csv(OUT/'modeled_predictions.csv', result)
    return result

def decision(v2, rates, current, expected, rps=12):
    # Use the actual V2 function; replace only its calibration inputs.
    def current_rates(workload, observed):
        return dict(rates[workload]), float(EXPECTED[workload])
    with patch.object(v2, 'PROJECT', CAL_ROOT), patch.object(v2, 'v2_rates', current_rates):
        return v2.ours_decision('long_long', rps, current, expected, SAFETY)

def smoke(v2, rates):
    tests = []
    for current, remaining, expected_do in [(TWO,830,False),(TWO,1730,True),(FOUR,1730,False)]:
        target, do, meta = decision(v2,rates,current,remaining)
        assert bool(do) == expected_do, (target,do,meta)
        assert (target if do else current) == (FOUR if expected_do else current), (target,do,meta)
        tests.append({'current':current,'remaining_sec':remaining,'candidate':target,'switch':bool(do),'metadata':meta})
        print('SMOKE PASS:', current, remaining, 'switch=',do,flush=True)
    dump(OUT/'smoke_tests.json', tests)

def extend_wait(module):
    original = getattr(module,'wait_direct',None)
    if original is None:
        return
    def wait(topology, timeout=1800):
        return original(topology, timeout=max(timeout,1800))
    module.wait_direct = wait

def wait_ready(r, httpx, topology, timeout=1800):
    expected = {'worker-0','worker-1','worker-2','worker-3'} if topology==FOUR else {'worker-1','worker-2'}
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        try:
            status=httpx.get('http://127.0.0.1:8000/adaptive/status',timeout=5).json()
            if set(status['healthy_workers'])==expected and r.detect_topology()==topology:
                return
        except (httpx.RequestError, ValueError, KeyError):
            pass
        time.sleep(5)
    raise RuntimeError('Readiness timeout: '+topology)

async def preflight(v2,httpx,prompt):
    deadline=time.monotonic()+300
    async with httpx.AsyncClient(timeout=90) as client:
        while time.monotonic()<deadline:
            try:
                t=asyncio.get_running_loop().time()
                row=await asyncio.wait_for(v2.one_request(client,-1,prompt,500,t,t),timeout=min(90,max(1,deadline-time.monotonic())))
                code=row.get('status_code')
                if code==200:
                    assert row.get('prompt_tokens')==2048 and row.get('completion_tokens')==500,row
                    return
                if code not in (None,0,429,500,502,503,504):
                    raise RuntimeError(row)
                print('Preflight retry:',code,flush=True)
            except (httpx.RequestError,TimeoutError) as e:
                print('Preflight retry:',repr(e),flush=True)
            await asyncio.sleep(5)
    raise RuntimeError('Preflight timeout')

async def trial(r,v2,httpx,rates,pool,horizon,policy):
    duration=DURATION[horizon]
    initial=FOUR if policy=='static_best' else TWO
    run=OUT/'runs'/f'{horizon}_{policy}_rep01'
    # Never overwrite a previous run, complete or incomplete.
    run.mkdir(parents=True,exist_ok=False)
    phase={'name':horizon,'workload':'long_long','rps':12,'duration_sec':duration,'expected_duration_sec':duration,'prompt_tokens':2048,'max_tokens':500}
    dump(run/'manifest.json',{'policy':policy,'phase':phase,'initial_topology':initial,'duration_hint':'oracle_exact','rep':1,'safety_factor':SAFETY})
    print('SETUP',horizon,policy,initial,flush=True)
    await asyncio.to_thread(r.ensure_topology,initial,run/'setup_switches.csv')
    await asyncio.to_thread(wait_ready,r,httpx,initial)
    await preflight(v2,httpx,pool[0])
    print('PREFLIGHT PASSED',horizon,policy,flush=True)
    print('RUNNING',horizon,policy,duration,flush=True)
    start=asyncio.get_running_loop().time()
    task=asyncio.create_task(v2.traffic(phase,pool,run/'requests.csv'))
    err=None; do=False; target=initial; meta={}; switch_elapsed=0.0; observed=None; elapsed=None
    try:
        obs=await v2.stable_observation('long_long',12.0,3,5,120)
        elapsed=asyncio.get_running_loop().time()-start
        observed=float(obs['rps'])
        current=r.detect_topology()
        assert current==initial,(current,initial)
        if policy=='greedy':
            target=max(rates['long_long'],key=rates['long_long'].get); do=target!=current
        elif policy=='ours':
            target,do,meta=decision(v2,rates,current,max(0,duration-elapsed),observed)
        dump(run/'decision.json',{'current':current,'candidate':target,'switch':bool(do),'observation_elapsed_sec':elapsed,'observed_rps':observed,'metadata':meta})
        print('DECISION',horizon,policy,target,'SWITCH' if do else 'STAY',flush=True)
        if do:
            switch_started=asyncio.get_running_loop().time()
            result=await asyncio.to_thread(v2.switch,current,target,run/'live_switches.csv',True)
            switch_elapsed=asyncio.get_running_loop().time()-switch_started
            if isinstance(result,dict) and str(result.get('success',True)).lower() in ('false','0','no'):
                raise RuntimeError(f'Switch reported failure: {result}')
            await asyncio.to_thread(wait_ready,r,httpx,target)
    except Exception:
        err=traceback.format_exc()
        print(err,flush=True)
    # Preserve all offered traffic and drained responses even if decision/switch fails.
    rows=await task
    wall=asyncio.get_running_loop().time()-start
    ok=[x for x in rows if x.get('status_code')==200]
    within=[x for x in ok if 0<=float(x['finish_sec'])<duration]
    rejected=sum(x.get('status_code')==429 for x in rows)
    failures=len(rows)-len(ok)-rejected
    invalid=sum(x.get('prompt_tokens')!=2048 or x.get('completion_tokens')!=500 for x in ok)
    lat=sorted(float(x['latency_ms']) for x in ok)
    final=r.detect_topology()
    expected_switch=(policy=='greedy' or (policy=='ours' and horizon=='long'))
    valid=(err is None and len(rows)==12*duration and len(ok)>0 and invalid==0
           and final==(target if do else initial) and (do or failures==0))
    summary={'horizon':horizon,'policy':policy,'rep':1,'duration_sec':duration,'initial_topology':initial,'final_topology':final,'requests':len(rows),'successful_within_window':len(within),'successful_including_drain':len(ok),'rejected_429':rejected,'other_failures':failures,'invalid_tokens':invalid,'offer_window_rps':round(len(within)/duration,4),'successful_per_offer_sec_including_drain':round(len(ok)/duration,4),'wall_clock_sec':round(wall,3),'wall_clock_rps':round(len(ok)/wall,4),'p95_success_latency_ms':round(lat[math.ceil(.95*len(lat))-1],3) if lat else None,'switch':bool(do),'expected_switch':expected_switch,'decision_matches_prediction':bool(do)==expected_switch,'switch_elapsed_sec':round(switch_elapsed,3),'observation_elapsed_sec':elapsed,'observed_rps':observed,'valid':valid,'error':err}
    dump(run/'summary.json',summary)
    print('RESULT',json.dumps(summary),flush=True)
    if not valid:
        raise RuntimeError('Integrity check failed; preserved run for review: '+str(run))
    # Do not reject a valid result merely because the prediction was wrong.
    return summary

async def execute(r,v2,httpx,rates):
    tok=r.AutoTokenizer.from_pretrained(r.MODEL)
    pool=[r.make_exact_prompt(tok,2048,100000+i) for i in range(32)]
    assert {r.chat_token_count(tok,p) for p in pool}=={2048}
    print('PROMPT POOL VERIFIED: 2048 tokens',flush=True)
    summaries=[]
    for horizon,policy in PLAN:
        summaries.append(await trial(r,v2,httpx,rates,pool,horizon,policy))
        write_csv(OUT/'summary.csv',summaries)
    dump(OUT/'complete.json',{'status':'COMPLETE','runs':len(summaries),'repetitions_per_cell':1})
    print('ALL SIX FOCUSED RUNS COMPLETE',flush=True)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--run',action='store_true'); args=parser.parse_args()
    os.chdir(ROOT); sys.path.insert(0,str(ROOT))
    if args.run and (OUT/'runs').exists():
        raise SystemExit('Existing run directory; refusing to overwrite or duplicate. Review results first.')
    OUT.mkdir(parents=True,exist_ok=True)
    rates,costs=calibration(); modeled(rates,costs)
    print('CALIBRATION VERIFIED',flush=True)
    import httpx
    from experiments.final_comparison import run_policy_trial as r
    from experiments.final_comparison import run_policy_trial_v2 as v2
    smoke(v2,rates)
    print('ALL CONTROLLER SMOKE TESTS PASSED',flush=True)
    if not args.run:
        return
    extend_wait(r); extend_wait(v2)
    for filename,cmd in [('gpu_info.txt',['nvidia-smi','-q']),('gpu_topology.txt',['nvidia-smi','topo','-m']),('pip-freeze.txt',['uv','pip','freeze'])]:
        with (OUT/filename).open('w') as f:
            subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
    dump(OUT/'protocol.json',{'plan':PLAN,'duration_sec':DURATION,'offered_rps':12,'prompt_tokens':2048,'output_tokens':500,'observation_confirmations':3,'observation_interval_sec':5,'observation_timeout_sec':120,'safety_factor':SAFETY,'calibration_topologies':TOPOLOGIES,'runner_sha256':hashlib.sha256(Path(v2.__file__).read_bytes()).hexdigest(),'harness_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'static_best':'preconfigured oracle; setup cost excluded','static_current':'same deployed starting topology as adaptive policies','duration_hint':'exact phase duration supplied to V2','notes':'Focused selected scenario validation, one repetition per cell, not a full factorial comparison. No TP4 or token-aware proxy live in this protocol.'})
    asyncio.run(execute(r,v2,httpx,rates))

if __name__=='__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        print('STOPPED: existing results preserved; do not rerun blindly.',flush=True)
        sys.exit(1)
