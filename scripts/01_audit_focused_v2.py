#!/usr/bin/env python3
"""Independently reconstruct final V2 results from request-level CSVs, fail on discrepancies."""
import json, math
from collections import Counter
from common import *

def main():
    root,out=paths(__doc__); src=root/FOCUSED; protocol=read_json(src/'protocol.json')
    complete=read_json(src/'complete.json'); require(complete['status']=='COMPLETE' and complete['runs']==len(PLAN),'Suite is not complete')
    require([tuple(x) for x in protocol['plan']]==PLAN,'Unexpected protocol plan')
    rps=number(protocol['offered_rps']); pt=integer(protocol['prompt_tokens']); ot=integer(protocol['output_tokens'])
    aggregate_rows=read_csv(src/'summary.csv'); aggregate={(x['horizon'],x['policy']):x for x in aggregate_rows}; require(len(aggregate_rows)==len(aggregate)==len(PLAN),'Unexpected aggregate cells')
    logged={}
    for line in (src/'launch.log').read_text().splitlines():
        if line.startswith('RESULT '):
            x=json.loads(line[7:]); key=(x['horizon'],x['policy']); require(key not in logged,'Duplicate RESULT'); logged[key]=x
    require(set(logged)==set(PLAN),'Missing or extra logged RESULT')
    predictions={(r['horizon'],r['policy']):r for r in read_csv(src/'modeled_predictions.csv')}
    records=[]; bins=[]; latency=[]; errors=[]; provenance=[]
    for h,p in PLAN:
        key=(h,p); run=src/'runs'/f'{h}_{p}_rep01'; s=read_json(run/'summary.json'); d=read_json(run/'decision.json'); m=read_json(run/'manifest.json')
        require(s==logged[key],f'{key}: JSON and launch log disagree')
        require(boolean(s['valid']) and s['error'] is None,f'{key}: invalid run')
        require(m['policy']==p and m['initial_topology']==s['initial_topology'],f'{key}: manifest mismatch')
        require(boolean(d['switch'])==boolean(s['switch']),f'{key}: decision mismatch')
        require(d['current']==s['initial_topology'] and (d['candidate'] if boolean(d['switch']) else d['current'])==s['final_topology'],f'{key}: final topology mismatch')
        duration=integer(protocol['duration_sec'][h]); require(duration==integer(s['duration_sec']),f'{key}: duration mismatch')
        phase=m['phase']; require(integer(phase['duration_sec'])==duration and number(phase['rps'])==rps and integer(phase['prompt_tokens'])==pt and integer(phase['max_tokens'])==ot,f'{key}: manifest phase mismatch')
        require(m['duration_hint']=='oracle_exact',f'{key}: duration-hint provenance mismatch')
        n=round(duration*rps); data=read_csv(run/'requests.csv'); require(len(data)==n,f'{key}: incorrect row count')
        required={'request_id','scheduled_sec','finish_sec','status_code','latency_ms','prompt_tokens','completion_tokens'}
        require(required<=set(data[0]),f'{key}: missing columns {required-set(data[0])}')
        seen=set(); counts=Counter(); errors_by_code=Counter(); successful=[]; within=0; steady=0; mismatch=0; bucket=Counter(); outside503=0
        switch_start=number(s['observation_elapsed_sec']); switch_end=switch_start+number(s['switch_elapsed_sec'])
        inner_switch=None
        if boolean(s['switch']):
            switches=read_csv(run/'live_switches.csv'); match=[x for x in switches if x['from_topology']==s['initial_topology'] and x['to_topology']==s['final_topology'] and boolean(x['success'])]
            require(len(match)==1,f'{key}: missing or duplicate successful switch')
            inner_switch=number(match[0]['total_switch_sec']); require(abs(inner_switch-number(s['switch_elapsed_sec']))<=2,f'{key}: switch timing differs by over 2 seconds; inspect logs')
        for x in data:
            rid=integer(x['request_id']); require(rid not in seen,f'{key}: duplicate ID {rid}'); seen.add(rid)
            scheduled=number(x['scheduled_sec']); require(abs(scheduled-rid/rps)<=0.000002,f'{key}: arrival mismatch {rid}')
            finish=number(x['finish_sec']); code=integer(x['status_code']) if x['status_code'].strip() else 0; counts[code]+=1
            if 'success' in x: require(boolean(x['success'])==(code==200),f'{key}: status/flag mismatch {rid}')
            if code==200:
                lat=number(x['latency_ms']); require(lat>=0,f'{key}: negative latency'); successful.append(lat)
                if integer(x['prompt_tokens'])!=pt or integer(x['completion_tokens'])!=ot: mismatch+=1
                if 0<=finish<duration: within+=1; bucket[int(finish//60)]+=1
                if 60<=finish<150: steady+=1
                latency.append(dict(horizon=h,policy=p,request_id=rid,latency_ms=lat,finish_sec=finish))
            elif code!=429:
                errors_by_code[(code,x.get('error',''))]+=1
                if code==503 and not (switch_start<=finish<=switch_end): outside503+=1
        require(seen==set(range(n)),f'{key}: missing request IDs')
        checks={'requests':n,'successful_within_window':within,'successful_including_drain':counts[200],'rejected_429':counts[429],'other_failures':n-counts[200]-counts[429],'invalid_tokens':mismatch}
        for k,v in checks.items(): require(integer(s[k])==v==integer(aggregate[key][k]),f'{key}: {k} mismatch')
        require(mismatch==0,f'{key}: token mismatches')
        p95=percentile(successful,.95); require(abs(p95-number(s['p95_success_latency_ms']))<=.0011,f'{key}: P95 mismatch')
        require(abs(within/duration-number(s['offer_window_rps']))<=.000051,f'{key}: within-window RPS mismatch')
        require(boolean(s['decision_matches_prediction'])==(boolean(s['switch'])==boolean(s['expected_switch'])),f'{key}: prediction flag mismatch')
        pred=number(predictions[key]['predicted_successful'])
        records.append(dict(horizon=h,policy=p,rep=1,duration_sec=duration,initial_topology=s['initial_topology'],final_topology=s['final_topology'],offered=n,within=within,including_drain=counts[200],http_429=counts[429],http_503=counts[503],other_status=n-counts[200]-counts[429]-counts[503],token_mismatches=mismatch,within_rps=within/duration,wall_rps=number(s['wall_clock_rps']),rps_60_150=steady/90,p50_ms=percentile(successful,.5),p95_ms=p95,p99_ms=percentile(successful,.99),switch=boolean(s['switch']),switch_elapsed_sec=number(s['switch_elapsed_sec']),inner_switch_sec=inner_switch,observation_elapsed_sec=switch_start,predicted_within=pred,prediction_error_pct=100*(within/pred-1),http503_outside_harness_interval=outside503))
        for i in range(math.ceil(duration/60)):
            width=min(60,duration-60*i); bins.append(dict(horizon=h,policy=p,start_sec=i*60,end_sec=i*60+width,successful=bucket[i],completion_rps=bucket[i]/width))
        for (code,error),count in errors_by_code.items(): errors.append(dict(horizon=h,policy=p,status_code=code,error=error,count=count))
        for name in ('requests.csv','summary.json','manifest.json','decision.json','live_switches.csv','setup_switches.csv'):
            path=run/name
            if path.exists(): provenance.append(dict(path=str(path.relative_to(root)),sha256=sha(path)))
        print(f'PASS {h} {p}: {within} within window, {counts[200]} including drain; {counts[503]} HTTP 503; {outside503} outside harness interval (inspect boundary timing if nonzero)')
    # Source provenance; outputs written only once all six cells reconcile.
    for name in ('protocol.json','complete.json','summary.csv','launch.log','modeled_predictions.csv','calibration.json'):
        path=src/name; provenance.append(dict(path=str(path.relative_to(root)),sha256=sha(path)))
    write_csv(out/'data/focused_v2_metrics.csv',records); write_csv(out/'data/focused_v2_60s.csv',bins); write_csv(out/'data/focused_v2_success_latency.csv',latency); write_csv(out/'data/focused_v2_provenance.csv',provenance)
    if errors: write_csv(out/'data/focused_v2_errors.csv',errors)
    totals={k:sum(x[k] for x in records) for k in ('offered','within','including_drain','http_429','http_503','other_status','token_mismatches')}
    lookup={(r['horizon'],r['policy']):r for r in records}; comparisons=[]
    for h,baseline in [('short','greedy'),('short','static_best'),('long','static_current'),('long','static_best')]:
        a,b=lookup[(h,'ours')],lookup[(h,baseline)]
        comparisons.append(dict(horizon=h,baseline=baseline,v2_within=a['within'],baseline_within=b['within'],within_change_pct=100*(a['within']/b['within']-1),drain_change_pct=100*(a['including_drain']/b['including_drain']-1),successful_p95_change_pct=100*(a['p95_ms']/b['p95_ms']-1),same_initial_topology=a['initial_topology']==b['initial_topology']))
    write_csv(out/'tables/focused_v2_comparisons.csv',comparisons)
    write_json(out/'reports/focused_v2_audit.json',dict(status='PASS',runs=len(records),totals=totals,comparisons=comparisons,notes=['Latency percentiles: nearest rank, HTTP 200 only.','HTTP 503 outside harness interval is a diagnostic, not automatic invalidation; confirm timing in original logs.','Single repetition per cell; no inferential error bars.','Setup time excluded from fixed-window comparison.','No raw data altered.']))
    table_tex(out/'tables/focused_v2_results.tex',['Horizon / policy','Completions','RPS','P95 (s)','HTTP 503'],[[r['horizon'].title()+' / '+LABEL[r['policy']],r['within'],f"{r['within_rps']:.3f}",f"{r['p95_ms']/1000:.2f}",r['http_503']] for r in records])
    print('AUDIT PASS',json.dumps(totals))
    for c in comparisons: print(f"{c['horizon']} V2 vs {c['baseline']}: {c['within_change_pct']:+.2f}% within-window")
if __name__=='__main__': main()
