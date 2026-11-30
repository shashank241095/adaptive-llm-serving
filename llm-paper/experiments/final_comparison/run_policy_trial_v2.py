#!/usr/bin/env python3
import argparse, asyncio, csv, json, math, os, shlex, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandas as pd
from transformers import AutoTokenizer

PROJECT = Path('/workspace/llm-paper')
MODEL = 'Qwen/Qwen3-8B'
SERVED_MODEL = 'qwen3-8b'
HF_HOME = '/workspace/huggingface'
VLLM_CACHE = '/workspace/vllm-cache'
GATEWAY = 'http://127.0.0.1:8000'
POLICY_FILE = PROJECT/'analysis/adaptive_policy/topology_policy.csv'
SWITCH_POLICY_FILE = PROJECT/'analysis/adaptive_policy/switch_aware_policy.csv'
RUNTIME_SWITCH_FILE = PROJECT/'analysis/adaptive_policy/adaptive_switches.csv'
CHAR_ROOT = PROJECT/'results/final_blackwell/characterization'

TOPOLOGIES = {
    'four_replicas': [
        {'gpus':'0','port':8101,'tp':1}, {'gpus':'1','port':8102,'tp':1},
        {'gpus':'2','port':8103,'tp':1}, {'gpus':'3','port':8104,'tp':1}],
    'two_tp2': [
        {'gpus':'0,1','port':8102,'tp':2}, {'gpus':'2,3','port':8103,'tp':2}],
    'tp4': [{'gpus':'0,1,2,3','port':8102,'tp':4}],
}
TOKENS = {
    'short_short': (128,100), 'long_short': (2048,100),
    'short_long': (128,500), 'long_long': (2048,500),
}
WORKERS = {
    'four_replicas': {'worker-0','worker-1','worker-2','worker-3'},
    'two_tp2': {'worker-1','worker-2'}, 'tp4': {'worker-1'},
}

sys.path.insert(0, str(PROJECT))
from experiments.characterization.run_characterization import make_exact_prompt, chat_token_count


def now(): return datetime.now(timezone.utc).isoformat()

def append_csv(path, row):
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)

    existing = []
    fields = []

    if path.exists() and path.stat().st_size:
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            fields = list(reader.fieldnames or [])
            existing = list(reader)

        if any(None in r for r in existing):
            raise RuntimeError(f"Malformed existing CSV: {path}")

    new_fields = [k for k in row if k not in fields]

    if fields and not new_fields:
        with path.open("a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)
        return

    fields.extend(new_fields)

    tmp = path.with_name(path.name + ".tmp")

    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(existing)
        writer.writerow(row)

    tmp.replace(path)


def write_csv(path, rows):
    if not rows: return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

def ok(url, timeout=2):
    try: return httpx.get(url, timeout=timeout).status_code == 200
    except Exception: return False

def observer():
    r = httpx.get(GATEWAY+'/adaptive/status', timeout=5); r.raise_for_status(); return r.json()

def ensure_gateway():
    if ok(GATEWAY+'/health'): return
    log = PROJECT/'results/final_comparison/gateway.log'; log.parent.mkdir(parents=True, exist_ok=True)
    cmd = f"cd {PROJECT} && source .venv/bin/activate && nohup uvicorn app.main:app --host 127.0.0.1 --port 8000 > {log} 2>&1 < /dev/null &"
    subprocess.run(['bash','-lc',cmd], check=True)
    end=time.time()+60
    while time.time()<end:
        if ok(GATEWAY+'/health'): return
        time.sleep(1)
    raise RuntimeError('gateway did not start')

def detect_topology():
    p={x:ok(f'http://127.0.0.1:{x}/health') for x in (8101,8102,8103,8104)}
    if all(p.values()): return 'four_replicas'
    if p[8102] and p[8103] and not p[8101] and not p[8104]: return 'two_tp2'
    if p[8102] and not p[8101] and not p[8103] and not p[8104]: return 'tp4'
    return None

def stop_vllm(): subprocess.run(['bash','-lc',"pkill -TERM -f '[v]llm serve' || true"], check=False)

def wait_gpu_clear(timeout=90):
    end=time.time()+timeout
    while time.time()<end:
        r=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'], capture_output=True, text=True)
        if not r.stdout.strip(): return
        time.sleep(1)
    raise RuntimeError('GPU did not clear')

def start_topology(topology):
    logdir=Path('/workspace/reconfig_logs'); logdir.mkdir(parents=True, exist_ok=True)
    rid=datetime.now().strftime('%Y%m%d_%H%M%S')
    for x in TOPOLOGIES[topology]:
        log=logdir/f"{rid}_{topology}_{x['port']}.log"
        v=(f"export HF_HOME={HF_HOME}; export VLLM_CACHE_ROOT={VLLM_CACHE}; "
           f"CUDA_VISIBLE_DEVICES={x['gpus']} {PROJECT}/.venv/bin/vllm serve {MODEL} "
           f"--host 0.0.0.0 --port {x['port']} --served-model-name {SERVED_MODEL} "
           f"--max-model-len 8192 --tensor-parallel-size {x['tp']} "
           f"--safetensors-load-strategy prefetch --enable-per-request-metrics "
           f"--no-enable-prefix-caching --generation-config vllm")
        subprocess.run(['bash','-lc',f"nohup bash -lc {shlex.quote(v)} > {shlex.quote(str(log))} 2>&1 < /dev/null &"], check=True)

def wait_direct(topology, timeout=900):
    end=time.time()+timeout; ports=[x['port'] for x in TOPOLOGIES[topology]]
    while time.time()<end:
        if all(ok(f'http://127.0.0.1:{p}/health') for p in ports): return
        time.sleep(2)
    raise RuntimeError(f'{topology} health timeout')

def direct_inference(topology):
    p=TOPOLOGIES[topology][0]['port']
    r=httpx.post(f'http://127.0.0.1:{p}/v1/chat/completions', json={
        'model':SERVED_MODEL,'messages':[{'role':'user','content':'Return ready.'}],
        'max_tokens':8,'chat_template_kwargs':{'enable_thinking':False}}, timeout=180)
    r.raise_for_status()

def wait_gateway(topology, timeout=90):
    end=time.time()+timeout
    while time.time()<end:
        try:
            if set(observer().get('healthy_workers') or []) == WORKERS[topology]: return
        except Exception: pass
        time.sleep(2)
    raise RuntimeError(f'gateway did not converge to {topology}')

def gateway_inference():
    deadline = time.monotonic() + 300
    attempts = 0

    while True:
        remaining = deadline - time.monotonic()

        if remaining <= 0:
            raise RuntimeError("Gateway readiness timed out")

        attempts += 1

        r = httpx.post(
            GATEWAY + '/generate',
            json={
                'prompt': 'Return ready.',
                'max_tokens': 8,
                'benchmark': True
            },
            timeout=min(180, remaining)
        )

        if r.status_code == 429:
            print(
                f"Gateway busy (429), retry {attempts}",
                flush=True
            )
            time.sleep(2)
            continue

        r.raise_for_status()
        return

def switch(source, target, log, counted=True):
    if source==target: return {'total_switch_sec':0.0,'success':True}
    if detect_topology()!=source: raise RuntimeError(f'expected {source}, detected {detect_topology()}')
    t0=time.perf_counter(); row={'timestamp_start_utc':now(),'from_topology':source,'to_topology':target,'counted':counted}
    try:
        stop_vllm(); wait_gpu_clear(); t1=time.perf_counter()
        start_topology(target); t2=time.perf_counter()
        wait_direct(target); t3=time.perf_counter()
        direct_inference(target); t4=time.perf_counter()
        wait_gateway(target); t5=time.perf_counter()
        gateway_inference(); t6=time.perf_counter()
        row.update({'shutdown_sec':round(t1-t0,3),'launch_dispatch_sec':round(t2-t1,3),
                    'model_health_sec':round(t3-t2,3),'direct_inference_sec':round(t4-t3,3),
                    'gateway_topology_ready_sec':round(t5-t0,3),'gateway_inference_sec':round(t6-t5,3),
                    'total_switch_sec':round(t6-t0,3),'success':True,'error':''})
    except Exception as e:
        row.update({'total_switch_sec':round(time.perf_counter()-t0,3),'success':False,'error':repr(e)})
        append_csv(log,row); raise
    append_csv(log,row); return row

def ensure_topology(target, log):
    cur=detect_topology()
    if cur==target: return
    if cur is None:
        stop_vllm(); wait_gpu_clear(); start_topology(target); wait_direct(target); direct_inference(target); wait_gateway(target); gateway_inference(); return
    switch(cur,target,log,counted=False)

def v2_rates(workload, rps):
    import csv

    path = PROJECT / "analysis/adaptive_policy_v2/topology_policy.csv"

    with open(path) as f:
        rows = [
            r for r in csv.DictReader(f)
            if r["workload"] == workload
        ]

    if not rows:
        raise RuntimeError(f"Unknown workload: {workload}")

    row = min(
        rows,
        key=lambda r: (
            abs(float(r["arrival_rate_rps"]) - rps),
            float(r["arrival_rate_rps"])
        )
    )

    rates = {
        t: float(row[t])
        for t in ["four_replicas", "two_tp2", "tp4"]
    }

    return rates, float(row["arrival_rate_rps"])


def lookup_best(workload, rps):
    rates, matched = v2_rates(workload, rps)
    return max(rates, key=rates.get), matched


def effective_cost(src, dst, profiled):
    import csv

    path = (
        PROJECT /
        "analysis/adaptive_policy_v2/switch_costs_frozen.csv"
    )

    with open(path) as f:
        for row in csv.DictReader(f):
            if (
                row["from_topology"] == src
                and row["to_topology"] == dst
            ):
                return max(
                    float(profiled),
                    float(row["effective_switch_sec"])
                )

    raise RuntimeError(
        f"Missing frozen switch cost: {src} -> {dst}"
    )


def ours_decision(workload, rps, current, expected, safety):
    import csv

    rates, matched = v2_rates(workload, rps)

    target = max(rates, key=rates.get)
    gain = rates[target] - rates[current]

    meta = {
        "matched_rps": matched,
        "current_throughput_rps": rates[current],
        "target_throughput_rps": rates[target],
        "throughput_gain_rps": gain,
        "remaining_expected_sec": expected,
    }

    if target == current or gain <= 0:
        meta.update({
            "policy_reason": "already_best",
            "required_duration_sec": 0.0
        })

        return current, False, meta

    path = PROJECT / "analysis/adaptive_policy_v2/switch_aware_policy.csv"

    with open(path) as f:
        costs = [
            float(row["switch_cost_sec"])
            for row in csv.DictReader(f)
            if row["current_topology"] == current
            and row["target_topology"] == target
        ]

    if not costs:
        raise RuntimeError(
            f"Missing switch cost: {current} -> {target}"
        )

    profiled = max(costs)

    cost = max(
        profiled,
        effective_cost(current, target, profiled)
    )

    break_even = rates[target] * cost / gain
    required = break_even * safety

    meta.update({
        "policy_reason": "throughput_gain",
        "profiled_switch_cost_sec": profiled,
        "effective_switch_cost_sec": cost,
        "break_even_total_sec": break_even,
        "required_duration_sec": required,
        "predicted_net_gain_requests": (
            rates[target] * max(0, expected - cost)
            - rates[current] * expected
        )
    })

    return target, expected >= required, meta


def fit_token_thresholds():
    # Frozen V1 calibration for pilot comparability.
    return 3850.0, 31398.0, 0.88


def token_target(workload,rps,thr):
    p,o=TOKENS[workload]; pressure=rps*(p+o); t1,t2,_=thr
    return ('tp4' if pressure<=t1 else ('two_tp2' if pressure<=t2 else 'four_replicas')),pressure

def char_summary(topology):
    for p in [CHAR_ROOT/topology/'characterization_summary.csv', CHAR_ROOT/topology/'trial_01'/'summary.csv']:
        if p.exists(): return p
    return None

def static_best(phases):
    scores = {
        t: 0.0
        for t in ["four_replicas", "two_tp2", "tp4"]
    }

    for phase in phases:
        rates, _ = v2_rates(
            phase["workload"],
            float(phase["rps"])
        )

        for topology in scores:
            scores[topology] += (
                rates[topology] * float(phase["duration_sec"])
            )

    return max(scores, key=scores.get), scores


async def stable_observation(workload,rps,confirm=3,interval=5,timeout=120):
    end=time.time()+timeout; n=0
    await asyncio.sleep(60)
    while time.time()<end:
        try:
            x=observer(); valid=x.get('ready') and x.get('workload')==workload and x.get('rps') is not None and rps*.9<=float(x['rps'])<=rps*1.1 and float(x.get('idle_sec',999))<2
            n=n+1 if valid else 0
            if valid: print(f"observation {n}/{confirm}: {x['workload']} {x['rps']} RPS")
            if n>=confirm: return x
        except Exception: n=0
        await asyncio.sleep(interval)
    raise RuntimeError('observer stabilization timeout')

async def one_request(client,rid,prompt,max_tokens,target,start):
    loop = asyncio.get_running_loop()
    delay = target - loop.time()

    if delay > 0:
        await asyncio.sleep(delay)

    s = loop.time()

    row = {
        "request_id": rid,
        "scheduled_sec": round(target-start,6),
        "send_sec": round(s-start,6),
        "send_epoch": time.time(),
        "prompt_tokens": None,
        "completion_tokens": None,
    }

    try:
        r = await client.post(
            GATEWAY+"/generate",
            json={
                "prompt": prompt,
                "max_tokens": max_tokens,
                "benchmark": True
            }
        )

        f = loop.time()

        row.update({
            "finish_sec": round(f-start,6),
            "finish_epoch": time.time(),
            "latency_ms": round((f-s)*1000,3),
            "status_code": r.status_code,
            "success": r.status_code == 200,
            "error": "" if r.status_code == 200 else r.text[:200]
        })

        if r.status_code == 200:
            try:
                usage = r.json().get("usage") or {}
                row["prompt_tokens"] = usage.get("prompt_tokens")
                row["completion_tokens"] = usage.get("completion_tokens")
            except Exception as e:
                row["error"] = "Usage parsing failed: " + repr(e)

    except Exception as e:
        f = loop.time()

        row.update({
            "finish_sec": round(f-start,6),
            "finish_epoch": time.time(),
            "latency_ms": round((f-s)*1000,3),
            "status_code": None,
            "success": False,
            "error": repr(e)
        })

    return row


async def traffic(phase,prompts,out):
    rps=float(phase['rps']); duration=int(phase['duration_sec']); total=int(round(rps*duration)); timeout=httpx.Timeout(300,connect=5,pool=300); limits=httpx.Limits(max_connections=512,max_keepalive_connections=256)
    rows=[]; pending=set(); loop=asyncio.get_running_loop(); start=loop.time()
    async with httpx.AsyncClient(timeout=timeout,limits=limits) as client:
        for rid in range(total):
            target=start+rid/rps; delay=target-loop.time()
            if delay>0: await asyncio.sleep(delay)
            t=asyncio.create_task(one_request(client,rid,prompts[rid%len(prompts)],phase['max_tokens'],target,start)); pending.add(t)
            done={x for x in pending if x.done()}
            for x in done: rows.append(x.result())
            pending-=done
        if pending: rows.extend(await asyncio.gather(*pending))
    rows.sort(key=lambda x:x['request_id']); write_csv(out,rows); return rows

def phase_summary(rows,phase,policy,rep,start_top,final_top,decision,sw):
    okr=[r for r in rows if r.get('status_code')==200]; lat=sorted(r['latency_ms'] for r in okr); n=len(rows); rej=sum(r.get('status_code')==429 for r in rows)
    def pct(q):
        if not lat:return None
        return round(lat[max(0,min(len(lat)-1,math.ceil(q*len(lat))-1))],3)
    return {'timestamp_utc':now(),'policy':policy,'repetition':rep,'phase':phase['name'],'workload':phase['workload'],'rps':phase['rps'],'duration_sec':phase['duration_sec'],'expected_duration_sec':phase['expected_duration_sec'],'start_topology':start_top,'final_topology':final_top,'decision':decision,'switch_sec':(sw or {}).get('total_switch_sec',0.0),'requests':n,'successful':len(okr),'rejected_429':rej,'failures':n-len(okr)-rej,'success_rate_pct':round(100*len(okr)/n,3) if n else 0,'goodput_offer_window_rps':round(len(okr)/float(phase['duration_sec']),3),'p50_ms':pct(.5),'p95_ms':pct(.95),'p99_ms':pct(.99)}

async def main(args):
    os.chdir(PROJECT); ensure_gateway(); cfg=json.load(open(args.trace)); phases=cfg['phases']; run=PROJECT/'results/final_comparison_v2'/cfg['trace_name']/args.policy/f"rep_{args.rep:02d}"; run.mkdir(parents=True,exist_ok=False); slog=run/'switches.csv'
    tok=AutoTokenizer.from_pretrained(MODEL); pools={}
    for w in sorted({p['workload'] for p in phases}):
        target=TOKENS[w][0]; prompts=[make_exact_prompt(tok,target,args.rep*100000+i) for i in range(32)]
        if {chat_token_count(tok,p) for p in prompts}!={target}: raise RuntimeError(f'exact prompt failed: {w}')
        pools[w]=prompts
    sb,scores=static_best(phases); thr=fit_token_thresholds(); json.dump({'created_utc':now(),'policy':args.policy,'repetition':args.rep,'trace':cfg,'static_best_topology':sb,'static_scores':scores,'token_thresholds':{'low_medium':thr[0],'medium_high':thr[1],'calibration_accuracy':thr[2]},'safety_factor':args.safety_factor},open(run/'manifest.json','w'),indent=2)
    initial=sb if args.policy=='static_best' else cfg.get('initial_topology','tp4'); print('SETUP ->',initial); ensure_topology(initial,slog)

    print("Running token-count preflight", flush=True)

    async with httpx.AsyncClient(timeout=300) as client:
        for workload in sorted(pools):
            p, o = TOKENS[workload]
            now_sec = asyncio.get_running_loop().time()

            probe = await one_request(
                client, -1, pools[workload][0],
                o, now_sec, now_sec
            )

            assert probe["status_code"] == 200, probe
            assert probe["prompt_tokens"] == p, probe
            assert probe["completion_tokens"] == o, probe

            print("TOKEN CHECK PASSED:", workload, p, o)

    trace_started = asyncio.get_running_loop().time()
    summaries=[]
    for i,ph0 in enumerate(phases,1):
        ph=dict(ph0); p,o=TOKENS[ph['workload']]; ph.setdefault('prompt_tokens',p); ph.setdefault('max_tokens',o); ph.setdefault('expected_duration_sec',ph['duration_sec'])
        print('\n'+'#'*70); print(args.policy,'rep',args.rep,'phase',i,ph['name']); print('#'*70)
        phase_started=asyncio.get_running_loop().time(); task=asyncio.create_task(traffic(ph,pools[ph['workload']],run/f"phase_{i:02d}_{ph['name']}_requests.csv")); obs=await stable_observation(ph['workload'],float(ph['rps']),args.confirmations,args.confirmation_interval,args.observer_timeout); observation_elapsed=asyncio.get_running_loop().time()-phase_started; rps=float(obs['rps']); cur=detect_topology(); meta={}; target=cur; do=False
        if args.policy=='static_best': target=sb; decision=f'STAY static_best={sb}'
        elif args.policy=='greedy': target,m=lookup_best(ph['workload'],rps); meta={'matched_rps':m}; do=target!=cur; decision=f'SWITCH->{target}' if do else 'STAY already_best'
        elif args.policy=='token_aware': target,pressure=token_target(ph['workload'],rps,thr); meta={'token_pressure_per_sec':pressure,'threshold_low_medium':thr[0],'threshold_medium_high':thr[1],'calibration_accuracy':thr[2]}; do=target!=cur; decision=f'SWITCH->{target}' if do else 'STAY token_regime'
        else: target,do,meta=ours_decision(ph['workload'],rps,cur,max(0.0,float(ph['expected_duration_sec'])-observation_elapsed),args.safety_factor); decision=f'SWITCH->{target}' if do else 'STAY cost_aware'
        drow={'timestamp_utc':now(),'policy':args.policy,'repetition':args.rep,'phase':ph['name'],'workload':ph['workload'],'observed_rps':round(rps,3),'current_topology':cur,'target_topology':target,'decision':decision,'expected_duration_sec':ph['expected_duration_sec'],'observation_elapsed_sec':round(observation_elapsed,3),**meta}; append_csv(run/'decisions.csv',drow); print(json.dumps(drow,indent=2,default=str))
        sw=None
        if do: sw=await asyncio.to_thread(switch,cur,target,slog,True)
        rows=await task
        invalid = [
            r for r in rows
            if r.get("status_code") == 200
            and (
                r.get("prompt_tokens") != ph["prompt_tokens"]
                or r.get("completion_tokens") != ph["max_tokens"]
            )
        ]

        if invalid:
            raise RuntimeError(
                f"Token mismatch in {len(invalid)} responses"
            )

        phase_wall = asyncio.get_running_loop().time()-phase_started
        summ=phase_summary(rows,ph,args.policy,args.rep,cur,detect_topology(),decision,sw)
        summ["wall_clock_sec"] = round(phase_wall,3)
        summ["wall_clock_goodput_rps"] = round(
            summ["successful"]/phase_wall,3
        )
        append_csv(run/'phase_summary.csv',summ); summaries.append(summ); print(json.dumps(summ,indent=2))
    dur=sum(float(x['duration_sec']) for x in phases); req=sum(x['requests'] for x in summaries); suc=sum(x['successful'] for x in summaries); rej=sum(x['rejected_429'] for x in summaries); fail=sum(x['failures'] for x in summaries)
    counted=[]
    if slog.exists():
        d=pd.read_csv(slog); counted=d[d['counted'].astype(str).str.lower().isin(['true','1','yes'])].to_dict('records') if not d.empty else []
    out={'timestamp_utc':now(),'policy':args.policy,'repetition':args.rep,'trace_name':cfg['trace_name'],'duration_sec':dur,'requests':req,'successful':suc,'rejected_429':rej,'failures':fail,'success_rate_pct':round(100*suc/req,3),'goodput_offer_window_rps':round(suc/dur,3),'counted_switches':len(counted),'total_counted_switch_sec':round(sum(float(x.get('total_switch_sec',0)) for x in counted),3),'final_topology':detect_topology()}
    wall = asyncio.get_running_loop().time()-trace_started
    out["wall_clock_sec"] = round(wall,3)
    out["wall_clock_goodput_rps"] = round(suc/wall,3)
    json.dump(out,open(run/'trace_summary.json','w'),indent=2); append_csv(PROJECT/'results/final_comparison_v2/all_runs_summary.csv',out); print('\nCOMPLETE\n'+json.dumps(out,indent=2))

def parse():
    p=argparse.ArgumentParser(); p.add_argument('--policy',required=True,choices=['static_best','greedy','token_aware','ours']); p.add_argument('--rep',required=True,type=int,choices=[1,2,3]); p.add_argument('--trace',default=str(PROJECT/'experiments/final_comparison/config/focused_trace.json')); p.add_argument('--safety-factor',type=float,default=1.25); p.add_argument('--confirmations',type=int,default=3); p.add_argument('--confirmation-interval',type=float,default=5); p.add_argument('--observer-timeout',type=float,default=120); return p.parse_args()
if __name__=='__main__': asyncio.run(main(parse()))
