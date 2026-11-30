#!/usr/bin/env python3
"""Verify recorded input hashes and generate a manuscript asset index and output manifest."""
from common import *
ASSETS=[
('architecture_system','conceptual','main','Logical gateway, scheduler, observer and experiment control path. Request records are benchmark outputs; diagram is not a measured network map.'),
('architecture_gpu_topologies','conceptual','main','Logical TP1, TP2 and TP4 engine groupings across four GPUs. TP4 is historical only in this study’s final protocol.'),
('architecture_v2_workflow','conceptual','main','Focused controller decision using frozen capacity, switching cost, safety factor and supplied duration hint.'),
('historical_characterization_throughput_polished','measured','main','Historical allocation, 75 cells, one trial per cell; throughput includes elapsed drain, not steady-state capacity.'),
('historical_characterization_latency_polished','measured','supplement','Historical successful-request P95 from archived summaries; one trial per cell.'),
('historical_switch_heatmap','measured','main','One historical measurement per directed transition; elapsed seconds.'),
('historical_switch_readiness_polished','measured','supplement','Model health readiness and total transition time are cumulative, not additive.'),
('hardware_matched_windows','measured','supplement','Allocations 2 and 3, common 90–150 s completion window; remaining configuration differences may confound comparison.'),
('hardware_tp2_diagnostics','measured','supplement','Backend per-request median tokens/s; allocation and sampler comparisons do not establish causality.'),
('historical_v1_performance','measured','main','Two repetitions per policy, including drain normalized by offered duration; separate from focused V2.'),
('historical_v1_outcomes','measured','supplement','Historical outcomes per repetition; proxy baseline is local, not external system implementation.'),
('calibration_early_vs_sustained','measured','main','Matched early completion windows and descriptive final 300 s; four no-switch runs.'),
('v2_policy_comparison','measured','main','Within-window completions, one repetition per cell; Static-Best is preconfigured, adaptive policies and Static-Current start on Two TP2.'),
('v2_completion_timeline','measured','main','60-second completion bins; switch timing based on measured harness intervals.'),
('v2_http_outcomes','measured','main','HTTP outcomes include drain; 503 responses associated with intentional reconfiguration.'),
('v2_success_latency_ecdf','measured','main','Empirical distribution conditional on HTTP 200; failures excluded, one run per configuration.'),
('v2_prediction_vs_measured','mixed','supplement','Frozen model predictions and observed within-window completions are distinguished.'),
('modeled_duration_sensitivity_polished','modeled','main','Deterministic model, constant rates, zero service while switching, 70 s observation approximation; not new experiments.'),
('modeled_switch_cost_sensitivity','modeled','supplement','Realized cost sensitivity with frozen controller decisions; not new experiments.'),
('modeled_estimation_sensitivity','modeled','supplement','Duration and target capacity estimation error grid; regret relative to best stay/switch action under modeled conditions.')]
def main():
    root,out=paths(__doc__); inv=read_csv(out/'inventory/source_files.csv'); require(len(inv)>0,'Empty inventory'); changed=[]
    for r in inv:
        p=root/r['path'];
        if not p.is_file() or p.stat().st_size!=integer(r['bytes']) or sha(p)!=r['sha256']:changed.append(r['path'])
    require(not changed,'Source changed or missing: '+str(changed))
    reports=['focused_v2_audit','historical_characterization','historical_reconfiguration','hardware_variability','historical_v1','calibration_accuracy','architecture_system','architecture_gpu_topologies','architecture_v2_workflow','publication_tables','figure_polish'];
    for name in reports:require(read_json(out/'reports'/f'{name}.json')['status']=='PASS',f'{name} did not pass')
    a=read_json(out/'reports/focused_v2_audit.json');require(a['runs']==6 and a['totals']['offered']==97200 and a['totals']['token_mismatches']==0,'Focused totals changed');require(sum(integer(r['offered']) for r in read_csv(out/'data/historical_v1_metrics.csv'))==288000,'Historical count changed')
    index=[]
    for name,kind,placement,caption in ASSETS:
        for ext in ('pdf','svg','png'):
            p=out/'figures'/ext/f'{name}.{ext}';require(p.is_file() and p.stat().st_size>0,f'Missing figure {p}')
        index.append(dict(asset=name,kind=kind,suggested_placement=placement,caption=caption,pdf=f'figures/pdf/{name}.pdf'))
    write_csv(out/'tables/figure_index.csv',index)
    (out/'reports/FIGURE_CAPTIONS.md').write_text('# Figure catalog (candidate placement, not final numbering)\n\n'+ '\n\n'.join(f'## {i+1}. {r["asset"]}\n\n**{r["kind"]} · {r["suggested_placement"]}**\n\n{r["caption"]}' for i,r in enumerate(index))+'\n')
    entries=[]
    for d in ('scripts','data','figures','tables','reports','inventory'):
        for p in sorted((out/d).rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p.name not in ('final_reproducibility.json','output_manifest.csv') and p.suffix!='.pyc': entries.append(dict(path=str(p.relative_to(out)),bytes=p.stat().st_size,sha256=sha(p)))
    write_csv(out/'inventory/output_manifest.csv',entries)
    write_json(out/'reports/final_reproducibility.json',{'status':'PASS','source_files_rehashed':len(inv),'source_changes':changed,'audits_checked':reports,'candidate_figures':len(index),'outputs_hashed':len(entries),'notes':['Checks originally inventoried regular files only; supplemental archive audit separate.','Checks output presence and hashes, not independent rerender equality.','Original empirical source untouched.','Conceptual and modeled figures are not measurements.','One repetition per final cell; exact horizon hint; non-exhaustive baseline matrix; measured switch durations differ.']});print('13 PASS: source files unchanged; candidate asset inventory complete')
if __name__=='__main__':main()
