# Figure catalog (candidate placement, not final numbering)

## 1. architecture_system

**conceptual · main**

Logical gateway, scheduler, observer and experiment control path. Request records are benchmark outputs; diagram is not a measured network map.

## 2. architecture_gpu_topologies

**conceptual · main**

Logical TP1, TP2 and TP4 engine groupings across four GPUs. TP4 is historical only in this study’s final protocol.

## 3. architecture_v2_workflow

**conceptual · main**

Focused controller decision using frozen capacity, switching cost, safety factor and supplied duration hint.

## 4. historical_characterization_throughput_polished

**measured · main**

Historical allocation, 75 cells, one trial per cell; throughput includes elapsed drain, not steady-state capacity.

## 5. historical_characterization_latency_polished

**measured · supplement**

Historical successful-request P95 from archived summaries; one trial per cell.

## 6. historical_switch_heatmap

**measured · main**

One historical measurement per directed transition; elapsed seconds.

## 7. historical_switch_readiness_polished

**measured · supplement**

Model health readiness and total transition time are cumulative, not additive.

## 8. hardware_matched_windows

**measured · supplement**

Allocations 2 and 3, common 90–150 s completion window; remaining configuration differences may confound comparison.

## 9. hardware_tp2_diagnostics

**measured · supplement**

Backend per-request median tokens/s; allocation and sampler comparisons do not establish causality.

## 10. historical_v1_performance

**measured · main**

Two repetitions per policy, including drain normalized by offered duration; separate from focused V2.

## 11. historical_v1_outcomes

**measured · supplement**

Historical outcomes per repetition; proxy baseline is local, not external system implementation.

## 12. calibration_early_vs_sustained

**measured · main**

Matched early completion windows and descriptive final 300 s; four no-switch runs.

## 13. v2_policy_comparison

**measured · main**

Within-window completions, one repetition per cell; Static-Best is preconfigured, adaptive policies and Static-Current start on Two TP2.

## 14. v2_completion_timeline

**measured · main**

60-second completion bins; switch timing based on measured harness intervals.

## 15. v2_http_outcomes

**measured · main**

HTTP outcomes include drain; 503 responses associated with intentional reconfiguration.

## 16. v2_success_latency_ecdf

**measured · main**

Empirical distribution conditional on HTTP 200; failures excluded, one run per configuration.

## 17. v2_prediction_vs_measured

**mixed · supplement**

Frozen model predictions and observed within-window completions are distinguished.

## 18. modeled_duration_sensitivity_polished

**modeled · main**

Deterministic model, constant rates, zero service while switching, 70 s observation approximation; not new experiments.

## 19. modeled_switch_cost_sensitivity

**modeled · supplement**

Realized cost sensitivity with frozen controller decisions; not new experiments.

## 20. modeled_estimation_sensitivity

**modeled · supplement**

Duration and target capacity estimation error grid; regret relative to best stay/switch action under modeled conditions.
