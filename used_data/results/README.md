# Controlled Landscape × Solver Benchmark

Experiment identifier: `controlled_benchmark_paired`
Git commit: `faf9c6c`

The current problem instance is directly observed by the solver in every episode; adaptation is historical landscape information, not hidden change detection. Every episode starts from the same deterministic initialization policy and does not warm-start from the previous solution.

Primary metric: `ppee_10`, based exclusively on external ground-truth energy and the shared post-perturbation ILP reference. Lower energy is better; adaptive-minus-static differences below zero are improvements.

## Integrity checks

```json
{
  "expected_runs": 400,
  "actual_runs": 400,
  "run_count_ok": true,
  "duplicate_run_keys": 0,
  "duplicate_keys_ok": true,
  "episodes_per_run": 50,
  "runs_with_missing_or_duplicate_episodes": [],
  "episode_completeness_ok": true,
  "ppee_window": [
    25,
    26,
    27,
    28,
    29,
    30,
    31,
    32,
    33,
    34
  ],
  "references_shared": true,
  "trajectories_shared": true,
  "finite_primary_values": true,
  "invalid_reference_runs": 0,
  "all_checks_pass": true
}
```
