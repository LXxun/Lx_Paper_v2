# HYD-005 Evidence notes for manuscript drafting

The original423 final-test cycles were evaluated once using unchanged HYD-004 model parameters, feature construction, acquisition methods, budgets and inferential endpoint. No model was fitted and no result-driven selection occurred.

The primary equal-task normalized BAC-AUC0-4 difference, CCG minus Global OOF, was 0.727566879 percentage points, paired95% interval [0.03591754524383109, 1.4229523399999477]. This supports a small low-budget advantage over Global OOF on the final held-out segment cohort, consistent in direction with the separately reported development contrast. It is not a paired comparison between development and test cohorts.

The improvement is concentrated in accumulator: 3.282382173 points, interval [0.4924987332403977, 5.884193858455785]. Other task-specific CCG-minus-Global effects are small or zero; this is not a uniform four-task improvement.

CCG is below kNN empirical gain and Plug-in EIG on the same low-budget endpoint; the complete secondary paired intervals in README and paired_bootstrap.json are negative. The CCG-minus-Posterior separation interval includes zero. The supported claim is a contextual gain over Global OOF under this protocol, not superiority over all strong baselines.

At budget4, the macro BAC difference is 2.034443388 percentage points, interval [0.48268898323919107, 3.614880630371131]. The corresponding NLL difference is -0.0300712245096 nats, interval [-0.06591476700269636, 0.0017255057609230197]; that interval includes zero. Mean first-four-read realized gain is algebraically (NLL0-NLL4)/4, not independent extra evidence. Secondary endpoints and budget-specific intervals are exploratory, without multiplicity adjustment.

The uncertainty estimate resamples63 contiguous-setpoint proxy groups from one test rig with fixed fitted models. It does not measure cross-device or refitting variability. All five methods share the full14-channel endpoint by construction; that endpoint validates a common diagnostic backend, not a policy benefit.

Completed:20 policy/task rollouts,300 budget metric rows,2000 paired group bootstrap draws,7048 independent checks,3 vector figures with visual inspection. The original360 source files remained intact. Final-test evaluation took661.0726951560064 seconds on the authorized4090 server with two CPU linear-algebra threads. Paper_lx_v5 remains unchanged. No further tuning or experiments are launched from this outcome.
