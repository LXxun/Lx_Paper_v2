# HYD-004 interpretation for paper drafting

This is one frozen development evaluation, not the final external confirmation.

The prespecified equal-task normalized BAC-AUC at budgets 0-4 favors CCG over Global OOF by 0.734329 percentage points (paired proxy-group 95% interval 0.245036 to 1.292491). The point difference is driven primarily by the accumulator task (+3.077583 points); cooler (-0.114943), valve (+0.014741) and pump (-0.040064) are nearly tied. This is not an across-task uniform advantage.

The same endpoint is lower for CCG than kNN empirical gain (-2.348784 points; interval -4.318052 to -0.406502) and Plug-in EIG (-4.140345; -5.837227 to -2.492400). The comparison with Posterior separation is +0.514409 (-1.022244 to 1.999274). These are secondary exploratory contrasts without multiplicity correction. Thus the external development data support a contextual advantage over Global OOF under this fixed protocol, but not superiority over all strong baselines.

The identical full-14 endpoints validate the shared diagnostic backend; they are not evidence of a policy advantage. Mean realized gain over the first four reads equals (NLL_0-NLL_4)/4 and is not a statistically independent extra endpoint. Budget 13 BAC favors Global OOF in the auxiliary curve comparison, so the low-budget effect is not an all-budget improvement.

Intervals condition on the fixed fitted models and resample 53 contiguous-setpoint proxy groups from one hydraulic test rig; they do not estimate cross-device or model-retraining uncertainty. There were 4 redraws for missing target classes when collecting 2000 valid common bootstrap draws.

Completed: 20 policy/task rollouts; 300 budget metric rows; 6841 independent output checks; 3 vector figures with visual review. Models fitted during HYD-004: 0. Paper_lx_v5, DIME and final 423-cycle test evaluation remain untouched. Stop here for review; do not rerun or tune on this development outcome.

All exact values, per-task contrasts, raw predictions, actions and bootstrap draws are preserved in results/development_v1. Main evaluation wall time: 676.6755644379882 seconds, on the authorized 4090 server using two CPU linear-algebra threads.
