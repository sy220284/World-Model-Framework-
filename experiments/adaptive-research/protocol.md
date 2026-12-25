# Second-round frozen routing evaluation

The evaluator is external to the learner. It compares a fixed symbolic search,
a fixed small learned backend, and an automatic selector on identical support
(48), selection (20), and unlabelled final (32) samples. A separate disclosed
development sample set may be used to develop the selector; its evaluation
episodes use independent seeds. Nine undisclosed synthetic scalar mechanism
families are used for final evaluation; three seed repeats and three
development-family retention tasks per repeat. This is deliberately a small
synthetic test, not an estimate of real-world capability or indefinite memory
retention. The three held seed values and mechanisms are sealed in the
evaluator. The final truth never enters the worker's input, learning memory,
or validation. Every method is tested in a fresh independent process,
with the complete learner import/fit/selection/inference cost included.
Method order varies deterministically by task. The evaluator excludes the
cost of grading truth, which is identical external evaluation work.

Fixed method budgets: symbolic 100 candidate trials; learned hidden=8,
epochs=180, learning_rate=0.04; seed 19. Route must use identical configured
budgets, with early selection allowed. Worker CPU is whole-process user + system
CPU, wall-clock includes launch and exit, and peak RSS is reported in KiB on
Linux. Timeout is 30 seconds per process; failures and abstentions remain
in the denominator. Normalized RMSE is computed relative to the training
label standard deviation; final pass means NRMSE <= 0.20. Missing/invalid
predictions are treated as NRMSE=10 for aggregate error rather than being
removed.

The predeclared comparison uses the stronger fixed method in blind accuracy,
breaking ties by mean penalized NRMSE and CPU. Retention uses the stronger
fixed method on the retention set. Auto must not lose more than 2 percentage
points in either accuracy rate or increase mean penalized NRMSE by more than
0.02. The net-benefit screen requires that quality floor and either at least
15% total CPU and 10% wall-clock reduction, or at least 5 percentage points
blind accuracy improvement with CPU growth <=5% and wall growth <=10%.
If any required arm has execution faults, the screen cannot pass. RSS is
reported separately. This is a preregistered screening rule, not a statistical
proof. It does not reuse any previous held family or previous held labels.
