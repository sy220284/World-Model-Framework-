# Public partial-inverse experiment (predeclared)

The prior 24-case diagnostic observed zero admission for fixed and bounded search
at 256 candidate scores / 64 expanded nodes per candidate. In all 24 cases,
bounded search lacked at least one root child among scored expressions or observed
training-equivalent features. The hypothesis is that a single local inverse goal
can retain or reconstruct a missing intermediate without preferring it as a
standalone prediction of the global target.

Keep the original bounded backend byte-for-byte. New explicit experimental
backend uses the same shallow and unary search, then one bounded inverse window
before deeper expansions. Derive valid single-valued outer inverses or min/max
partial equalities from paid feature columns. Build a small deterministic
training-row signature index and look up binary compositions of paid features;
partial/rounded equality is proposal-only, never semantic equivalence. Score
each complete executable suggestion on every training row within the existing
candidate and node budgets. Never choose/retry from validation. Charge inverse,
projection, lookup and coverage operations separately against the shared
node-row ceiling; report training and validation work and actual CPU/wall.
No extra grammar, answer-specific functions, recursive inversion, or ambiguous
periodic root inverses.

Freeze cases.py and the test first. Develop on DEVELOPMENT only; evaluate
HOLDOUT after code freeze, without tuning afterward. Holdout is public,
predeclared, not a blind experiment. All cases have 96 training and 32 disjoint
validation observations with candidate budget 256, expanded expression limit 64
and aggregate candidate/probe ceiling 256*64*96 row units. Run fixed, bounded,
and decomposed with the same tasks, same precision, rotating arm order; retain
all rejects and invalid validation. Stop if fewer than two distinct development
mechanism families gain versus bounded or total measured development CPU exceeds 1.25 times bounded CPU. A mechanism
family gains if at least one seed gains admission, counting both seeds and all
regressions in the overall result.
Do not change the default or claim general-purpose discovery. Use a new
independently sealed evaluation before any adoption.
