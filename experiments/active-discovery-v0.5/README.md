# Active data discovery — public development, round 5

This is a **public synthetic development experiment**, not an independently
sealed blind benchmark, not an open ontology, and not evidence of general
world-model intelligence. Only offline inventory measurements, document
relation/count measurements, and abstract numeric puzzles are involved.
No earlier benchmark labels or sealed evaluation data were used.

Code snapshot: `f7c5eabe46a061ecba00d3e3fc3f9fe449034af4`, tree
`ffdade6399883f4f2ac64cbca74ece2ee51e6c04`, based on
`9a7c3d858176fff919034a200b801d009cc59c58`.

## Protocol

The learner proposes typed observable prediction contracts by enumerating
queryable fields and their allowed horizons, not from a hand-authored task or
formula list. It receives only current observable scalar fields, offer IDs,
time, units, and cost. Current-target aliases and future features cannot enter
the predictor. The public simulator alone owns hidden measurement values.
Each learning query is charged, including unknown or provider failure; replay
returns the same receipt with no new evidence. This is an honest process/API
boundary, not security isolation from malicious Python callbacks.

Each of two preselected public seeds (17, 18) is run in all three research
domains, with four paired arms per domain and seed (24 runs). Four candidate
contracts emerge from each public domain schema, including an independent-noise
observable. Every arm shares the same unlabelled 96-episode pool, 4 common
initial queries per candidate, 64 learning-query cost units, 4 subsequent
selection batches, two random exploration queries per batch when affordable,
fixed primary birth search (64 maximum candidate training scores per fit),
3,840 maximum candidate evaluations per run and a 30 CPU-second post-stage
limit. The latter is checked between stages, not an interruptible hard deadline;
a violating run cannot nominate a capability.

| Arm | Task choice | Measurement choice |
|---|---|---|
| random-random | Uniform random | Uniform random; no committee |
| active-random | Observed prequential progress and diminishing exploration | Uniform random; no committee |
| random-active | Uniform random | Three training-only symbolic models, bootstrap disagreement plus coverage |
| active-active | Prequential progress | Committee disagreement plus coverage |

The committee score is an **information-gain proxy**, not calibrated posterior
uncertainty or exact mutual information. Actual models are learned through
`birth.fit`; the simulator does not provide the desired expression.

Before a validation provider can be called, the learner freezes its program
records, paid receipts and at most two nominations. An independent validation
split of 8 label requests per nomination can only admit or reject that
program; no alternative can be tried with the same validation. The program
must have usable predictions for all observed cases, at least 75% observed
labels, and at least 20% lower MSE than both the training-mean comparator and
persistence when persistence is available. The evaluator then requests 24
separate, final episode labels for every candidate contract. A discovery is
effective only if admitted and again beating the comparators on this final
split. All candidates, including non-nominated, rejected, and abstained,
remain in the denominator. Fallback scoring uses a fixed persistence or
training-mean predictor rather than silently dropping non-nominated tasks.

Final episodes are independently generated but share the public simulator
mechanisms. They are not a new held-out mechanism family.

## Recorded outcome

| Arm | Learning query cost | Unknown/failed learning queries | Nominated | Admitted | Effective / eligible | Validation requests (known) | Final requests (known) | Candidate scores | Measured CPU seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random-random | 384 | 19 | 10 | 9 | 8/24 | 80 (78) | 576 (540) | 4,068 | 12.98 |
| active-random | 384 | 20 | 11 | 11 | 11/24 | 88 (86) | 576 (540) | 3,221 | 5.59 |
| random-active | 384 | 24 | 10 | 9 | 9/24 | 80 (78) | 576 (540) | 9,164 | 27.70 |
| active-active | 384 | 19 | 11 | 10 | 10/24 | 88 (86) | 576 (540) | 8,349 | 38.20 |

All four arms spent precisely 64 learning query units per run and had no
resource-ceiling violations. They had the same maximum candidate evaluation
budget (23,040 per arm), **not the same actual candidate work, CPU seconds,
or validation label requests**. Total learning-plus-validation measurements
were 464, 472, 464 and 472 respectively; the final evaluator additionally
requested 576 labels per arm. The shared simulator-pool construction cost
0.82 CPU seconds. Whole-demo process CPU was 85.29 seconds, wall time
92.14 seconds. Timings are measured on one shared cloud environment, not
a FLOP equivalence claim.

The six paired domain-by-seed blocks give active-random three wins and three
ties versus random-random in effective discoveries, random-active one win
and five ties, and active-active two wins and four ties. There is no basis
here for an independent statistical or net-resource advantage claim. In
particular, committee work is substantially more expensive: 20,572 and
20,260 scored offers in the two committee arms.

Noise control: all 24 independent-noise contract/run combinations were
not nominated. This is specific to this public run, not proof of reliable
noise recognition in other worlds. Among the 96 eligible contract/run
combinations, 54 were not nominated, three nominations failed admission,
and one admitted program failed final validation; all 96 had a nonabstaining
final predictor (including fallback). Effective discoveries total 38/96.

The per-contract error, freeze digest, receipts, decisions, resource counters
and all failures are in the compressed JSON. The JSON's normalized MSE is
scaled by each arm's acquired training data; because acquisition changes
that scale, it is descriptive within an arm and is not a fair across-arm
loss comparison. The final raw MSEs and declared units remain available.

## Reproduce

From the repository root, using Python 3.12 and only the standard library:

```sh
PYTHONDONTWRITEBYTECODE=1 python - <<'PY'
from ywm_research.active_demo import run_active_demo
import json
r = run_active_demo(seeds=(17, 18))
with open('/tmp/active-discovery-public-repeat.json','w',encoding='utf-8') as f:
    json.dump(r, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
print(r['summary'])
PY
```

A repeat should reproduce acquisition/freeze identity and scalar results;
measured CPU and wall timings can vary, so the whole JSON byte hash is
not expected to reproduce. The original recorded compressed evidence can
be checked as follows:

```sh
gzip -dc experiments/active-discovery-v0.5/public-17-18.json.gz | sha256sum
# 6660bf190d4eba244d999c4d1ddb2447171502ac7c9c0461e000f296d60f0e08
```

The decompressed JSON has 2,942,386 bytes; gzip is only archival compression.
The original report was produced once under the preselected public protocol,
without a post-result change to the acquisition mechanism.

Related local verification: 61 tests passed (9 active-acquisition tests plus
World, Birth, GapDetector and independent package isolation tests).

```sh
PYTHONDONTWRITEBYTECODE=1 python -m unittest \
  tests_research.test_active_discovery tests_research.test_world \
  tests_research.test_birth tests_research.test_gaps tests_research.test_isolation
```

## Proposed next independent experiment

The strongest **development hypothesis** is cheap task prioritization without
a committee. Keep committee acquisition as a research option, not the default.
A separate evaluator should preregister random-random vs active-random, the
same learner/budgets, at least 20 paired seeds blocked across multiple
independently designed unseen mechanism families and all three domains.
No sealed labels, rules, or prior blind data go to researchers before freezing.

Allocate 64 learning-query units and exactly two reserved admission slots
(8 independent labels each) to each arm/run. The held-out evaluator scores
the same 24 final labels per eligible contract. If a nomination slot is
empty, count it as a missed discovery; do not replace it or move the reserved
8 labels into learning. Declare 80 units of allocated learning+admission
capacity, actual requests `64 + 8*nominations`, known responses, and
uniformly charged evaluator-only final requests separately. Missing responses
are not free. Report both effective discoveries per allocated unit and per
actual learning/admission unit, and total measured CPU/candidate/row work.

Preregister either common training-warmup scaling or a fixed evaluator
measurement scale per typed contract for comparable normalized loss.
Do not use own-arm acquisition variance as the denominator when claiming
cross-arm loss improvement. Retain all eligible contracts and failed/empty
slots. A prospective success gate is at least 10% more effective discoveries
at the same allocated capacity, a positive paired cluster confidence lower
bound across unseen mechanism/seed blocks, and separately assessed CPU
noninferiority. Otherwise report the estimated effect and uncertainty as
inconclusive or negative; do not redefine success from the public pilot.
