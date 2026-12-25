# Public development integrity recheck — round 5

This is a second run of the **public synthetic development** experiment, not
an independent or blind benchmark. The original README and
`public-17-18.json.gz` remain unchanged. No independently sealed cases,
labels, mechanisms or results were used in this recheck.

Frozen source: `9d26803a916cca617dd0423c09843a2220ee2b8c`, tree
`36714e7b6d68b2c5c84b83d9b39e22e8f0379f0a`.

## Integrity corrections

- Freeze identity now binds independently checkable public pool identities,
  episodes, input fingerprints, schema, contracts, receipts, decisions,
  nominations and deterministic resource counters. Optional independently
  retained expected digest, offer manifest and fields are checked before
  scoring; receipt cost, episode and contract target/horizon are checked
  against the original offer. Measured timing is excluded from the identity.
- Query ledger charges an offer once, rejects recursive/concurrent requests
  during acquisition, and records failure receipts without refund or replay
  acquisition. Provider evaluation results must be a bounded, exact-length
  built-in list or tuple; this cannot govern hidden work inside external
  providers.
- Known field facts and declared equal-quantity aliases must agree at the
  same episode/entity/time. Multiple entities and causally valid anchors in
  one episode are allowed; the same measurement cell cannot be purchased
  twice. Already visible same-time targets are not discoveries. Feature
  time and units must match the typed contract. Unknown is not zero.
- Cross-phase input identity checks operate across contracts of the same
  input schema/domain/unit/time relation; same-phase use across legitimate
  contracts remains possible. This conservative experimental constraint is
  not a general claim that equal numeric values imply the same event.
- Nomination requires independent observed/prequential episode support.
  Only admitted models enter final model scoring; unadmitted candidates keep
  their denominator position and use the fixed comparator. Insufficient
  final coverage or failed predictions cannot enter primary low-error means.

The 11 new integrity regressions and the 9 existing active-discovery tests
passed. Together with World, Birth, GapDetector and isolated stdlib-only
research CLI tests: **72/72 passed**. A separate actual CLI smoke run with
seed 17, learning budget 24, fit budget 12 completed 12 arms with no resource
violations, insufficient coverage or prediction failures.

## Same public experiment rerun

The archive below was produced by the frozen source with both original seeds
(17, 18), all three public domains and all four arms (24 runs). Verified equal
to the original report: domain/seed pairs, 96 pool episodes, learning budget
64, fit budget 64, candidate and CPU ceilings, 8 validation labels per
nomination, 24 final labels per contract, and the 20% admission improvement
requirement. Contract IDs now include the explicit persistence feature;
changed contract identity, sampling order and admission evidence mean this
is a versioned recheck, not an assertion that every acquired row is identical.

| Arm (6 runs each) | Learning cost | Unknown/failed learning | Candidate scores (old → new) | Nominated / admitted | Effective / eligible (old → new) | Validation requests | Final requests | Nonabstained |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random-random | 384 | 22 | 4068 → 4132 | 11 / 10 | 8/24 → 10/24 | 88 | 576 | 24 |
| active-random | 384 | 24 | 3221 → 3207 | 10 / 9 | 11/24 → 9/24 | 80 | 576 | 24 |
| random-active | 384 | 25 | 9164 → 8792 | 9 / 9 | 9/24 → 9/24 | 72 | 576 | 24 |
| active-active | 384 | 19 | 8349 → 7788 | 10 / 10 | 10/24 → 10/24 | 80 | 576 | 24 |

Total effective discoveries remain 38/96. The corrected run has 96/96
nonabstaining final predictors (including fallback); zero insufficient
coverage contracts, prediction-failure contracts and budget-violation runs.
All 24 noise contract/run combinations remained un-nominated. Actual
validation labels requested were 320 (312 known); final labels requested
were 2304 (2160 known). Same maximum candidate score capacity is not equal
measured work; each arm's ceiling was 23,040. Actual row and execution work
remain in the JSON. Measured whole-demo CPU 36.615 s, wall 37.043 s.
These timings are environment-sensitive and do not establish a speed gain.

**The earlier public active-random advantage is not reproduced**: it now has
nine effective discoveries versus ten for random-random (0 wins, 1 loss,
5 ties over the six matched domain/seed blocks). In this corrected public
report active-active ties random-random in aggregate (1 win, 1 loss, 4 ties),
while random-active has one fewer (1 win, 2 losses, 3 ties). There is no basis
here to claim an active acquisition advantage, either statistically or per
resource. Do not tune the protocol against these public seeds to manufacture
one, or alter the independently sealed evaluation to reflect these results.

## Reproduction and evidence hashes

```sh
PYTHONDONTWRITEBYTECODE=1 python -m ywm_research active-demo \
  --seeds 17 18 --budget 64 --fit-budget 64 | gzip -n > /tmp/active-recheck.json.gz
```

The new recorded archive `public-17-18-integrity.json.gz` was verified with
`gzip -t` and parsed. It contains 4,668,077 decompressed bytes.

- Original decompressed JSON SHA-256 (unchanged):
  `6660bf190d4eba244d999c4d1ddb2447171502ac7c9c0461e000f296d60f0e08`.
- New decompressed JSON SHA-256:
  `e7e73e5b7fd01f67aec328e46f298000b37308e5e6c6d8d835ba79d5f37cf795`.
- New compressed file SHA-256:
  `85d14c3063cb9fbcde9288d242bb0d334068d4c6cd9253633f2e5cef71d84fe6`.
- Frozen digest manifest SHA-256:
  `accc7e6eac7226f6cf93f13a51da5666ca5fb0cd88d50141257be100fcb57dc2`.
  The manifest is the canonical compact JSON list of
  `[[seed, domain, arm], discovery.frozen_digest]` for each of the 24 runs,
  sorted by `(seed, domain, arm)`, UTF-8 encoded. All 24 freeze digests differ
  from the original version because the new identity binds the full manifest.

Measured timing varies on reproduction, so the whole JSON hash is a receipt
of this recorded run, not a required byte identity for subsequent reruns.
