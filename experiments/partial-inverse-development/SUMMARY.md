# Frozen public-only comparison

Algorithm commit `9bdc3d9ec1fc1f08aa261f414b6eeb85cfaa057f`;
original bounded source blob unchanged (`fba7bf288251a7225cb87cca26818dc1a90fd7ca`).
Public development and holdout mechanisms/seeds were committed before code.
These are not independently blinded results.

| Dataset | Fixed admitted | Bounded admitted | New admitted | Bounded CPU s | New CPU s | Bounded combined row units | New combined row units |
|---|---:|---:|---:|---:|---:|---:|---:|
| Complex development (24) | 0 | 0 | 6 | 8.2071 | 8.1004 | 3,213,696 | 4,781,742 |
| Predeclared public holdout (8) | 0 | 0 | 2 | 2.9829 | 2.7624 | 1,195,200 | 1,599,758 |
| Earlier public regression (36, post-freeze) | not rerun | 29 | 30 | 1.2408 | 1.2225 | 294,960 | 424,656 |

- Complex development: three mechanism families gained, two seeds each.
- Holdout: one new mechanism family gained, two seeds.
- Earlier public regression: 29 previous successes preserved; one additional
  admission; six still failed. This extra diagnostic was not part of the main
  predeclared gate.
- Total paired public comparison: 29/68 → 38/68, nine gains, zero regressions,
  30 common failures. Do not generalize these numbers to blind evaluation.
- The main predeclared continuation gate passed (three gain families, CPU ratio
  0.987). The combined row proxy nevertheless rose by ~49% on development;
  measured CPU and row-work proxies are different. The search's candidate scores,
  including all failures, and new inverse/index/match rows share the declared
  ceiling. The unchanged bounded scheduler also reports its original probe
  counters separately; the row proxy does not count every instruction.
- The majority of complex mechanisms failed (24/32); periodic, multi-layer,
  and noninvertible composition remain limited. No automatic defaults, publication
  changes, or claims of learned universal primitives. Request independent
  evaluation before adoption and do not tune on its labels.

Reproduce:
```sh
python experiments/partial-inverse-development/replay.py --output /tmp/partial-inverse.json
python experiments/partial-inverse-development/regression_replay.py --output /tmp/partial-inverse-regression.json
```

Each JSON records scores, executable candidate ASTs and IDs, rejected candidates,
budget and CPU/wall, row/data digests, and all paired outcomes. The 24/8 primary
cases contain 96 arm records; the older 36-case diagnostic adds 72 records.
81 adjacent isolated unit tests passed after code freeze (partial inverse,
bounded, birth, structure, growth search/library, backends).

Archived original JSON bytes are stored as deterministic gzip files. Decompressed SHA256:

- results.json: `45ce1d7edf68f5f1c3ff207530836b349f3922a04ea604f3cf043aea39eca789`
- regression-results.json: `d1deb9301c7ba802647c06c2f6b67501f9d724adbdb9436a7bf762ba2ec02301`

## Independent outcome and retirement

The subsequent independent 54-task, 162-arm comparison found no increase in
admissions (12/54 each), identical selected candidate identities to bounded
search on all 54 tasks, and additional auxiliary work. The experimental module
and its dedicated unit tests have therefore been retired from the active
research tree. The full implementation, tests, and source identity remain in
frozen remote commit `bbb8998a6b4db85d3a019a47c5ad908bab6f61b1` (tree
`994e09f1aa0d36b9aa97c5fad64a2d9b9cdb7f6a`). Use that checkout and the archived
replay scripts to reproduce the original experiments, not the current HEAD.
See `../partial-inverse-independent/README.md` for the independent evidence.
