# PR #5996 (FlyDSL QSA layer): suggestions to slim it down

PR: https://github.com/ROCm/aiter/pull/5996

These notes are based on reading the PR branch and the repo's docs and skills. Nothing was run on a GPU. The test groupings and line targets below are rough estimates.

## 1. Where the 10,652 added lines are

| Area | Added lines | Share |
|---|---|---|
| Tests: `op_tests/test_flydsl_qsa.py` (new) plus `op_tests/test_topk_per_row.py` | 5,933 | 56% |
| New kernels: `kernels/qsa/sparse_gqa.py`, `kernels/qsa/indexer_select.py` | 2,513 | 24% |
| Host launcher, dispatch and `qsa_layer`: `aiter/ops/flydsl/qsa_paged.py` | 1,434 | 13% |
| Top-k kernel extension (`compact`, `finite_only`) and its wrapper | ~350 | 3% |
| Ahead-of-time prebuild jobs: `aiter/aot/flydsl/qsa_paged.py` | 242 | 2% |
| Public dispatch: `aiter/ops/qsa.py` | 135 | 1% |
| CI script, `__init__`s, small helpers | ~45 | <1% |

The kernels are about 1,900 lines of actual code once comments and docstrings are excluded, which is in line with other FlyDSL attention kernels. The test file is the outlier: it's larger than all the kernel and launcher code put together.

## 2. How the test file fits the repo's conventions

The repo's conventions for `op_tests/test_*.py`:

- `CONTRIBUTE.md`: "AITER tests are standalone Python scripts in the `op_tests/` directory."
- `.claude/skills/aiter-op-test/SKILL.md` sets the shape of every `op_tests/test_*.py`:
  - a `@benchmark` test function against a torch reference;
  - `run_perftest` plus `checkAllclose`;
  - one markdown summary table per test function;
  - argparse and a `get_gfx()` gate inside `main()`.
- `.github/instructions/aiter-ops-flydsl.instructions.md` makes that skill the standard for FlyDSL tests and tells reviewers to flag a second test suite.

CI runs `op_tests` files as scripts. Pytest-only cases therefore need a special case in `.github/scripts/aiter_test.sh`, which this PR adds. It's the only file I found that CI runs both ways: pytest first, then the script.

The `__main__` sweep in `test_flydsl_qsa.py` already follows the standard well: 6 `@benchmark` functions, `run_perftest`, `checkAllclose` and markdown tables. The extra bulk is the 61 pytest functions layered on top (about 3,480 of the 5,856 lines).

## 3. What the 61 pytest functions cover

| Group | Tests | Lines |
|---|---|---|
| Kernel edge cases (ties, invalid pages, masking, splits, plan cache) | 13 | 871 |
| Larger-than-4 GiB, strided and padded page layouts | 10 | 617 |
| Input validation, rejections, the "warns once" check | 8 | 551 |
| Arch spoofing, AOT target list, internals via `monkeypatch` | 7 | 405 |
| Caller-supplied workspaces, empty inputs | 5 | 364 |
| Plain "matches the oracle" checks, which the sweep already does | 11 | 343 |
| Graph capture | 2 | 180 |
| Tests of the reference implementation or the timing harness itself | 5 | 152 |

The rest of the file:

- about 1,200 lines of perf sweep and benchmark harness;
- about 400 lines of test helpers;
- about 330 lines of fp32 reference implementation;
- about 600 lines of docstrings, spread across the whole file.

## 4. Test suggestions

Rough target: about 2–2.5k lines, down from 5.9k. For comparison, `test_flydsl_qsa_sparse_prefill.py` is 990 lines for one kernel.

1. **Drop the pytest layer and the `aiter_test.sh` special case.** Keep the `__main__` sweep as the main test. Turn the edge cases worth keeping into a few plain `check_*` functions called from `main()`, or into extra sweep axes. This also removes the CI change and the CI-owner review that comes with it.
2. **Delete the plain oracle-match tests (343 lines).** The sweep already compares every row against the fp32 reference with `checkAllclose`.
3. **Delete the arch-spoofing, AOT and `monkeypatch` tests (405 lines)**, plus the self-tests of the reference implementation and timing harness (152 lines). They check the test setup or internals rather than the kernel. Examples:
   - `test_qsa_arch_allowlist`
   - `test_qsa_support_gates_reject_other_archs`
   - `test_qsa_aot_targets_follow_gpu_archs_without_a_device`
   - `test_paged_gqa_prefill_splits_follow_cu_count`
   - `test_wide_cold_rotation_reads_distinct_pages`
4. **Drop the custom wide-cache timing harness and the `wide` perf layout.** The harness is `_time`, `_cold_rotation_count` and `_wide_rotation_views`, about 150 lines; the layout is the `wide` value of `--cache-layout`. Keep one correctness case per kernel for caches past 4 GiB. Benchmarking that layout is a separate question from testing it. `--rotate` is also a timing-policy toggle, which the op-test skill lists as an anti-pattern: every flag should be a list the sweep iterates over.
5. **Cut the validation and rejection tests (551 lines) to the few that are part of the public contract.** Merge the many padded, strided and larger-than-4-GiB variants into one parametrized check per kernel, built on shared input builders.
6. **Trim the docstrings.** A one-line purpose per check is enough.
7. **Avoid importing private symbols** such as `_K`, `_run_compiled` and launcher internals. Go through the public entry points where possible.

## 5. Code suggestions

1. **`aiter/ops/qsa.py` turns FlyDSL on by default.** The PR description calls `qsa_layer` the opt-in. But this change also sends the existing public `qsa_select_paged_tokens` and `qsa_sparse_paged_gqa` calls to FlyDSL by default on gfx942 and gfx950. That's a behavior change for current users, and it sits under a different area owner. Either do it as a small follow-up PR that's easy to revert, or state it clearly in the description.
2. **Top-k `compact` and `finite_only` modes** in `topk_per_row_decode_persistent.py`: about 330 lines in a shared kernel, plus 77 test lines.
   - By the numbers in the PR description, compact mode saves about 8 µs (50 vs 58 µs) on one selector in one regime.
   - It's slower at M=608 (234 vs 220 µs).
   - It raises shared-memory use from 8 KB to 41 KB, and occupancy drops from 2 workgroups per CU to 1.
   - The diff also restructures the row-finishing code that existing `topk_select` callers use.

   Is compact mode worth keeping? If yes, consider a separate PR so the top-k owners review it on its own.
3. **The `qsa_k1_block_ids` and `qsa_k2` aliases** aren't on `main`, so there's nothing to keep compatible. Drop them.
4. **Dispatch paths in `qsa_paged.py`.** The indexer has roughly seven variants: one-row scorer, row scorer, the 4×4 row-head fold, three radix selectors, compact mode and score chunking. On top of that comes the D=128 support for the Gluon-parity shapes. Each path brings kernels, launcher logic and tests. Which ones does the Flash-Next production shape (24 query heads, head dim 256) actually need? Anything there only for coverage or parity could come in a follow-up.
5. **The PR description** is very long. A shorter version with the dispatch rules and one results table would make the review easier.

## 6. Splitting

We don't think the PR needs splitting into a stack. The two kernels are tied together through `qsa_layer`, and nearly all of the code falls under one area in `CONTACTS.md`:

- "FlyDSL — other attention", for `kernels/qsa*`: Zhiming Ding, with Felix Li as backup.
- "FlyDSL kernels (other)", for the rest of `aiter/ops/flydsl/` and `aiter/aot/flydsl/`: Felix Li.

The exceptions are small and owned by others:

- `.github/scripts/aiter_test.sh`: CI, Xin Huang. Goes away with suggestion 4.1.
- `aiter/ops/topk_select.py`: top-k, Zufa Yu. 3 lines.
- `aiter/ops/qsa.py`: not listed, so overall coordination, Zufa Yu.

The two pieces that would be cheap to pull out if we change our minds are the top-k kernel change and the default-on dispatch in `aiter/ops/qsa.py` (suggestions 5.1 and 5.2).