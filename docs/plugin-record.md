# The plugin record of an episode

[Overview](../README.md) · [Code map](README.md) · [Stages](stages.md)

Every finished episode leaves one record: what the agent called, what each call did, and why a refused call changed
nothing. The judge route logs every call and writes the record at every `finalize` into the episode's folder as
`plugin_records/tactics.json`, so each graded submission has the record up to that grade. Schema version 2:
`scripts/attribute_moves.py` and `scripts/run_statistics.py` also read version-1 records.

The shape:

```json
{
  "kernel": "jacobi_2d",
  "disabled_families": [],
  "reference": null,
  "calls": [
    {"index": 0, "tool": "apply_move", "kind": "doall-fusion", "family": null, "status": "illegal",
     "refusal": "dependence", "forced": false, "phase": "moves", "tokens": 41210}
  ],
  "journal": [["apply_move", {"kind": "doall-fusion", "labels": ["doall2", "doall4"]}]],
  "first_write_kernel": null,
  "final": {"kernels": 3}
}
```

| Field | Holds |
|---|---|
| `calls` | every call in the order it ran, without its arguments |
| `status` | the call's outcome: `applied`, `illegal` or `not-found` for a labeled call, a kernel outcome (`ok`, `unchecked`, `refused`, `build-failed`, `wrong`) for `write_kernel`, `ok` for a call that changes nothing, and `failed` for an error or arguments that do not validate |
| `refusal` | the class of a refusal, empty otherwise (next section) |
| `forced` | `true` for a move, or an `apply_moves` batch holding one, the agent forced past DaCe's legality check (`for-to-doall` with `force`) |
| `tokens` | the agent's cumulative tokens when it made the call; the bench sends them with every judge call |
| `family` | the move's [family](move-families.md), `null` for a call that is not a move |
| `disabled_families` | the families the run switched off ([move-families.md](move-families.md)) |
| `reference` | whether the `tactics_reference` column replayed a reference solution (`false`: the kernel has none, so it ran the default moves); `null` for every other column |
| `journal` | the changes that made the program, with their arguments; a written kernel's source as `sha256:<digest>` |
| `first_write_kernel` | the `index` of the first `write_kernel` call, or `null` |
| `final` | the number of kernels the finalized program has |

A record over the bench's size cap drops the calls with status `ok` and says `"truncated": true`. The journal is never
shortened. The no-LLM columns write the same record with no calls.

## Refusal classes

Every refused labeled call carries one class (`MoveResult.refusal`), set by the code that refuses.

| Class | The call was refused because |
|---|---|
| `unknown-label` | no row holds the label, or a change retired it |
| `wrong-row-kind` | the rows are not of the kinds, or not in the places, the move takes |
| `family-off` | the packet switched the move's family off |
| `dependence` | DaCe's legality check, or its dependence analysis, said no |
| `effects` | a crossed block touches what the row reads or writes |
| `communication` | a rule of communicating programs |
| `argument` | a tile size, cap, implementation, value, layout, or scope is wrong |
| `other` | nothing classed it |

An unclassed refusal warns, and the tests turn that warning into an error.

## The statistics

`scripts/run_statistics.py <results.db> --setup <prefix> --out stats.csv` reads the records through
`hpcagent_bench.stats.plugin_records` and writes one row per episode and kernel, from its newest record.

| Column | From |
|---|---|
| `calls`, `applied`, `refused`, `refused_<class>` | the calls' statuses and refusal classes |
| `refusal_rate` | `refused / (applied + refused)` |
| `build_failures`, `wrong_results` | `write_kernel` calls whose kernel did not build or was wrong |
| `forced`, `wrong_after_forced` | the forced moves, and the wrong kernels after the first of them |
| `tokens_before_write`, `tokens_after_write` | the tokens at the first `write_kernel`, and those spent after it up to the last call |
| `fresh_input_tokens`, `cached_input_tokens`, `output_tokens` | the bench's token columns of the episode |
