# Move families: a switch, and attribution by replay

[Overview](../README.md) · [Code map](README.md) · [Plugin record](plugin-record.md)

A family is a fixed set of move kinds. A run can switch families off, and a finished run's speedup is attributed to
its families by replaying its journal. The table is `tactics/stages/families.py`, and [moves.md](moves.md) is
generated from it.

| Family | Move kinds |
|---|---|
| `fusion` | `for-fusion`, `doall-fusion`, `snapshot-reads` |
| `fission` | `for-fission`, `doall-fission`, `subgraph-fission`, `split-doall` |
| `interchange` | `interchange-doall-doall`, `interchange-doall-for`, `interchange-for-doall` |
| `shape` | `flatten-doalls`, `unflatten-doall`, `doall-to-for`, `for-to-doall` |
| `tiling` | `tile-doall`, `tile-for`, `untile-doall`, `untile-for` |
| `hoisting` | `hoist-invariant-code`, `sink-invariant-code`, `hoist-invariant-guard`, `sink-invariant-guard`, `drop-implied-guard` |
| `specialize` | `propagate-config`, `specialize-symbol`, `compress-indices`, `compress-indices-assumed`, `unroll-for`, `unroll-doall` |
| `library` | `lib-before`, `lib-after`, `lib-into`, `split-blocking`, `inline-library`, `set-library-implementation` |
| `layout` | `relayout`, `lift-transient`, `privatize-transient`, `set-lifetime` |
| `precision` | `set-fp-mode`, `change-precision` |
| `vectorize` | `vectorize-doall` |
| `schedule` | `set-schedule-cpu`, `set-schedule-gpu`, `stage-loads-shared`, `copy-to-tma`, `set-pipeline-depth`, `persistent-kernel` |
| `wavefront` | `skew-wavefront` |
| `authored` | the requested-move catalogue (`tactics/stages/authored.py`): kinds known only once a session loads it |

`rollback` and the `run-on-*` placements belong to no family and are never switched off. A new move kind joins a family in the same change.

## The switch

A packet sets `TACTICS_DISABLED_FAMILIES` in its `env` (`all` for every family). The judge receives it with every
call and fixes it at the episode's first call. A disabled kind is not listed, and applying it is refused with class
`family-off`. The default moves skip a disabled family's part.

## Attribution by replay

```text
python scripts/attribute_moves.py --journal journal.jsonl --kernel K --preset S --out attribution.json
python scripts/attribute_moves.py --db results.db --setup S --episode E --kernel K --preset S --out attribution.json
```

The script replays the journal one call at a time and measures after each. The per-family table sums the log of each
call's speedup ratio: the family's share of the run's speedup, in the order the agent worked. A ratio inside the
measurement spread counts as 1. Journals with renamed kinds replay under today's names. The replay stops at the first
`write_kernel`, since the record keeps kernel sources as hashes.
