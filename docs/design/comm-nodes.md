<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Communication nodes in Tactics

[Designs](README.md) · [Structure tree](../ir.md) · [Stages](../stages.md)

Status: sections 1 to 7 are built (`tactics/ir/comm.py`, `tactics/stages/lib_motion.py`, `tests/test_comm_*.py`),
as are `split-doall`, `split-blocking` and the per-rank-count `profile`. The distributed session, finalize and the
reference solutions wait for the bench ([bench-requests.md](bench-requests.md)).

## Goal

Tactics optimizes programs that communicate between MPI ranks. The agent moves compute around the communication and
never writes communication code. A move is legal only if the program stays correct at every rank count. Targets are
the ICON dynamical core and OMEN. The first milestone is `jacobi_2d` and `heat_3d` with halo exchanges.

Out of scope: rewriting a communication operation, GPU targets for communicating programs, and choosing the
distribution (the bench's manifest sets it).

## Design

### 1. Classes of communication rows

`tactics/ir/comm.py` classifies each DaCe communication node, and every rule reads the class:

- `QUERY` (rank, size): reads the communicator, moves like any library call.
- `START` (`Isend`, `Irecv`, nonblocking collectives): starts an operation and writes a request.
- `WAIT` (`Wait`, `Waitall`): completes the starts whose requests it reads.
- `BLOCKING` (`Send`, `Recv`, blocking collectives): starts and completes in one call.
- `FIXED` (`Barrier`, `CommSplit`, ...): never moves.

Canonicalization gives every row other than `QUERY` a state of its own, so its order is fixed.

### 2. Rows in the structure tree

A row prints `COMM` with the fields an agent needs: `request=` on a start, `completes=[labels]` on a wait, `to=`,
`from=`, `tag=` on point-to-point rows, `op=` on reductions.

```text
|- for0  t=0:TSTEPS
|  |- lib_comm0  COMM Isend [MPI]  reads=['A'] request=req  to=down tag=0
|  |- lib_comm1  COMM Irecv [MPI]  writes=['ghost_top'] request=req  from=up tag=0
|  |- state5  doalls=1  reads=['A'] writes=['B']
|  |- lib_comm2  COMM Waitall [MPI]  completes=[lib_comm0, lib_comm1]
|  `- state7  doalls=1  reads=['A', 'ghost_top'] writes=['B']
```

### 3. Legality of motion

`lib-before` and `lib-after` move a communication row under five rules. `lib-into` is refused.

- R1 order: starts and blocking rows never cross each other. Swapping them can deadlock or mismatch messages.
- R2 region: a row never leaves or enters a loop, branch or doall.
- R3 in flight: nothing touches a buffer between its start and its wait.
- R4 fixed: a `FIXED` row never moves.
- R5 view: a row on a view or aliasing array stays.

A wait may move later past any row while R3 holds. That is where overlap comes from.

### 4. Invariants, checked after every change

Any move, not only the ones naming a row, could change communication. After every kept change four invariants are
checked, and a change that breaks one is undone and refused with the reason:

- I1 skeleton: the loops, branches and row order around communication stay the same.
- I2 in flight: no block between a start and its wait touches the buffers in flight.
- I3 isolation: every row other than `QUERY` keeps its own state, outside every doall.
- I4 kernels: no kernel holds a communication row.

### 5. Scopes, kernels, and placement

A communication row is never a kernel or part of one. The default scopes cut at rows, `set_scope` refuses them,
`write_kernel` refuses a source that calls MPI, NCCL or RCCL, and a communicating program runs on the CPU.

### 6. Layouts of exchanged arrays

`relayout` is refused on an argument the bench distributes. Buffers of communication rows are packed by relayout's
own pass, so they need no refusal.

### 7. The session: ranks, timing, and the reference

The bench hands every rank a communicator. Timing and correctness run through the bench's distributed driver, which
owns MPI setup, scatter, gather and the comparison with the single-node reference. `profile` takes rank counts and
reports per count the slowest rank's time and its time inside MPI.

### 8. Finalize

The submission is built in the bench's distributed ABI with the bench's MPI flags. Waits for the bench.

### 9. Inputs

Programs come from DaCe's `mpi4py` frontend or from dace-fortran. Canonicalization must keep the skeleton: DaCe
extended marks communication nodes as ordered side effects, so loop parallelization, fusion and fission keep them
in place. The bench's references need DaCe forms that write exchanges as `Isend`, `Irecv`, `Waitall`.

### 10. Agent-facing text

No new packet or phase. A communicating session adds a prompt paragraph and a skill section on `COMM` rows.

### 11. What the first version does not do

It makes a communicating program safe to optimize. It does not overlap exchanges with compute.

### 12. Overlap of communication and compute

Overlap is motion, not a move: a start moves earlier and its wait later, with independent work between them. Pieces:

1. Effects by subset: a crossing with a communication row compares subsets, so an interior update does not conflict
   with a receive into the ghost rows of the same array.
2. `split-doall` cuts a doall's range, so the boundary rows that read ghost cells separate from the interior.
3. `split-blocking` turns a blocking row into a start and a wait in place.
4. Time inside communication: `profile` reports the slowest rank's time inside MPI at each rank count.
5. The default pipeline never splits or moves communication rows. Agents and reference solutions do.
6. Layout changes around an exchange (OMEN) reuse relayout's buffer packing.

## Done means

The communication tests pass in CI. The reference solutions for `jacobi_2d` and `heat_3d` are graded correct at every
rank count. A stub agent episode on `jacobi_2d` runs in the bench's plugin CI.

## Decisions

Owner: no move rewrites a communication operation; R1 is strict for every class; overlap is motion; the default
pipeline never moves communication; targets are ICON and OMEN.

Open: GPU targets for communicating programs (recommended after the CPU results), and how ICON and OMEN become bench
tasks.
