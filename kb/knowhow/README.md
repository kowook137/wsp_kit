# WSP know-how (cross-cutting lessons, not yet reviewed)

The per-failure KB lives in `kb/entries/` (approved) and `kb/pending/` (drafts waiting for human review).
This folder collects the lessons that are not one failure mode: how to diagnose, design and verify weight edits,
what failed and why, and the harness/setup pitfalls that corrupted results. Compiled on 2026-12-23 from the
project's notes, plans and reports; every item cites its source as `path:line`, relative to the parent project
folder (`wap_pih/`, `bpp_wsp/`, `nist_tb1/` are outside this repository).

| File | Track | Items |
|---|---|---|
| `pih_bpp.md` | peg-in-hole (MLP / ODE / ACT / image policies) and 3D bin packing | 113 |
| `nist_tb1.md` | NIST TB1 AssembleNIST and TB1-Seq (Korean) | 150 |

Status: **unreviewed**. Nothing here is part of `RECIPE*.md`; a lesson enters the recipe only after review.
Items tagged `[TB1-Seq-specific]` are answers to the TB1-Seq evaluation and must stay out of recipes, TASK.md and
the searchable KB until that evaluation is finished.

Repair agents do not see this folder: job workspaces get the recipe and `./tool kb`, which lists and searches
`kb/entries/` only.
