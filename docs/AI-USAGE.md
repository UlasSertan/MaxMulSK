# How MaxMulSK was built: AI usage

I started MaxMulSK to learn SIMD. Over time it became a research and implementation project
that I kept going because it interested me: how far an FP32 matrix multiply can be pushed on the
Apple M4. I used Claude Code for several tasks along the way.

My use of AI varied over the project. I have tried to document it below as transparently as I
can: what came from me and what came from Claude, so the code and the results can be read with
that in mind.

## 1. In short

| | ideas and design decisions | code |
|---|---|---|
| Prototype, NEON 8×12, v1, v2 | me | me |
| v3, v4 | me | me, on copies of the previous kernels |
| v5, v5.1 | me (which instructions: chosen by me from a list Claude researched) | me and Claude, on copies of the previous kernels |
| MaxMulSK Trio | me; several low-level feed mechanisms proposed by Claude | Claude, on copies of the earlier kernels |
| MaxMulSK Solo | me; the even N-block formula and the spreading accumulator by Claude | Claude, on a copy of v5.1 |
| Benchmarks and probes | what to measure, which libraries, which method: me | Claude |
| Literature | MpGEMM, Hello SME: me | further searches: Claude |
| Writing | explanations edited in my own words | factual parts drafted by Claude |

## 2. Kernels, generation by generation

Every kernel from v3 on starts from a copy of the most recent suitable kernel, and the change is
made on that copy. No kernel after v2 was written on an empty page, so "code by Claude" below
means Claude's changes on top of earlier code.

### Prototype to v4 (January to September 2026)

The prototype, the NEON 8×12 kernel and the SME generations v1 and v2 are written by me from
scratch. v3 and v4 are written by me on copies of the kernels before them, including the
refactors in v4. From July 2026 on I had Claude Code make the git commits for me, so some commits
of that period carry a `Co-Authored-By: Claude` line; the code in them is mine.

### v5 and v5.1 (27 to 29 September 2026)

- **From me:** the fused pack (B rows packed into the free slots of the A transpose), packing
  hoisted out of the compute loops and where each part is hoisted to, the fixed plan
  (Mc 64 / Nc 1024 / Kc 1024), and the compute-phase prefetch of the next pack's source. I asked
  for that prefetch on A, B and C; only A gained, so only A is in v5.1.
- **SME instructions:** I asked Claude to survey the SME / SME2 instructions we could use. From its
  list I chose the ST1W writeback straight from ZA and the SME2 multi-vector FADD that adds the old
  C into ZA. A few others I chose did not pay off and were dropped (our records from that time
were not kept the way they are now, so I could not recover which ones; the failures we do know of
are listed under "Ideas that did not work" in the README).
- **Code:** on a copy of v4. I specified the structure and where each part goes; Claude typed
  most of it.

### MaxMulSK Trio (October 2026)

- **From me:** the idea and the abstract design. The principles (no data path idle, every data
  path has one owner, the SME spends its cycles on compute only); the split itself, NEON cores
  moving the data into a region that the SME reads; moving the A transpose into the data movement;
  A first; the warm-up in which the SME packs the first pieces itself; the ring-size rule. The
  rings follow from that design.
- **Proposed by Claude and adopted after measurement:** non-temporal loads (`ldnp`) and a
  streaming prefetch hint for the B copy, 2-panel B units, packer threads waiting in WFE, the idle
  policy (WFE up to a time limit, then park) and the `Engine` interface, and one cache line per
  flag.
- **Code:** the concrete implementation is Claude's, on copies of the earlier MaxMulSK kernels.
  A large part of it, the packing code in particular, is taken from them; what to reuse was my
  decision.

### MaxMulSK Solo (November 2026)

- **From me:** a new compute engine whose packing lives inside the FMOPA stream; measuring first
  how much work the SME can hide between FMOPAs, and which instruction classes to measure, alone
  and mixed; packing both B and A inside the stream ("B only" and "mixed" were both built and
  measured); and splitting the short N-tail into blocks between 512 and 1024 columns, with 1024 as
  the standard and 512 as the lower bound.
- **From Claude:** the formula that became the balanced N blocks (the same block count as with
  1024, the panels split evenly), the Bresenham-style accumulator that spreads the packing pieces
  over the iterations, and the code, on a copy of v5.1.
- The two-stage zip transpose of A comes from one of the earlier experiments.

## 3. Measurement and benchmarks

Every benchmark request is mine: what to measure, which libraries take part, and by which method.
The benchmark and probe code is written by Claude.

| method | from |
|---|---|
| End-to-end timing: allocation, packing and writeback inside every timed call | me |
| Before the standard benchmark: three separate runs, median and spread | me |
| Shuffled order of the measured cells | me |
| Hot, cold and sustained benchmarks kept apart | me |
| Cold gate: every block starts at or below 40 °C; a relative gate is not the standard | me |
| Clock read after every segment; blocks with throttling repeated | me (thresholds from our data) |
| AC power, battery charged and not charging; thermal state logged during every run | me |
| Standard runs at night, machine untouched, background apps closed; background activity logged per block | me |
| Pairs of libraries in ABBA / BAAB blocks | me; the details inside the blocks by Claude |
| Twin control: the same library against itself in every shape | Claude |
| Cooling rule derived from the measured temperature curves | me and Claude |
| Segment length, minimum calls, repeat and resume rules | me |
| Wins / ties / losses at 5 % | me |
| Significance: within a paired run ~2 %, across runs ~5 %, from the twin data | me |
| Each comparison run once, its ratios reused | me |
| A representative 8-shape subset for quick runs | me |
| Shape sets: squares and LLM shapes, the DeepSeek-V3 and LLaMA shapes from MpGEMM, the decode / prefill / attention / ragged shapes | me |
| Raw micro-kernel peak from the slope of t(Kc) = a + b·Kc | me |
| Disassembly audit of every profiling probe | Claude |
| Predictions written down before experiments; blind ablations | me |
| FP64 reference check of every library before timing | added early by me, probably on an AI suggestion while I was learning |
| Indirect ratios through a common library (triangle check) | not recorded |
| Waking DRAM before a measurement | came from a problem in the results, not a proposal |
| Check the build's exit status, record source and binary hashes, never delete a measurement | my earlier working rules |

## 4. Literature

I found MpGEMM and "Hello SME!" myself. The further searches (MTGEMM-A, OpenBLAS's SME work,
KleidiAI, SMEAtten, KirbyMM and others) were run by Claude. The originality statements in the README
rest on both, and say so.

## 5. Writing

The factual parts of the README and the docs (tables, numbers, method notes) are drafted by
Claude and checked against the raw data. The explanatory parts I edited in my own words on top of
the drafts. This page was drafted by Claude from my notes and the project's records, and edited by
me.

## 6. Independence and seals

Each release seals the private research log behind it with a SHA-256 hash, so the dates of the
work can be checked later:

- Trio and v5.1 (6 October 2026): `maxmulsk-research-log-2026-10-06.tar.gz`, SHA-256
  `00f32740ac9afb66b9b3ef893f613e0a78192744f39675e3bacec8a07326a668`.
- Solo (29 December 2026): `maxmulsk-research-log-2026-12-29.tar.gz`, SHA-256
  `3b6ebe07c41f085e358a91e95e3f15ae149d35fb2196d6442c93f0509edb17d0`.
