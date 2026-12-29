# MaxMulSK

An FP32 GEMM library for Apple M4, written against Arm SME/SME2.

I started MaxMulSK to learn SIMD, and it grew into the project I keep coming back
to: how far can an FP32 matrix multiply be pushed on the M4?

It is the whole GEMM, not only a micro-kernel. You pass three pointers and three
sizes. MaxMulSK packs A and B into the layouts the kernel wants, blocks the work
over M, K and N for the caches, runs the outer products in ZA and writes ZA back
to C. v5.1 takes any shape; Trio and Solo take full tiles for now. Every number
below is end to end, with all of that inside the timed call.

![C++20](https://img.shields.io/badge/C%2B%2B-20-blue) ![Arm SME2](https://img.shields.io/badge/ISA-Arm%20SME%2FSME2-lightgrey) ![License](https://img.shields.io/badge/license-Apache--2.0-green) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23210170.svg)](https://doi.org/10.5281/zenodo.23210170)

## Results

- **~2.0 TFLOP/s** in the raw SME micro-kernel. That is 2008 to 2010 GFLOP/s of
  pure compute, isolated by fitting `t(Kc) = a + b·Kc` and reading the slope.
- **End to end means end to end.** Allocation, packing, blocking and writeback
  are inside every timed call, for every library.

### 30 November 2026: warm benchmark with MaxMulSK Solo, single thread

- **MaxMulSK Solo** (single thread, new) on the same 35 shapes; geometric mean of
  paired ratios:
  - **1.45× Apple Accelerate (1 thread).** Ahead by more than 5% on 33 shapes,
    never behind.
  - **1.25× MTGEMM-A (1 thread)**, an independent SME GEMM for the M4 that
    reproduces MpGEMM (see [References](#references)). Ahead by more than 5% on
    33 shapes, behind on one: 256³ (0.947×).
  - **1.21× MaxMulSK v5.1**, from the same session's medians (not paired).
  - MaxMulSK Trio, with three threads, is only 1.10× Solo, and within 5% of it
    on 17 of the 35 shapes. Trio's large leads remain on the shapes with M = 64.
  - Up to 1916 GFLOP/s (95% of the 2010 GFLOP/s ceiling) at 4096×2112×7168.
- How Solo works: [MaxMulSK Solo](#maxmulsk-solo).

> **A warm benchmark, next to the cold one.** The 3 October session below is the
> cold standard: every block started at or below 40 °C. This session ran warmer:
> on AC power while the battery was charging, with blocks starting at
> 34.9–41.8 °C. Together they show the kernels under two conditions. Ratios are
> paired inside each session, so they hold; absolute GFLOP/s from the two
> sessions are not directly comparable. MpGEMM was part of the cold session,
> MTGEMM-A of this one.

<sub>Same method as the 3 October session below: pairs of libraries in ABBA /
BAAB blocks, three blocks per shape, the ratio paired within the block, the clock
read after every segment, an FP64 check of every library before timing. 704 of
704 blocks valid (26 repeated). A v5.1-vs-v5.1 block per shape stayed within
0.990–1.016, except at 128×512×8192 (0.954). Pairs in this session: Solo vs
Accelerate (1 thread), Solo vs MTGEMM-A, Trio vs Solo, Trio vs Accelerate
(multi-threaded), Trio vs MTGEMM-A (multi-threaded). MTGEMM-A built from commit
`55c236c`.</sub>

<img src="docs/img/solo_square.svg" width="100%" alt="Square GEMM, 30 November: MaxMulSK Solo vs v5.1, MTGEMM-A and Accelerate, single thread, with Trio for reference">

<img src="docs/img/solo_llm.svg" width="100%" alt="LLM-shaped GEMM, 30 November: MaxMulSK Solo vs v5.1, MTGEMM-A and Accelerate">

<img src="docs/img/solo_deepseek_m64.svg" width="100%" alt="DeepSeek-V3 shapes, M = 64, 30 November: MaxMulSK Solo vs v5.1, MTGEMM-A and Accelerate">

<img src="docs/img/solo_deepseek_m128.svg" width="100%" alt="DeepSeek-V3 shapes, M = 128, 30 November: MaxMulSK Solo vs v5.1, MTGEMM-A and Accelerate">

<img src="docs/img/solo_deepseek_m4096.svg" width="100%" alt="DeepSeek-V3 shapes, M = 4096, 30 November: MaxMulSK Solo vs v5.1, MTGEMM-A and Accelerate">

<img src="docs/img/solo_llama.svg" width="100%" alt="LLaMA shapes, 30 November: MaxMulSK Solo vs v5.1, MTGEMM-A and Accelerate">

<sub>v5.1 ran only as the twin pair in this session, so its points come from one block per shape.</sub>

<details>
<summary>30 November table (GFLOP/s; best single-thread result per shape in bold)</summary>

<br>

| | Shape (M×N×K) | MaxMulSK Solo | MaxMulSK v5.1 | MTGEMM-A | Accelerate (1 thread) | MaxMulSK Trio | Solo vs Accelerate (1 thread) | Solo vs MTGEMM-A |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| square | 256×256×256 | 1605 | 1613 | **1686** | 1629 | 1598 | 1.02× | 0.947× |
|  | 512×512×512 | **1819** | 1753 | 1771 | 1758 | 1804 | 1.03× | 1.02× |
|  | 1024×1024×1024 | **1903** | 1837 | 1735 | 1659 | 1911 | **1.15×** | **1.09×** |
|  | 2048×2048×2048 | **1846** | 1788 | 1576 | 1630 | 1876 | **1.13×** | **1.17×** |
|  | 4096×4096×4096 | **1870** | 1776 | 1634 | 1610 | 1872 | **1.16×** | **1.15×** |
| llm | 64×512×8192 | **1512** | 1056 | 1026 | 921 | 1716 | **1.64×** | **1.47×** |
|  | 64×512×16384 | **1553** | 984 | 993 | 845 | 1748 | **1.83×** | **1.56×** |
|  | 64×512×32768 | **1561** | 974 | 962 | 826 | 1750 | **1.89×** | **1.63×** |
|  | 128×512×8192 | **1714** | 1287 | 1269 | 1155 | 1814 | **1.48×** | **1.35×** |
|  | 128×512×16384 | **1758** | 1245 | 1239 | 1111 | 1812 | **1.59×** | **1.42×** |
|  | 128×512×32768 | **1804** | 1261 | 1268 | 1132 | 1790 | **1.60×** | **1.42×** |
| deepseek | 64×2112×7168 | **1500** | 988 | 1146 | 1007 | 1776 | **1.49×** | **1.30×** |
|  | 64×24576×1536 | **1192** | 884 | 882 | 593 | 1584 | **2.00×** | **1.35×** |
|  | 64×32768×512 | **1550** | 985 | 882 | 612 | 1473 | **2.54×** | **1.75×** |
|  | 64×7168×16384 | **1126** | 918 | 942 | 628 | 1803 | **1.80×** | **1.20×** |
|  | 64×4096×7168 | **1198** | 903 | 991 | 596 | 1721 | **2.01×** | **1.21×** |
|  | 64×7168×2048 | **1088** | 926 | 938 | 647 | 1759 | **1.68×** | **1.16×** |
|  | 128×2112×7168 | **1697** | 1266 | 1371 | 1259 | 1842 | **1.35×** | **1.24×** |
|  | 128×24576×1536 | **1644** | 1234 | 1198 | 894 | 1747 | **1.84×** | **1.37×** |
|  | 128×32768×512 | **1726** | 1291 | 1160 | 870 | 1718 | **1.98×** | **1.49×** |
|  | 128×7168×16384 | **1591** | 1231 | 1252 | 855 | 1841 | **1.86×** | **1.27×** |
|  | 128×4096×7168 | **1608** | 1239 | 1283 | 885 | 1809 | **1.82×** | **1.25×** |
|  | 128×7168×2048 | **1488** | 1235 | 1230 | 941 | 1827 | **1.58×** | **1.21×** |
|  | 4096×2112×7168 | **1916** | 1751 | 1685 | 1570 | 1870 | **1.22×** | **1.14×** |
|  | 4096×24576×1536 | **1828** | 1783 | 1536 | 1628 | 1864 | **1.13×** | **1.20×** |
|  | 4096×32768×512 | **1825** | 1817 | 1562 | 1545 | 1872 | **1.18×** | **1.16×** |
|  | 4096×7168×16384 | **1834** | 1717 | 1641 | 1513 | 1850 | **1.21×** | **1.12×** |
|  | 4096×4096×7168 | **1853** | 1774 | 1559 | 1516 | 1861 | **1.22×** | **1.19×** |
|  | 4096×7168×2048 | **1859** | 1795 | 1590 | 1667 | 1885 | **1.11×** | **1.18×** |
| llama | 4096×256×4096 | **1698** | 1473 | 1372 | 1375 | 1832 | **1.24×** | **1.24×** |
|  | 11008×256×4096 | **1699** | 1485 | 1368 | 1379 | 1847 | **1.23×** | **1.24×** |
|  | 4096×256×11008 | **1780** | 1573 | 1498 | 1408 | 1851 | **1.26×** | **1.19×** |
|  | 5120×256×5120 | **1691** | 1553 | 1495 | 1387 | 1846 | **1.22×** | **1.13×** |
|  | 13824×256×5120 | **1690** | 1538 | 1494 | 1393 | 1856 | **1.21×** | **1.13×** |
|  | 5120×256×13824 | **1763** | 1548 | 1492 | 1394 | 1840 | **1.26×** | **1.18×** |

</details>

### 3 October 2026: standard cold benchmark, single- and multi-threaded

- **MaxMulSK Trio** (multi-threaded) against every FP32 GEMM tested on
  Apple M4, single- and multi-threaded (35 shapes: squares, LLM-shaped,
  DeepSeek-V3 and LLaMA; geometric mean of paired ratios):
  - **1.37× Apple Accelerate (multi-threaded).** Ahead by more than 5% on 25
    shapes, behind on 2: DeepSeek-V3 4096×24576×1536 (0.93×) and 4096×7168×2048
    (0.95×).
  - **1.32× MpGEMM (multi-threaded).** Ahead by more than 5% on 34 shapes, never
    behind.
  - **1.56× Accelerate (1 thread), 1.41× MpGEMM (1 thread), 1.31× MaxMulSK
    v5.1.** Never behind any of them.
  - At or above 85% of the SME's 2010 GFLOP/s ceiling on 33 of 35 shapes, up to
    1912 GFLOP/s (1024³, 95%).
  - The largest leads are on inference-shaped GEMMs with a narrow M: 1.5× to 2.5×
    Accelerate (multi-threaded) on the DeepSeek-V3 shapes with M = 64.
- **MaxMulSK v5.1 (single thread)**: 1.19× Accelerate (1 thread), 1.08× MpGEMM
  (1 thread), 1.05× Accelerate (multi-threaded) and 1.02× MpGEMM
  (multi-threaded).

> **These are cold measurements.** Every measured block started with the CPU at
> or below 40 °C. The cold test aims to measure each kernel's maximum potential
> under suitable conditions. In realistic use kernels run back to back, the
> machine heats up, and the differences between libraries change; we are
> preparing a sustained (hot) benchmark for that case.

> **The code of MaxMulSK Trio (`sme/trio/`) and v5.1 (`sme/v5/`) is published with
> this release; a detailed write-up follows.** See
> [MaxMulSK Trio and v5.1](#maxmulsk-trio-and-v51).

<img src="docs/img/bench9_square.svg" width="100%" alt="Square GEMM, cold: MaxMulSK Trio and v5.1 vs MpGEMM and Accelerate, single and multi-threaded">

<img src="docs/img/bench9_llm.svg" width="100%" alt="LLM-shaped GEMM, cold: MaxMulSK vs MpGEMM and Accelerate">

<img src="docs/img/bench9_deepseek_m64.svg" width="100%" alt="DeepSeek-V3 shapes, M = 64, cold: MaxMulSK vs MpGEMM and Accelerate">

<img src="docs/img/bench9_deepseek_m128.svg" width="100%" alt="DeepSeek-V3 shapes, M = 128, cold: MaxMulSK vs MpGEMM and Accelerate">

<img src="docs/img/bench9_deepseek_m4096.svg" width="100%" alt="DeepSeek-V3 shapes, M = 4096, cold: MaxMulSK vs MpGEMM and Accelerate">

<img src="docs/img/bench9_llama.svg" width="100%" alt="LLaMA shapes, cold: MaxMulSK vs MpGEMM and Accelerate">

<sub>Apple M4 (MacBook Air 13", fanless), macOS 26.6.2, AC power with the battery
charged and not charging, FP32, row-major C = A·B. One overnight session on 3
October 2026 (230 minutes). Libraries are compared in pairs: nine pairs, each run
in three blocks per shape, a block being A B B A or B A A B segments of at least
0.4 s of back-to-back calls; the ratio is paired within the block. A block starts
only when the CPU is at or below 40 °C, and is repeated if the chip's clock,
read after every segment, shows throttling. 980 of 980 blocks were valid. Every
library was checked against an FP64 reference before timing; a v5.1-vs-v5.1
block per shape stayed within 0.995–1.015, and indirect ratios through v5.1
agree with the direct ones (median deviation 0.0%). Chart points are the median
over a library's valid segments. Accelerate is pinned to one thread with
`BLASSetThreading` or left at its default threading; MpGEMM is `row_sgemm` (one
thread) or `dispatch_row_sgemm` (multi-threaded). OpenBLAS was not part of this
session. The DeepSeek-V3 and LLaMA shapes come from the MpGEMM paper's benchmark;
the squares and the LLM-shaped (N = 512) shapes are this project's own (see
[References](#references)). The y axes start near the data, not at zero, as
stated on each chart.</sub>

<details>
<summary>3 October table (GFLOP/s, cold; best per shape in bold)</summary>

<br>

| | Shape (M×N×K) | MaxMulSK Trio | MaxMulSK v5.1 (1 thread) | Accelerate (multi-thread) | Accelerate (1 thread) | MpGEMM (multi-thread) | MpGEMM (1 thread) |
|---|---|---:|---:|---:|---:|---:|---:|
| square | 256×256×256 | 1598 | **1621** | 1605 | 1605 | 1575 | 1575 |
|  | 512×512×512 | **1808** | 1758 | 1765 | 1765 | 1710 | 1786 |
|  | 1024×1024×1024 | **1910** | 1855 | 1895 | 1674 | 1469 | 1888 |
|  | 2048×2048×2048 | 1871 | 1809 | **1896** | 1666 | 1540 | 1547 |
|  | 4096×4096×4096 | **1870** | 1793 | 1862 | 1595 | 1471 | 1543 |
| llm | 64×512×8192 | **1736** | 1055 | 936 | 949 | 1098 | 1043 |
|  | 64×512×16384 | **1740** | 983 | 846 | 851 | 1046 | 903 |
|  | 64×512×32768 | **1715** | 983 | 952 | 853 | 1041 | 906 |
|  | 128×512×8192 | **1816** | 1293 | 1181 | 1185 | 1345 | 1248 |
|  | 128×512×16384 | **1811** | 1244 | 1263 | 1134 | 1304 | 1189 |
|  | 128×512×32768 | **1791** | 1251 | 1276 | 1130 | 1304 | 1190 |
| deepseek | 64×2112×7168 | **1788** | 992 | 1157 | 1010 | 1215 | 1076 |
|  | 64×24576×1536 | **1608** | 937 | 702 | 599 | 1124 | 852 |
|  | 64×32768×512 | **1465** | 978 | 713 | 612 | 1129 | 873 |
|  | 64×7168×16384 | **1818** | 934 | 740 | 635 | 1275 | 869 |
|  | 64×4096×7168 | **1713** | 945 | 695 | 596 | 1121 | 957 |
|  | 64×7168×2048 | **1678** | 946 | 762 | 652 | 1116 | 895 |
|  | 128×2112×7168 | **1834** | 1284 | 1488 | 1305 | 1437 | 1365 |
|  | 128×24576×1536 | **1747** | 1233 | 1040 | 895 | 1340 | 1109 |
|  | 128×32768×512 | **1709** | 1285 | 1015 | 867 | 1373 | 1160 |
|  | 128×7168×16384 | **1843** | 1229 | 991 | 840 | 1502 | 1113 |
|  | 128×4096×7168 | **1812** | 1242 | 1038 | 890 | 1389 | 1241 |
|  | 128×7168×2048 | **1786** | 1248 | 1122 | 958 | 1352 | 1165 |
|  | 4096×2112×7168 | **1878** | 1776 | 1863 | 1587 | 1448 | 1567 |
|  | 4096×24576×1536 | 1855 | 1814 | **1991** | 1680 | 1510 | 1477 |
|  | 4096×32768×512 | 1871 | 1825 | **1891** | 1601 | 1664 | 1580 |
|  | 4096×7168×16384 | **1860** | 1759 | 1750 | 1491 | 1428 | 1437 |
|  | 4096×4096×7168 | **1864** | 1798 | 1799 | 1535 | 1455 | 1559 |
|  | 4096×7168×2048 | 1881 | 1823 | **1989** | 1729 | 1552 | 1533 |
| llama | 4096×256×4096 | **1822** | 1537 | 1632 | 1391 | 1352 | 1452 |
|  | 11008×256×4096 | **1845** | 1507 | 1642 | 1396 | 1370 | 1458 |
|  | 4096×256×11008 | **1845** | 1577 | 1648 | 1405 | 1380 | 1474 |
|  | 5120×256×5120 | **1845** | 1562 | 1628 | 1388 | 1356 | 1469 |
|  | 13824×256×5120 | **1855** | 1553 | 1633 | 1393 | 1387 | 1470 |
|  | 5120×256×13824 | **1836** | 1561 | 1640 | 1394 | 1400 | 1464 |

</details>

<details>
<summary><b>29 September 2026</b>: v5.1 vs MpGEMM, Accelerate and OpenBLAS, single thread (the previous headline)</summary>

<br>

- **v5.1, the current development kernel, against every FP32 GEMM tested on
  Apple M4** (single thread, 35 shapes: squares, LLM-shaped, DeepSeek-V3 and
  LLaMA; geometric mean of paired ratios, 29 September 2026):
  - **1.86× tuned OpenBLAS.** Ahead on 33 of 35 shapes, tied on the other two
    (256³ and 512³).
  - **1.16× Apple Accelerate.** Ahead by more than 5% on 29 shapes, behind on
    256³ (0.74×).
  - **1.06× MpGEMM.** Ahead by more than 5% on 27 shapes, behind on 4: 256³
    (0.82×), 512³ (0.94×) and two DeepSeek-V3 shapes with M = 64 (0.94×).
  - **1.16× the published v4c path**, and never behind it.
- **Small calls depend on what ran just before them.** A 256³ call is short
  enough that the chip's matrix unit is still speeding up when it ends, so its
  time changes with the work that preceded it. The charts show the small squares
  both in back-to-back calls and in a mixed call order (see below); the exact
  mechanism is not fully resolved yet.
> **v5.1 is in development and its code is not in this repository yet.** The
> numbers above are measured, but the published kernels are v3
> (`sme/v3/`) and v4c (`sme/v4/`). v5.1 is bit-identical to v4 in its output;
> what changed is how it packs, how it prefetches and how it writes C. It will be
> documented here when its code is published.

<img src="docs/img/grand2_square.svg" width="100%" alt="Square GEMM, back-to-back calls: MaxMulSK v5.1 vs MpGEMM, Accelerate and OpenBLAS">

<img src="docs/img/grand2_small_mixed.svg" width="100%" alt="Small squares in a mixed call order: MaxMulSK v5.1 vs MpGEMM, Accelerate and OpenBLAS">

<sub>**Why two square charts.** The small squares are short calls (about 20 µs
at 256³). How fast such a call runs depends on what ran right before it, so a
benchmark that repeats the same call back to back and one that mixes libraries
give different rankings. The first chart is the usual back-to-back measurement.
The second runs the small squares in a mixed order: every call follows a
different library, in an order shuffled for each round. The light blue line is
v5.1 back to back, for comparison. In the mixed order v5.1 is at 0.89×, 0.96×
and 1.01× of MpGEMM for 256³, 512³ and 1024³ (0.82×, 0.94×, 1.00× back to back);
Accelerate loses most of its lead at 256³ (19 µs back to back, 23 µs mixed).
We have narrowed the cause down to the matrix unit's speed changing with recent
activity, but not fully explained it.</sub>

<img src="docs/img/grand2_llm.svg" width="100%" alt="LLM-shaped GEMM: MaxMulSK v5.1 vs MpGEMM, Accelerate and OpenBLAS">

<img src="docs/img/grand2_deepseek_m64.svg" width="100%" alt="DeepSeek-V3 shapes, M = 64: MaxMulSK v5.1 vs MpGEMM, Accelerate and OpenBLAS">

<img src="docs/img/grand2_deepseek_m128.svg" width="100%" alt="DeepSeek-V3 shapes, M = 128: MaxMulSK v5.1 vs MpGEMM, Accelerate and OpenBLAS">

<img src="docs/img/grand2_deepseek_m4096.svg" width="100%" alt="DeepSeek-V3 shapes, M = 4096: MaxMulSK v5.1 vs MpGEMM, Accelerate and OpenBLAS">

<img src="docs/img/grand2_llama.svg" width="100%" alt="LLaMA shapes: MaxMulSK v5.1 vs MpGEMM, Accelerate and OpenBLAS">

<sub>Apple M4, macOS 26.6.2, AC power, single thread, FP32, row-major C = A·B.
One session on 29 September 2026, two runs in separate processes; each chart
point is the mean of the two runs' medians. All seven participants (v5.1, v5,
v4c, v3, MpGEMM, OpenBLAS, Accelerate) ran in the same rounds with the call
order rotated, and every ratio quoted above is paired within a round. Before
timing, every shape was checked: v5 and v5.1 bit-identical to v4 with the same
plan, and every library within tolerance of an FP64 reference. Accelerate was
pinned to one thread with `BLASSetThreading`; OpenBLAS is the build that reaches
its own SME kernels (`OPENBLAS_DIRECT_LIMIT=1792`, one thread). The y axes
start near the data, not at zero, as stated on each chart.</sub>

</details>

<details>
<summary><b>Earlier sessions</b>: 9 September (v3 vs Accelerate and OpenBLAS), 13 September (v4c vs Accelerate) and 27 September (v5 vs MpGEMM, Accelerate and OpenBLAS)</summary>

<br>

On 27 September v5, the kernel before v5.1, measured 1.76× tuned OpenBLAS,
1.12× Apple Accelerate and 1.01× MpGEMM over the same 35 shapes (behind MpGEMM
on 256³, two DeepSeek-V3 shapes with N = 2112 and the two long-K LLaMA shapes).
That session ran on a warm machine: absolute GFLOP/s came out 5 to 10% below
other sessions for every library alike.

<img src="docs/img/grand_square.svg" width="100%" alt="Square GEMM: MaxMulSK v5 vs MpGEMM, Accelerate and OpenBLAS, 27 September 2026">

<img src="docs/img/grand_llm.svg" width="100%" alt="LLM-shaped GEMM: MaxMulSK v5 vs MpGEMM, Accelerate and OpenBLAS, 27 September 2026">

<img src="docs/img/grand_deepseek_m64.svg" width="100%" alt="DeepSeek-V3 shapes, M = 64: MaxMulSK v5 vs MpGEMM, Accelerate and OpenBLAS, 27 September 2026">

<img src="docs/img/grand_deepseek_m128.svg" width="100%" alt="DeepSeek-V3 shapes, M = 128: MaxMulSK v5 vs MpGEMM, Accelerate and OpenBLAS, 27 September 2026">

<img src="docs/img/grand_deepseek_m4096.svg" width="100%" alt="DeepSeek-V3 shapes, M = 4096: MaxMulSK v5 vs MpGEMM, Accelerate and OpenBLAS, 27 September 2026">

<img src="docs/img/grand_llama.svg" width="100%" alt="LLaMA shapes: MaxMulSK v5 vs MpGEMM, Accelerate and OpenBLAS, 27 September 2026">

In the 9 September session the published v3 path reached **1.40 to 1.77
TFLOP/s** end to end on squares from 256³ to 4096³, was faster than tuned
OpenBLAS on every workload tested (1.01× to 1.31× on squares, 1.36× to 2.23× on
LLM shapes), and sat in the same band as Accelerate: ahead at 1024³ and 4096³ by
1.05× and 1.02×, behind by 5 to 17% elsewhere.

<img src="docs/img/headline_square.svg" width="100%" alt="Square GEMM: MaxMulSK vs Apple Accelerate vs tuned OpenBLAS">

<img src="docs/img/headline_llm.svg" width="100%" alt="LLM-shaped GEMM: MaxMulSK vs Apple Accelerate vs tuned OpenBLAS">

<sub>Apple M4, single thread, FP32. Median of three runs with cooldowns between
them; the spread between runs was 0.1 to 2.1%. Both charts crop the y axis to
the data, at 1200 for squares and 400 for the LLM shapes, because starting at
zero squeezes everything into an unreadable band. They use points rather than
bars on purpose. A point shows its value by position, so cropping the axis is
fine. A bar shows its value by length, so cropping it would exaggerate every
difference. Every marker is labelled with its number. Raw data is in
[bench/results/2026-09-09/](bench/results/2026-09-09/).</sub>

<img src="docs/img/v4c_square.svg" width="100%" alt="Square GEMM: MaxMulSK v4c path vs Apple Accelerate, 13 September 2026">

<img src="docs/img/v4c_llm.svg" width="100%" alt="LLM-shaped GEMM: MaxMulSK v4c path vs Apple Accelerate, 13 September 2026">

<img src="docs/img/v4c_deepseek_m64.svg" width="100%" alt="DeepSeek-V3 GEMM shapes, M=64: MaxMulSK v4c path vs Apple Accelerate">

<img src="docs/img/v4c_deepseek_m128.svg" width="100%" alt="DeepSeek-V3 GEMM shapes, M=128: MaxMulSK v4c path vs Apple Accelerate">

<sub>The newer v4c path (`sme/v4/`) against Apple Accelerate on 13 September
2026: one session, same binary, call order rotated, median of 5 runs, AC power.
OpenBLAS was not part of that session. The DeepSeek-V3 shapes are the MpGEMM
paper's table; the 6 LLaMA shapes from the same run (N = 256) are not charted
here: v4c is behind Accelerate on them by 3 to 5%. Raw data:
[bench/results/2026-09-13/v4c3.csv](bench/results/2026-09-13/v4c3.csv).</sub>

</details>

---

> Hey, it's Ulaş. If you're wondering why this project exists in the first place
> when Accelerate and OpenBLAS already do, the answer is pretty simple: I like
> building things myself, I like using my own code, and I genuinely enjoy
> optimization work. So this project is a direct result of those reasons.
>
> It turned out much better than I expected. If you're looking for an
> open source FP32 GEMM library for Apple M4 and just want to call a fast matrix
> multiplication routine, I honestly believe MaxMulSK is now one of the best
> options out there.

---

## MaxMulSK Solo

**MaxMulSK Solo** is a single-thread kernel that computes and packs on the same core. The
packing of the next block runs inside the FMOPA stream of the current block, in the
instruction slots the SME leaves free.

- v5.1 packs every block serially, between compute blocks. On the shapes with M = 64 that
  serial pack took about half of each call.
- Solo moves it into the stream. One iteration of the micro-kernel's K loop is 16 FMOPAs.
  Next to them it may carry one piece of the next B block (two prefetches, one 4-vector load,
  one 4-vector store) and one unit of the next A block's transpose (four loads, one 4-way zip,
  one 4-vector store).
- A Bresenham-style accumulator spreads the pieces evenly over the iterations of the block.
  Whatever is left at the end is finished serially.
- N blocks are balanced: the panels are split evenly over the plan's block count, so a short
  tail block never has to carry the packing of a full one.
- Same micro-kernel, packed layouts, plan and writeback as v5.1, so the result is
  bit-identical to v5.1.
- Intrinsics and ACLE, with `prfm` prefetch hints as one-line inline asm, as in v5.1.
- Shapes: M % 16 == 0, N % 64 == 0, K % 64 == 0. For anything else `run_multiplication`
  returns `Support::Unsupported` and you can call v5.1, which takes any shape. Edge support
  for Solo is the next step.
- 30 November benchmark (35 shapes): 1.45× Accelerate (1 thread), 1.25× MTGEMM-A, 1.21× v5.1.

**What fits between FMOPAs.** Before designing Solo I measured how much other work the M4's
SME can hide between FMOPAs: kperf cycle counters, a block of 16 FMOPAs in v5.1's
micro-kernel pattern, one instruction class at a time and then in mixes. Hidden per 16 FMOPAs
(extra cost at most 1%):

| Work inserted between 16 FMOPAs | Hidden |
|---|---|
| scalar integer instructions | 32 |
| 4-vector loads (`ld1w` ×4) from L2 | 8 |
| copy pairs (one 4-vector load + one 4-vector store, L2 to L2) | 1; 2 once the SME has streamed about 64 MiB of stores |
| prefetch lines to DRAM data | 2 |
| Z-register moves | 8 |
| 4-way zips | 2 |
| reads of an accumulating ZA tile (MOVA) | 0; a single one costs 4 cycles (25%) |

Solo's work per iteration, one B piece and one A unit, is sized to this table: two stores,
five loads, two prefetch lines and one zip per 16 FMOPAs. These are measurements on one
MacBook Air M4; other chips will differ.

**How Solo was designed.** In November 2026 I decided that the next step needed a new compute
engine rather than a faster serial pack, and that its packing had to live inside the FMOPA
stream. Before designing it I asked for a profile of the SME: how many loads, stores,
prefetches, zips and moves fit between FMOPAs, one by one and mixed. The table above came out
of that profile, and I chose to pack both B and A inside the stream. The balanced N blocks
came from a profiling probe of the first version, which showed the short N-tail block could not
carry the next full block.

**Independence.** Designed and developed independently in November 2026. The research log
behind it is sealed with a SHA-256 hash in this release
(`maxmulsk-research-log-2026-12-29.tar.gz`, SHA-256
`3b6ebe07c41f085e358a91e95e3f15ae149d35fb2196d6442c93f0509edb17d0`). The closest
published work we know of is SMEAtten (Euro-Par 2026), which interleaves SVE vector work
(softmax) and prefetches with FMOPAs in the same instruction stream, for attention. Solo applies
the same-stream idea to GEMM's packing data movement and sizes it from measured per-FMOPA
budgets. As far as we know, from our own reading and an AI-assisted literature search in
December 2026, packing the next block inside the FMOPA stream on a measured budget has not been
described before. If you know of earlier work, please tell us.

**AI usage during Solo development.** I used Claude Code while developing Solo. The engine
idea, measuring the SME first, packing both B and A in the stream and splitting the N tail into
smaller blocks are mine; the balanced N-block formula, the spreading accumulator and the code (on
a copy of v5.1) are Claude's. What came from whom, for the whole project: [docs/AI-USAGE.md](docs/AI-USAGE.md).

## MaxMulSK Trio and v5.1

**MaxMulSK Trio** is the multi-threaded kernel. It is called Trio because it runs three threads:
one SME thread that only computes, and two NEON threads that feed it. It is not a
multi-SME kernel. The M4 has one SME unit on its performance cluster, and Trio keeps that one
unit busy.

- The SME thread enters streaming mode once per call and stays there. It runs the micro-kernel
  and writes C, and nothing else.
- Two NEON threads on the other performance cores do all of the data movement. They copy B with
  non-temporal loads and transpose A with NEON, into small rings that live in L2.
- The threads talk through a few flags with release / acquire ordering. A NEON thread with
  nothing to do sleeps in WFE until the SME thread frees a slot. Between calls it parks.
- At the start of a call the SME thread packs the first piece of A and B itself, so compute
  starts right away while the NEON threads wake up.
- Same blocking and the same FMOPA order as v5.1, so the result is bit-identical to v5.1.
- Intrinsics and ACLE only, no inline assembly.
- Shapes: M % 16 == 0, N % 64 == 0, K % 64 == 0 and M·N·K ≥ 256³. For anything else
  `gemm()` returns false and you can call v5.1, which takes any shape.
- 3 October cold benchmark (35 shapes): 1.37× Accelerate (multi-threaded), 1.32× MpGEMM
  (multi-threaded), 1.31× v5.1.

**MaxMulSK v5.1** is the single-thread kernel and the base Trio is built on.

- Packing is taken out of the compute loops. B is packed inside the A pack in one fused pass
  (B rows go into the free slots of the A transpose).
- ZA is written to C directly with ST1W. On later K panels the old C is added into ZA with the
  SME2 multi-vector FADD, and the next tile of C is prefetched while the current one computes.
- One fixed plan (Mc 64, Nc 1024, Kc 1024), clamped to the shape. While a block computes, the
  source rows of the next A pack are prefetched.
- Any M, N, K.
- 3 October cold benchmark: 1.19× Accelerate (1 thread), 1.08× MpGEMM (1 thread).

**How Trio was designed.** Trio came out of measuring the M4's SME and trying designs
against those measurements, over the second half of September 2026. Based on the data, I set
the principles to follow during development: no data path should sit idle, every data path has
one owner, and the SME should spend its cycles on compute and nothing else. Architecture,
principles and data-flow design are my calls. Several low-level feed mechanisms (non-temporal
loads, WFE waiting, unit size, idle policy) were proposed by Claude and adopted after
measurement (see AI usage during Trio development, below).

**Independence.** Designed and developed independently, starting in September 2026. The
research log behind it is sealed with a SHA-256 hash in this release
(`maxmulsk-research-log-2026-10-06.tar.gz`, SHA-256
`00f32740ac9afb66b9b3ef893f613e0a78192744f39675e3bacec8a07326a668`).
As far as we know, from our own reading and an AI-assisted
literature search in October 2026 (MpGEMM, MTGEMM-A, BLIS, LIBXSMM and related work), feeding a
single Apple SME compute thread from NEON threads on other cores has not been described before.
If you know of earlier work, please tell us. We would be glad to learn from it and improve our
approach.

**AI usage during Trio development.** I used Claude Code while developing Trio. We agreed on the benchmarks together: I
set the goals of each benchmark and what to be careful about, and Claude designed most of the
details and proposed them. We went through the results together. Both of us came up with ideas,
we combined them, and kept or dropped each one by measurement. Code mechanics are mostly by
Claude, building on the earlier MaxMulSK kernels and what we learned from them. Details for the
whole project: [docs/AI-USAGE.md](docs/AI-USAGE.md).

A detailed write-up of Trio and v5.1 is in preparation.

## Benchmarking and comparison

| | Shape (M×N×K) | v5.1 | MpGEMM | Accelerate | OpenBLAS | v5.1 vs MpGEMM | vs Accelerate | vs OpenBLAS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| square | 256×256×256 | 1298 | 1580 | **1754** | 1329 | 0.82× | 0.74× | 0.98× |
|  | 512×512×512 | 1647 | **1751** | 1712 | 1588 | 0.94× | 0.96× | 1.03× |
|  | 1024×1024×1024 | **1780** | 1775 | 1609 | 1433 | 1.00× | **1.10×** | **1.24×** |
|  | 2048×2048×2048 | **1721** | 1510 | 1616 | 1268 | **1.14×** | **1.06×** | **1.35×** |
|  | 4096×4096×4096 | **1732** | 1516 | 1595 | 1246 | **1.14×** | **1.08×** | **1.39×** |
| llm | 64×512×8192 | **1045** | 1031 | 960 | 665 | 1.01× | **1.09×** | **1.56×** |
|  | 64×512×16384 | **984** | 899 | 846 | 461 | **1.09×** | **1.17×** | **2.13×** |
|  | 64×512×32768 | **984** | 903 | 838 | 476 | **1.09×** | **1.17×** | **2.07×** |
|  | 128×512×8192 | **1270** | 1189 | 1147 | 555 | **1.06×** | **1.11×** | **2.26×** |
|  | 128×512×16384 | **1265** | 1181 | 1106 | 472 | **1.07×** | **1.14×** | **2.68×** |
|  | 128×512×32768 | **1264** | 1188 | 1123 | 485 | **1.06×** | **1.13×** | **2.61×** |
| deepseek | 64×2112×7168 | 999 | **1057** | 1010 | 509 | 0.94× | 0.99× | **1.95×** |
|  | 64×24576×1536 | **928** | 864 | 603 | 409 | **1.08×** | **1.54×** | **2.27×** |
|  | 64×32768×512 | **979** | 861 | 608 | 371 | **1.14×** | **1.61×** | **2.64×** |
|  | 64×7168×16384 | **932** | 872 | 632 | 383 | **1.07×** | **1.47×** | **2.43×** |
|  | 64×4096×7168 | 884 | **940** | 600 | 420 | 0.94× | **1.48×** | **2.10×** |
|  | 64×7168×2048 | **946** | 893 | 659 | 415 | **1.06×** | **1.44×** | **2.28×** |
|  | 128×2112×7168 | 1287 | **1323** | 1280 | 486 | 0.97× | 1.01× | **2.60×** |
|  | 128×24576×1536 | **1214** | 1114 | 887 | 405 | **1.09×** | **1.37×** | **3.00×** |
|  | 128×32768×512 | **1280** | 1142 | 858 | 370 | **1.12×** | **1.49×** | **3.45×** |
|  | 128×7168×16384 | **1230** | 1118 | 807 | 605 | **1.10×** | **1.52×** | **2.04×** |
|  | 128×4096×7168 | 1206 | **1212** | 889 | 418 | 1.00× | **1.36×** | **2.88×** |
|  | 128×7168×2048 | **1235** | 1163 | 965 | 417 | **1.06×** | **1.29×** | **2.97×** |
|  | 4096×2112×7168 | **1686** | 1490 | 1522 | 1328 | **1.12×** | **1.10×** | **1.27×** |
|  | 4096×24576×1536 | **1679** | 1451 | 1638 | 1303 | **1.16×** | 1.02× | **1.29×** |
|  | 4096×32768×512 | **1679** | 1528 | 1552 | 1431 | **1.10×** | **1.08×** | **1.17×** |
|  | 4096×7168×16384 | **1615** | 1406 | 1490 | 1257 | **1.15×** | **1.08×** | **1.28×** |
|  | 4096×4096×7168 | **1631** | 1448 | 1504 | 1263 | **1.12×** | **1.09×** | **1.29×** |
|  | 4096×7168×2048 | **1640** | 1475 | 1634 | 1392 | **1.12×** | 1.00× | **1.19×** |
| llama | 4096×256×4096 | **1502** | 1389 | 1385 | 1029 | **1.08×** | **1.09×** | **1.47×** |
|  | 11008×256×4096 | **1515** | 1429 | 1397 | 574 | **1.05×** | **1.09×** | **2.64×** |
|  | 4096×256×11008 | **1514** | 1433 | 1375 | 822 | **1.07×** | **1.10×** | **1.84×** |
|  | 5120×256×5120 | **1518** | 1415 | 1367 | 817 | **1.07×** | **1.11×** | **1.85×** |
|  | 13824×256×5120 | **1476** | 1402 | 1375 | 809 | **1.05×** | **1.08×** | **1.82×** |
|  | 5120×256×13824 | **1484** | 1417 | 1380 | 846 | **1.06×** | **1.08×** | **1.76×** |

GFLOP/s, single thread, mean of two runs, 29 September 2026 (the session behind
the charts above; back-to-back calls). Ratios are v5.1's speed over the other
library, paired within rounds and averaged geometrically over the two runs. Bold
marks the fastest library on a row and ratios of 1.05× or more. Measured with
the project's separate benchmark harness.

<details>
<summary>27 September table (v5, MpGEMM, Accelerate, OpenBLAS)</summary>

<br>

| | Shape (M×N×K) | v5 | MpGEMM | Accelerate | OpenBLAS | v5 vs MpGEMM | vs Accelerate | vs OpenBLAS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| square | 256×256×256 | 1244 | 1448 | **1601** | 1270 | 0.86× | 0.80× | 0.98× |
|  | 512×512×512 | 1580 | **1648** | 1631 | 1503 | 0.96× | 0.97× | **1.05×** |
|  | 1024×1024×1024 | 1618 | **1680** | 1530 | 1362 | 0.97× | **1.07×** | **1.18×** |
|  | 2048×2048×2048 | 1494 | 1404 | **1533** | 1189 | **1.06×** | 0.97× | **1.26×** |
|  | 4096×4096×4096 | **1518** | 1382 | 1464 | 1158 | **1.10×** | 1.04× | **1.31×** |
| llm | 64×512×8192 | 995 | **1003** | 914 | 680 | 0.99× | **1.09×** | **1.46×** |
|  | 64×512×16384 | **906** | 857 | 808 | 450 | **1.06×** | **1.12×** | **2.00×** |
|  | 64×512×32768 | **891** | 856 | 801 | 458 | 1.04× | **1.11×** | **1.94×** |
|  | 128×512×8192 | 1152 | **1162** | 1094 | 609 | 0.99× | **1.05×** | **1.89×** |
|  | 128×512×16384 | 1123 | **1126** | 1042 | 462 | 1.00× | **1.08×** | **2.42×** |
|  | 128×512×32768 | **1135** | 1131 | 1062 | 481 | 1.00× | **1.07×** | **2.36×** |
| deepseek | 64×2112×7168 | 925 | **1022** | 962 | 483 | 0.91× | 0.96× | **1.92×** |
|  | 64×24576×1536 | **896** | 838 | 588 | 396 | **1.07×** | **1.53×** | **2.26×** |
|  | 64×32768×512 | **949** | 849 | 593 | 365 | **1.12×** | **1.60×** | **2.60×** |
|  | 64×7168×16384 | **921** | 866 | 624 | 381 | **1.06×** | **1.48×** | **2.42×** |
|  | 64×4096×7168 | 895 | **933** | 588 | 412 | 0.96× | **1.52×** | **2.16×** |
|  | 64×7168×2048 | **900** | 885 | 643 | 411 | 1.02× | **1.40×** | **2.18×** |
|  | 128×2112×7168 | 1200 | **1273** | 1229 | 497 | 0.94× | 0.98× | **2.42×** |
|  | 128×24576×1536 | **1176** | 1100 | 876 | 406 | **1.07×** | **1.35×** | **2.89×** |
|  | 128×32768×512 | **1232** | 1120 | 830 | 370 | **1.10×** | **1.48×** | **3.33×** |
|  | 128×7168×16384 | **1198** | 1078 | 815 | 593 | **1.11×** | **1.47×** | **2.01×** |
|  | 128×4096×7168 | 1196 | **1208** | 877 | 417 | 0.99× | **1.37×** | **2.87×** |
|  | 128×7168×2048 | **1183** | 1147 | 941 | 415 | 1.03× | **1.26×** | **2.85×** |
|  | 4096×2112×7168 | **1495** | 1426 | 1402 | 1258 | 1.05× | **1.07×** | **1.19×** |
|  | 4096×24576×1536 | 1474 | 1352 | **1477** | 1228 | **1.09×** | 1.00× | **1.20×** |
|  | 4096×32768×512 | **1483** | 1418 | 1408 | 1330 | 1.04× | **1.05×** | **1.12×** |
|  | 4096×7168×16384 | **1463** | 1286 | 1347 | 1156 | **1.13×** | **1.08×** | **1.26×** |
|  | 4096×4096×7168 | **1424** | 1325 | 1307 | 1114 | **1.07×** | **1.09×** | **1.28×** |
|  | 4096×7168×2048 | 1366 | 1297 | **1422** | 1189 | **1.05×** | 0.96× | **1.15×** |
| llama | 4096×256×4096 | 1180 | **1253** | 1216 | 961 | 0.95× | 0.97× | **1.23×** |
|  | 11008×256×4096 | 1251 | **1292** | 1278 | 506 | 0.96× | 0.98× | **2.47×** |
|  | 4096×256×11008 | 1164 | **1265** | 1224 | 736 | 0.92× | 0.95× | **1.59×** |
|  | 5120×256×5120 | 1225 | **1265** | 1209 | 726 | 0.98× | 1.02× | **1.69×** |
|  | 13824×256×5120 | 1233 | **1271** | 1210 | 735 | 0.98× | 1.02× | **1.68×** |
|  | 5120×256×13824 | 1170 | **1264** | 1222 | 756 | 0.93× | 0.97× | **1.55×** |

GFLOP/s, single thread, mean of two runs, 27 September 2026 (the session behind
the earlier-session charts). Ratios are v5's speed over the other library, paired within
rounds and averaged geometrically over the two runs. Bold marks the fastest
library on a row and ratios of 1.05× or more. Measured with the project's
separate benchmark harness.

</details>

<details>
<summary>9 September table (v3, Accelerate, OpenBLAS)</summary>

<br>

| | Shape | MaxMulSK | Accelerate | OpenBLAS | vs Accelerate | vs OpenBLAS |
|---|---|---:|---:|---:|---:|---:|
| square | 256³ | 1395.7 | **1681.2** | 1326.7 | 0.83× | 1.05× |
| | 512³ | 1657.4 | **1776.2** | 1641.4 | 0.93× | 1.01× |
| | 1024³ | **1767.8** | 1687.7 | 1546.4 | **1.05×** | 1.14× |
| | 2048³ | 1613.2 | **1667.5** | 1311.2 | 0.97× | 1.23× |
| | 4096³ | **1638.2** | 1598.3 | 1246.3 | **1.02×** | 1.31× |
| llm | 64×8192×512 | 919.9 | **964.3** | 678.5 | 0.95× | 1.36× |
| | 64×16384×512 | 813.5 | **857.0** | 475.2 | 0.95× | 1.71× |
| | 64×32768×512 | 810.9 | **857.5** | 480.3 | 0.95× | 1.69× |
| | 128×8192×512 | 1111.2 | **1185.9** | 625.4 | 0.94× | 1.78× |
| | 128×16384×512 | 1047.0 | **1132.2** | 468.4 | 0.92× | 2.23× |
| | 128×32768×512 | 1052.9 | **1126.7** | 488.1 | 0.93× | 2.16× |

GFLOP/s, single thread. Generated by `bench/bench_headline.cpp`.

</details>

### What is compared, and how

**Apple Accelerate**, **OpenBLAS** and **MpGEMM** are the end-to-end baselines.
All three are complete GEMM entry points that you call the same way you call
MaxMulSK, so comparing them side by side is fair. MpGEMM is the SME GEMM from
the paper whose DeepSeek-V3 and LLaMA shape tables this repo reuses ([Deng et
al.](#references)); it is called through its `row_sgemm` entry point (and
`dispatch_row_sgemm` for its multi-threaded results).

**Arm KleidiAI** is deliberately left out of the table. KleidiAI ships
micro-kernels and packing routines, not a blocked end-to-end GEMM. To benchmark
it end to end you have to give it a blocking strategy. If we give it ours, the
result says more about our blocking than about KleidiAI. It belongs in the
micro-kernel and prepacked comparisons instead, where the units match
([§0.6 to §0.9](docs/BENCHMARKS.md)). This repo does contain hybrid runs, such
as KleidiAI's kernel driven by MaxMulSK's panel blocking, but those are
ablations. They exist to separate cause from effect and are never quoted as
headline numbers.

**NumPy and PyTorch** are reference points only. Both route through a vendor
BLAS, so neither is an independent implementation.

<details>
<summary><b>The wider landscape</b>: every FP32 GEMM path on this machine, three orders of magnitude</summary>

<br>

<img src="docs/img/landscape.svg" width="100%" alt="Every FP32 GEMM path on this machine, across sizes, log scale">

There are three tiers here. The top band holds the implementations that use a
matrix extension. The bottom band holds the ones that do not: our own NEON
kernel at its ceiling, NumPy's vecLib path, and llama.cpp's native FP32 CPU
path.

The two OpenBLAS lines are the **same library, built two different ways**. The
dashed line is what `brew install openblas` gives you today. It falls off a
cliff above 1024³. The solid line is the same source, built so that it can reach
its own SME kernels. Both lines are shown because they answer different
questions: the dashed one is what you get from a default install, and the solid
one is what the library can do when built for this hardware. The cause
is a size threshold that was calibrated against a kernel which is no longer the
alternative ([§0.16](docs/BENCHMARKS.md)).

Unlike the two charts above, this one is assembled from **runs on different
dates**, and NumPy's sweep stops at 2048³. Each series is dated on the chart.
Read it for tiers, not for close calls. Anything within about 2× belongs to the
headline benchmark, which measures its rows together in one process.

</details>

Ground rules for every number here:

- same hardware, same process, single thread, FP32 throughout
- warmup before timing, cooldown between runs, and nothing allocated or
  initialised inside a timed region
- three runs, median reported, with the per-row spread next to it
- **the order of the implementations rotates between timing blocks**, so none of
  them keeps the cache warm for the next one
- correctness checked on every run against a reference. C is prefilled with a
  sentinel value, so a tile that never gets written cannot pass silently
- micro-kernel, packing and full end-to-end costs are measured separately,
  because they answer different questions

This machine has no thread pinning, and the variance between runs can reach 12%
on the worst shapes. Differences under about 5% are not treated as real.

Full methodology, every dated result including superseded ones, and the
experiments that failed: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

## Usage

```cpp
#include "sme/v3/sme-1x4-acc-kcout.hpp"

// C = A * B, row-major FP32. A is M x K, B is K x N, C is M x N.
// Packing, cache blocking, edge tiles and the ZA->C writeback all happen inside.
// C is OVERWRITTEN, so there is no need to zero it first.
SMEKernels1x4AccKcOut::run_multiplication(A, B, C, M, K, N);
```

Any M, N and K work. Partial output tiles go through a scratch-buffer fallback,
which costs nothing on aligned sizes. Blocking parameters are picked per shape
from a small table in [`sme/support/gemm_tuning.hpp`](sme/support/gemm_tuning.hpp).
That table only holds entries that beat the default across three separate runs.

**MaxMulSK Trio** (multi-threaded) and **v5.1** (single thread):

```cpp
#include "sme/trio/trio.hpp"
#include "sme/v5/sme-1x4-fusedpack-v51.hpp"

// Keep one Engine for many calls: its two NEON threads live as long as it does.
trio::Engine engine;
// C = A * B, row-major FP32 (A is M x K, B is K x N, C is M x N). C is overwritten.
if (!engine.gemm(A, B, C, M, K, N)) {
    // shape outside Trio's range (see trio::supported): use v5.1
    SMEKernels1x4FusedPackV51::run_multiplication(A, B, C, M, K, N);
}
```

**MaxMulSK Solo** (single thread):

```cpp
#include "sme/solo/sme-1x4-solo.hpp"
#include "sme/v5/sme-1x4-fusedpack-v51.hpp"

// C = A * B, row-major FP32 (A is M x K, B is K x N, C is M x N). C is overwritten.
using Support = SMEKernels1x4Solo::Support;
if (SMEKernels1x4Solo::run_multiplication(A, B, C, M, K, N) != Support::Native) {
    // not M % 16, N % 64, K % 64: use v5.1
    SMEKernels1x4FusedPackV51::run_multiplication(A, B, C, M, K, N);
}
```

## How a kernel is developed

Every generation goes through the same loop. It starts by measuring where we stand, against
other implementations and against the hardware's limits. From there it either improves the
current kernel or, when the bottleneck is in the design itself, starts a new design (Trio and
Solo came out of that branch).

```mermaid
flowchart TD
    M["Measure: compare with other implementations<br/>and with the theoretical limits"] --> Q{"Can the bottleneck be fixed<br/>inside the current design?"}

    Q -->|yes: improve| I1["Pin down the bottleneck"]
    I1 --> I2["Choose the area:<br/>packing, compute, or both"]
    I2 --> I3["Copy the most recent suitable kernel<br/>and make the change on the copy"]
    I3 --> B

    Q -->|no: new design| N1["Pin down what the current<br/>design cannot remove"]
    N1 --> N2["Profile the hardware for that resource:<br/>what fits, what it costs"]
    N2 --> N3["Set the design principles from the data"]
    N3 --> N4["Design from the compute core outward:<br/>keep the core at peak, add data movement<br/>only where the measured budget allows"]
    N4 --> N5["Build the smallest version that tests the idea,<br/>on copies of the earlier kernels"]
    N5 --> B

    B["Benchmark against the current best"] --> F["Fine-tune by measurement"]
    F --> D{"Accept or reject"}
    D -->|accept| G["New generation"]
    D -->|reject| X["Kept in sme/experimental/"]
    G --> R["Note what was learned,<br/>kept or not, for later"]
    X --> R
    R --> M
```

## Kernel evolution

There are nine generations so far. Each one targets whatever was actually
limiting the one before it.

| Generation | When | What changed | Bottleneck it attacked | Result |
|---|---|---|---|---|
| Prototype | 2026-01 | Matrix type, naive triple loop, first OpenMP pass | none yet, just correctness | ~2.6 GFLOP/s |
| **NEON 8×12** | 2026-04 | 8×12 micro-kernel, packing, cache blocking, in-register transpose | scalar code leaving SIMD unused | ~123 GFLOP/s, ~98% of the NEON ceiling |
| **v1, SME** <br><sub>4×1, 2×2, 1×4, 1×4-sym</sub> | 2026-04 → 07 | ZA outer-product accumulators, BLIS-style M/K/N blocking, four tile geometries | SIMD registers being the wrong tool for a matrix product | ~1200–1330 GFLOP/s |
| **v2, Acc** <br><sub>1×4-Acc, 1×4-Acc-Kc</sub> | 2026-09-06 | ZA lifetime lifted out of the micro-kernel: K innermost, ZA held across all of K, read-modify-write dropped from the store, store turned row-major, pack_A moved to a ZA transpose | per-call fixed cost, **357 ns → 52 ns** | 1773 at 1024³, but full-K packing cost it 4096³ and large K |
| **v3, Acc-KcOut** <br><sub>all three geometries</sub> | 2026-09-09 | An outer Kc panel above the tile nest, so packed panels scale with Kc instead of K | v2's full-K packing footprint | **1.40–1.77 TFLOP/s** across the range |
| **v4, Nc-blocked** <br><sub>v4c path</sub> | 2026-09-13 | An Nc block above the Mc loop bounds the packed working set whatever N is; a shape rule (v4c) picks between two fixed plans | packed B growing with N | 1.00× v3 over the 35 shapes: 1.11× on LLaMA, 1.05× on LLM shapes, 0.96× on squares |
| **v5, fused pack + hoist** <br><sub>in development</sub> | 2026-09-27 | Packing hoisted out of the compute loops and A and B packed in one fused pass; more changes landed with it and will be documented with the code | packing on the critical path | 1.11× v4c over the 35 shapes |
| **v5.1** | 2026-09-29 | v5 plus a compute-phase prefetch of the next A pack's source | the A pack's DRAM reads | 1.04× v5, 1.16× v4c over the 35 shapes |
| **Trio** | 2026-10-01 | One SME thread that only computes, fed by two NEON threads (B copy, A transpose) through L2 rings | packing and data movement on the SME thread | 1.31× v5.1 over the 35 shapes (cold) |
| **Solo** | 2026-11-27 | Single thread: the next block's B and A packing moved inside the FMOPA stream, sized from measured per-FMOPA budgets; balanced N blocks | the serial pack between compute blocks | 1.21× v5.1, 1.45× Accelerate (1 thread) over the 35 shapes; Trio only 1.10× Solo |

The fixed-cost reduction in v2 and v3 is worth a closer look, because it scales
with the tile geometry in a way that has a clear explanation:

| Geometry | Output tile | Fixed cost | ZA→C stores |
|---|---|---|---|
| 1×4 | 16×64 | 357 → **52 ns** | 64 → 16 |
| 2×2 | 32×32 | 358 → **98 ns** | 64 → 32 |
| 4×1 | 64×16 | 358 → **191 ns** | 64 → 64 |

All three start from the same place and do identical arithmetic, at 2002 to 2010
GFLOP/s of pure compute. What separates them is how wide the ZA tiles let the
writeback be. The 1×4 tile is 4·SVL across, so one row drains in a single
`svst1_f32_x4`. The 4×1 tile is one vector wide, so there is nothing to widen.

### Ideas that did not work, and one belief that turned out to be false

These are kept in `sme/experimental/`. They are useful because each one measured
something, even though none of them made the code faster.

- **Pack once and reuse** (`acc-fast`, `acc-fast-kcout`). The idea was to pack A
  and B for the whole matrix instead of per tile. It gained nothing, and it lost
  on large-K shapes. The bigger buffer is colder than the small one it replaced.
- **Skip pack_B entirely** (`bdirect`). It turns out pack_B is a pure copy, so
  the micro-kernel can read B in place with a stride instead. Results came out
  bit-identical, and performance dropped 66% at 4096³. The copy itself is cheap;
  what it buys is a contiguous layout for the inner loop, and that turns out to
  be worth far more than the copy costs.
- **1×4ZAIO and 4×1-ZAPack.** v1-era experiments, superseded by v2 and v3.
- **"The gap to Accelerate is hardware."** This was believed for months. It
  rested on Accelerate using AMX, a separate coprocessor. Sampling the program
  counter inside `cblas_sgemm` found 0 AMX-dominated samples out of 583 at
  4096³, which points the other way. A major part of the gap turned out to be
  per-call fixed cost. While the hardware explanation stood, there was no reason
  to look for that cost, so it went unexamined
  ([§0.17](docs/BENCHMARKS.md)).

## Project layout

<details>
<summary>Full source tree</summary>

```
MaxMulSK/
├── common/
│   ├── utils.hpp                  # fill_random, check_correctness, compute_gflops, scalar reference
│   └── Matrix.hpp                 # Generic matrix class (addition, subtraction)
├── neon/
│   ├── neon-8x12.hpp/.cpp         # NEON 8×12 kernel + packing + OpenMP driver
│   └── test_neon.hpp/.cpp         # Packing + GEMM correctness vs scalar
├── sme/                               # grouped by generation; v3 is current
│   ├── v1/                            # ZA lifetime lives inside the micro-kernel
│   │   ├── sme-4x1.hpp/.cpp           # 4×SVL × 1×SVL tile, A-inner
│   │   ├── sme-2x2.hpp/.cpp           # 2×SVL × 2×SVL tile, interleaved B packing
│   │   ├── sme-1x4.hpp/.cpp           # 1×SVL × 4×SVL tile, x1 interleaved B loads
│   │   └── sme-1x4-sym.hpp/.cpp       # same tile, x4-grouped B loads (true mirror of 4×1)
│   ├── v2/                            # ZA lifetime lifted into the driver: K innermost,
│   │   ├── sme-1x4-acc.hpp/.cpp       #   ZA held across all of K, overwriting row-major
│   │   └── sme-1x4-acc-kc.hpp/.cpp    #   store, ZA-transpose pack_A. Costs full-K packing.
│   ├── v3/                            # v2 + an OUTER Kc loop, which fixes that packing cost
│   │   ├── sme-1x4-acc-kcout.hpp/.cpp # 1×4 geometry, the fastest of the three
│   │   ├── sme-2x2-acc-kcout.hpp/.cpp # 2×2 geometry
│   │   └── sme-4x1-acc-kcout.hpp/.cpp # 4×1 geometry
│   ├── experimental/                  # measured, kept, NOT on the fast path
│   │   ├── v1/sme-1x4-sym-zainout     #   ZA-resident K accumulation, K_inner_tile=40
│   │   ├── v1/sme-4x1-zapack          #   4×1 with ZA-based pack_A, M_tile=128
│   │   ├── v2/sme-1x4-acc-fast        #   pack A and B once for the whole matrix
│   │   ├── v3/sme-1x4-acc-fast-kcout  #   same, per K panel
│   │   └── v3/sme-1x4-acc-kcout-bdirect #  no pack_B at all, B read in place
│   ├── v4/                            # Nc-blocked kernels (v4c path) and the first fused-pack driver
│   ├── v5/                            # fused pack + hoist: v5, v5 prefetch copy, v5.1
│   ├── trio/                          # MaxMulSK Trio: one SME compute thread, two NEON feeder threads
│   ├── solo/                          # MaxMulSK Solo: single thread, packing inside the FMOPA stream
│   ├── experimental/v5/               # split-unit experiments (NEON workers + one SME thread)
│   └── support/
│       ├── gemm_tuning.hpp/.cpp       # shape-dependent blocking table
│       └── test_sme.hpp/.cpp          # dispatch surface: run / run_comparison / profile
├── bench/
│   ├── bench_headline.cpp         # MaxMulSK vs Accelerate vs OpenBLAS, one run, the table above
│   ├── plot_headline.py           # renders the two SVGs from that run's CSVs
│   ├── bench_compare.cpp          # C++ comparison: NEON / SME / Accelerate / OpenBLAS
│   ├── bench_python.py            # Python comparison: NumPy / PyTorch
│   ├── bench_profile.cpp          # Single-library driver (accel|oblas) for profiling scripts
│   ├── bench_profile.py           # Single-library driver (numpy|pytorch)
│   ├── run_bench.sh               # Build + run both comparison benchmarks
│   ├── benchmark_maxmul_vs_kleidiai.cpp  # Layered: hot micro-kernel / prepacked / end-to-end / panel / ggml
│   ├── maxmulsk_sme_adapter.hpp/.cpp     # Uniform dispatch over our SME kernels + prepacked and hot-tile harnesses
│   ├── kleidiai_gemm.hpp/.cpp            # Arm KleidiAI fp32 SME2 wrapper (full-pack and panel-blocked callers)
│   ├── ggml_gemm_baseline.hpp/.cpp       # llama.cpp/ggml CPU baseline, native and KleidiAI dispatch paths
│   ├── energy_bench.cpp/.sh/_parse.py    # W, J and J/GFLOP per implementation per shape
│   ├── grand_benchmark.sh                # Runs every benchmark into one dated directory
│   ├── grand_summary.py                  # Aggregates a run directory into SUMMARY.md
│   ├── average_runs.py                   # Median across repeated runs + per-row spread
│   └── results/                          # Dated result archive; nothing here is deleted
├── experiments/
│   └── matmul.cpp                 # Standalone N=2048 head-to-head: our SME kernel vs Accelerate
├── scripts/
│   ├── run.sh                     # Build + run main binary
│   ├── run_matmul.sh              # Build + run the matmul experiment (vs Accelerate)
│   ├── profile.sh                 # Instruments PMU profiling (L1 misses, INST_ALL)
│   └── profile_power.sh           # powermetrics-based energy profiling
├── docs/
│   ├── BENCHMARKS.md              # Every measurement, dated; superseded results marked, not removed
│   └── COMPARISON.md              # Historical 2026-04 snapshot, kept for the progression
├── capi/maxmulsk.h/.cpp           # thin C entry points (v3, v4c) for local use
├── main.cpp                       # Test runner + benchmark harness
├── TODO.md                        # Roadmap + fixed-bug archive
└── GemmTemplate.tracetemplate     # Xcode Instruments template (PMU counter list)
```

</details>

## Requirements

- Apple M4. The SME kernels need SME/SME2
- LLVM/Clang, via `brew install llvm`. Apple's bundled Clang lacks the SME/SME2 intrinsics
- libomp, via `brew install libomp`
- CMake 3.30+
- OpenBLAS, via `brew install openblas`, for `bench_compare` and `bench_headline`. It is loaded with `dlopen`, so it is optional at runtime. The Homebrew build cannot reach its own SME GEMM kernels. To compare against OpenBLAS at its best, build `develop` with `DYNAMIC_ARCH=1` and point `OPENBLAS_DYLIB` at it ([§0.16](docs/BENCHMARKS.md))
- Python with `numpy` and `torch`, needed only for `bench_python.py`
- **Arm KleidiAI**, fetched and built automatically at a pinned tag (`v1.30.0`). Turn it off with `-DMAXMULSK_WITH_KLEIDIAI=OFF`, or point at an existing checkout with `-DFETCHCONTENT_SOURCE_DIR_KLEIDIAI=...`
- **llama.cpp / ggml** *(optional)*, only needed for the ggml CPU baseline rows. Build it CPU-only, then point CMake at it

The build finds the toolchain instead of hardcoding paths. You can override any of it:

```bash
cmake -B build -DCMAKE_CXX_COMPILER=/path/to/clang++   # different compiler
HOMEBREW_PREFIX=/custom/prefix cmake -B build          # non-standard Homebrew
OPENBLAS_DYLIB=/path/to/libopenblas.dylib ./bench/run_bench.sh
PYTHON=/opt/anaconda3/bin/python ./bench/run_bench.sh  # interpreter with numpy+torch
```

For the llama.cpp/ggml baseline, build ggml with every external accelerator
turned off, so the rows measure ggml's own CPU path. Then point CMake at it:

```bash
cmake -S llama.cpp -B llama-build -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_SHARED_LIBS=OFF \
      -DGGML_METAL=OFF -DGGML_ACCELERATE=OFF -DGGML_BLAS=OFF \
      -DGGML_CPU_KLEIDIAI=ON -DGGML_OPENMP=OFF
cmake --build llama-build --target ggml-cpu ggml-base ggml

cmake -B cmake-build-release -S . \
      -DLLAMA_CPP_DIR=llama.cpp -DLLAMA_CPP_BUILD_DIR=llama-build \
      -DLLAMA_CPP_KLEIDIAI_LIB=llama-build/_deps/kleidiai-build/libkleidiai.a
```

`GGML_CPU_KLEIDIAI=ON` adds a second ggml row that dispatches to KleidiAI's fp32
SME2 kernel. Without it, only ggml's native path is measured. Note that ggml
pins its own KleidiAI version, v1.24.0, independent of the one this repo
fetches.

## Build and run

```bash
# The headline comparison — MaxMulSK vs Accelerate vs OpenBLAS
cmake --build cmake-build-release --target bench_headline
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    ./cmake-build-release/bench_headline out.csv
python3 bench/plot_headline.py docs/img out.csv        # regenerate the charts

# Main binary (NEON tests + the SME suites it wires up + comparison + timing breakdown)
./scripts/run.sh

# Everything, into bench/results/<date>/
./bench/grand_benchmark.sh
./bench/grand_benchmark.sh --power-only   # energy only, reusing an existing directory

# Layered head-to-head (hot micro-kernel / prepacked / end-to-end / panel / ggml)
cmake --build cmake-build-release --target benchmark_maxmul_vs_kleidiai
./cmake-build-release/benchmark_maxmul_vs_kleidiai out.csv

# Single-thread competitor comparison (NEON / SME / Accelerate / OpenBLAS / NumPy / PyTorch)
./bench/run_bench.sh

# Instruments PMU profiling — saves traces/<name>.txt
./scripts/profile.sh 4x1
./scripts/profile.sh --binary cmake-build-release/bench_profile \
                     --args "accel 2048 2048 2048 100" accel

# Energy / thermal profiling — saves traces/<name>_power.txt (sudo for powermetrics)
sudo ./scripts/profile_power.sh --no-build 4x1
```

`./scripts/run.sh` runs the NEON unit tests, the NEON speed sweep, the SME kernel
suites wired into that binary (pack correctness, then GEMM correctness, then
benchmark), the cross-kernel comparison, and the 4×1 timing breakdown.

## Future work

- [ ] Dynamic tiling
- [ ] SME multi-threading
- [ ] Edge support (any M, N, K) for MaxMulSK Solo and Trio
- [ ] Re-profile 1×4-sym vs 4×1 with PMU counters to explain the B-inner turnaround
- [ ] Apply the shape-dependent blocking table to the 2×2 and 4×1 v3 kernels (it was tuned on 1×4 only)
- [ ] Report the stale OpenBLAS direct-path threshold upstream

Completed work is in [TODO.md](TODO.md), including every bug that was fixed
along the way and its root cause.

## References

The benchmarks compare against these libraries and reuse these shapes:

1. **MpGEMM.** Chencheng Deng, Weiling Yang, Jianbin Fang, Dezun Dong.
   *Demystifying ARM SME to Optimize General Matrix Multiplications.*
   [arXiv:2512.21473](https://arxiv.org/abs/2512.21473), 2025 (IPDPS '26,
   according to the authors). Code:
   [github.com/mpgemm/MPGEMM](https://github.com/mpgemm/MPGEMM) (MIT License),
   built from commit `419d283`. A baseline in every comparison (`row_sgemm`,
   single-threaded; `dispatch_row_sgemm`, multi-threaded), and the source of the
   DeepSeek-V3 and LLaMA benchmark shapes.
2. **DeepSeek-V3.** DeepSeek-AI. *DeepSeek-V3 Technical Report.*
   [arXiv:2412.19437](https://arxiv.org/abs/2412.19437), 2024. The model behind
   the DeepSeek-V3 shapes.
3. **LLaMA.** Hugo Touvron et al. *LLaMA: Open and Efficient Foundation Language
   Models.* [arXiv:2302.13971](https://arxiv.org/abs/2302.13971), 2023. The model
   behind the LLaMA shapes.
4. **Apple Accelerate.** Apple's system BLAS
   ([developer.apple.com/documentation/accelerate](https://developer.apple.com/documentation/accelerate)),
   as shipped with macOS 26.6.2, called through `cblas_sgemm`; single-threaded
   with `BLASSetThreading`, or at its default threading.
5. **OpenBLAS.** [github.com/OpenMathLib/OpenBLAS](https://github.com/OpenMathLib/OpenBLAS)
   (BSD-3-Clause). The tuned / SME-build OpenBLAS results use a `develop` build
   (v0.3.32-440-g2154be86, 0.3.34.dev, `DYNAMIC_ARCH=1`), which reaches
   OpenBLAS's own SME kernels, with `OPENBLAS_DIRECT_LIMIT=1792` and one thread;
   the landscape chart also shows the Homebrew build, which cannot.

6. **MTGEMM-A.** Michael Tesch. *FP32/FP64 GEMM for Apple silicon*, an SME
   reproduction of MpGEMM for the M4.
   [github.com/tesch1/MTGEMM-A](https://github.com/tesch1/MTGEMM-A) (MIT License),
   built from commit `55c236c`. A baseline in the 30 November session (one thread,
   and its multi-threaded mode).
7. **SMEAtten.** Tengyang Zheng, Han Huang, Junru Chen, Xianwei Zhang, Yutong Lu.
   *SMEAtten: Fast and Memory-Efficient Outer Product-based Attention on ARMv9 CPUs
   with SME.* Euro-Par 2026,
   [doi:10.1007/978-3-032-35248-4_17](https://doi.org/10.1007/978-3-032-35248-4_17).
   The closest published work to MaxMulSK Solo: SVE work and prefetches interleaved
   with FMOPAs in one instruction stream.

The square shapes and the LLM-shaped (N = 512, long K) shapes are this project's
own.

<details>
<summary>BibTeX for MpGEMM, as given by its authors</summary>

```bibtex
@article{ye2025MpGEMM,
    title = {Demystifying ARM SME to Optimize General Matrix Multiplications},
    author = {Chencheng Deng and Weiling Yang and Jianbin Fang and Dezun Dong},
    journal = {arXiv preprint arXiv:2512.21473},
    year = {2025},
    url = {https://arxiv.org/abs/2512.21473}
}
```

</details>

## More

- [Benchmarks, methodology and the full result history](docs/BENCHMARKS.md)
- [Historical 2026-04 comparison snapshot](docs/COMPARISON.md)
- [How MaxMulSK was built: AI usage](docs/AI-USAGE.md)
- [Roadmap and fixed-bug archive](TODO.md)
- [Raw result archive](bench/results/)

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

```
Copyright 2026 Ulaş Sertan KEMEÇ

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```
