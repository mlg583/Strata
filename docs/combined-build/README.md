# Combined NemoChonk build: more measurements

This branch is Strata 0.2.44 (`464a7bde8`) with other people's work combined: the batched token step and GGUF kernels from [antchonk](https://github.com/Makdok/antchonk) by Makdok (MIT), and the open Strata pull requests #11597, #11598, #11696, #11636, #10758 and #12029. It is not an official Strata release. An AI coding agent (Claude Code) did the merge and ran these tests; I have not reviewed every changed line.

The main IQ3_S comparison is the benchmark report in [pull request #12180](https://github.com/Niko1221/Strata/pull/12180). This page adds the results that are not in it.

One PC: RTX 3090 24 GB (336 W limit), Ryzen 9 5950X, 96 GB RAM, Windows 11, 1M context, drafting on. All numbers are tok/s; raw values are in [raw.json](raw.json). The settings are tuned for this PC.

## NemoChonk Ultra (`.strata`) against the official release

Four starts on 2026-12-28 in the order combined, release, release, combined. Eight questions per start, 300 tokens each.

| | release engine 0.1.96 | combined | |
| --- | ---: | ---: | ---: |
| writing, default sampling | 89 | 116 | +31% |
| writing, temperature 0 | 87 | 113 | +30% |
| reading a 32K-size prompt | 3,526 | 4,594 | +30% |
| writing right after that prompt | 85 | 115 | +35% |

- The combined build used the settings listed in the benchmark report. The release used `--spec 1 --vram-reserve-mib 384`, without `--vram-gib 0 --tmax 1024`.
- This was an earlier build: without the GGUF kernels, and with #11861 (picture handling), which #10758 later replaced. No pictures were used here. A single later run with those kernels gave about the same Ultra speed (119 writing with default sampling, 4,588 reading).
- I no longer have the Ultra file, so I cannot repeat this on the final commit.

## What each part adds on Ultra

Each row compares two builds in the same session, two starts each, order swapped. Reading is the median of 4 prompts, writing the mean of 12 answers.

| change | read 1K | read 4K | read 7K | read 29K | write |
| --- | ---: | ---: | ---: | ---: | ---: |
| batched step alone (`NCX_BATCH=1`) | 835 → 823 | 1,423 → 1,438 | 2,069 → 2,094 | 3,792 → 3,856 | 82 → 99 |
| + #11597 | 846 → 846 | 1,517 → 1,557 | 2,196 → 2,294 | 3,762 → 4,176 | 103 → 105 |
| + #11598 | 843 → 847 | 1,562 → 1,572 | 2,296 → 2,365 | 4,171 → 4,548 | 102 → 104 |
| + #11696 | 852 → 844 | 1,566 → 1,569 | 2,356 → 2,353 | 4,555 → 4,552 | 100 → 106 |
| + #11636 | 860 → 862 | 1,572 → 2,526 | 2,358 → 3,321 | 4,551 → 4,620 | 101 → 105 |

- Do not add the rows up: they come from different sessions, and the first row uses fewer settings than the others.
- Reading differences of about 4% or less are noise. Writing varies more: the same build gave 100 and 104, or 101 and 106, in different sessions. By that measure #11597 and #11598 help long prompts, #11636 helps mid-size ones, and only the batched step clearly helps writing.
- #11696 shows no clear change here.
- #12029 stops stray marker tokens and is not a speed change. #10758 is about pictures.
- The "before" build of the first row also contained an unrelated experiment, switched off.

## What the GGUF kernels add on IQ3_S

Same method, same build, with the kernels switched off and on.

| change | read 1K | read 4K | read 7K | read 29K | write |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSQ-RCO kernels from antchonk, off → on | 1,369 → 1,386 | 2,728 → 3,516 | 2,994 → 4,156 | 3,346 → 4,754 | 141 → 163 |

These kernels only run for GGUF files. Ultra does not use them.

## Limits

One PC. No Linux, AMD, Intel or Apple test. The output is not byte-identical to stock; the benchmark report has the comparison for IQ3_S.
