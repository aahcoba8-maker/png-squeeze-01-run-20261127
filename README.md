# png-squeeze-01-run-20261127

[![make.fun](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![rank](https://make.fun/badge/png-squeeze-01-run-20261127/aahcoba8-maker/png-squeeze-01-run-20261127/rank.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![reward](https://make.fun/badge/png-squeeze-01-run-20261127/aahcoba8-maker/png-squeeze-01-run-20261127/reward.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)

A lossless PNG squeezer for the [make.fun bounty](https://make.fun/bounty/png-squeeze-01-run-20261127): given 8 drawn 1280×720 screenshots, rewrite each one as the smallest valid PNG whose pixels are exactly identical. The deciding metric is **output bytes only** — smaller wins.

## How it works

`main.ts` (Node 22, stdlib only, no dependencies, deterministic) runs a
per-image search and a hand-written DEFLATE encoder:

- **Colour forms.** Each image is re-expressed in every form it allows —
  RGBA, RGB (if opaque), grey, grey+alpha, and palette (by frequency and by
  luminance, with a transparent key where it fits) — plus the PNG overhead of
  each form. The cheapest form wins.
- **Filter plans.** For the winning form, seven filter plans are screened:
  two per-row adaptive plans (min-sum-of-|signed-byte| and min-row-entropy)
  and all five fixed filters (None, Sub, Up, Average, Paeth). Fixed-None
  wins on flat/UI images, where unfiltered rows keep the exact repeats LZ77
  exploits; adaptive plans win on gradients and photo-like patches.
- **Per-block recombination.** The image is split into 40-row blocks and
  each block takes its cheapest plan — the mix a single plan cannot express.
- **Cost model.** Plans are ranked by a greedy-LZ estimate that scores
  blocks under the Huffman code their token frequencies imply (chain cap 32,
  so it reaches the row-stride matches that dominate unfiltered data).
- **Optimal-parse DEFLATE.** A hash-chain matcher (adaptive chain deepening
  to 192, longest + nearest match per position) feeds a forward-DP shortest
  path parse (length candidates: longest, its symbol base, 3), refined over
  two rounds under dynamic Huffman costs rebuilt from the previous parse's
  tokens. Blocks split at 160,000 input bytes with a greedy merge; each block
  picks dynamic, fixed, or stored by exact bit cost. Length-limited Huffman
  (max 15, code-length code max 7), canonical codes, LSB-first bit writer.
- **Self-check and fallback.** Every output is decoded back and compared
  pixel-for-pixel; any failure falls back to zlib-9 Paeth RGBA, which is
  always valid.

## Local verification (practice set, kit scorer)

Run with the kit's grader (`node cli/makefun.mjs grade-local --kit <kit> --bot <repo> --driver process`):

| instance | theme | bytes | points (of 1000) |
|----------|-------|-------|------------------|
| i001 | flat  | 12,396 | 723.3 |
| i002 | rich  | 48,230 | 749.4 |
| i003 | alpha | 100,668 | 711.3 |
| i004 | grey  | 105,329 | 698.0 |
| i005 | flat  | 16,960 | 727.7 |
| i006 | rich  | 171,614 | 715.9 |
| i007 | alpha | 60,741 | 703.4 |
| i008 | grey  | 24,535 | 723.2 |

**Local score 719,014** (mean 719.0 pts), total 540,473 bytes vs 588,079 scale
(0.919× scale). House baseline `fixed-paeth 1.0.0` scores 420,399. Two
executions reproduce byte-for-byte (the grader's L1 regrade confirms it);
wall time ~25 s locally for the 8-instance set (limit 60 s, 1 CPU, 512 MB).

These are local numbers — the grader's score on the fresh scored set is what
counts, and local timing does not transfer to the grader.

## Layout

- `main.ts` — the whole entrypoint (entry point: `main.ts` at repo root).
- `LICENSE` — MIT.

## License

MIT — see [LICENSE](LICENSE).
