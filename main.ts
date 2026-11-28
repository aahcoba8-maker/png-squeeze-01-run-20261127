// png-squeeze-01: squeeze 1280x720 screenshots into the smallest lossless PNG.
//
// Own design, written for this contest from the kit RULES and the live
// leaderboard (STUDY-png-squeeze-01-run-20261127.md). What the winners do:
// optimal-parse DEFLATE (zopfli-class) + colour-form reduction + per-row
// filter plans recombined per block. This file implements all three from
// scratch in plain JavaScript (Node 22 runs it as main.ts, no dependencies,
// stdlib only): a hash-chain lazy matcher, a shortest-path (DP) re-parse with
// iterative Huffman cost refinement, fixed-size block splitting with a
// dynamic/fixed Huffman choice per block, palette/grey/RGB/RGBA/tRNS forms,
// and two per-row filter plans (min-sum-of-abs and min-entropy) screened by
// a fast greedy-LZ cost estimate. Deterministic: fixed work budgets, no clock,
// no randomness, no environment reads. One wall budget is shared by the whole
// set, so every search cap below is a constant, never a time cut-off.
//
// I/O contract (kit RULES): reads /input/<id>/image.png, writes
// /output/<id>/image.png (creating the directory), 8 instances per run.
// Env overrides MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR exist for local runs.

import { inflateSync, deflateSync } from 'node:zlib';
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const W = 1280;
const H = 720;
const NPIX = W * H;

// ---- checksums -----------------------------------------------------------

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32(buf, start, end) {
  let c = 0xffffffff;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function adler32(buf) {
  let a = 1, b = 0;
  const n = buf.length;
  let i = 0;
  // Adler-32 with deferred modulo, matching the zlib definition.
  for (; i + 5552 <= n; i += 5552) {
    for (let j = 0; j < 5552; j++) { a += buf[i + j]; b += a; }
    a %= 65521; b %= 65521;
  }
  for (; i < n; i++) { a += buf[i]; b += a; }
  return ((b % 65521) << 16) | (a % 65521);
}

// ---- bit writer (DEFLATE emits bits LSB-first) ---------------------------

class BitWriter {
  constructor(cap) {
    this.buf = new Uint8Array(Math.max(1024, cap));
    this.pos = 0;      // next byte to write
    this.bitBuf = 0;   // pending bits, low bits first
    this.bitCnt = 0;
  }
  grow(need) {
    if (this.pos + need + 8 > this.buf.length) {
      const nb = new Uint8Array(Math.max(this.buf.length * 2, this.pos + need + 1024));
      nb.set(this.buf.subarray(0, this.pos));
      this.buf = nb;
    }
  }
  bits(code, len) {
    this.bitBuf |= (code << this.bitCnt) >>> 0;
    this.bitCnt += len;
    while (this.bitCnt >= 8) {
      this.grow(1);
      this.buf[this.pos++] = this.bitBuf & 0xff;
      this.bitBuf >>>= 8;
      this.bitCnt -= 8;
    }
  }
  align() {
    if (this.bitCnt > 0) {
      this.grow(1);
      this.buf[this.pos++] = this.bitBuf & 0xff;
      this.bitBuf = 0; this.bitCnt = 0;
    }
  }
  bytes() { return this.buf.subarray(0, this.pos); }
}

// ---- Huffman lengths ------------------------------------------------------
// Build a Huffman tree for `freq` (Uint32Array) with every code length in
// 1..maxLen. Plain heap Huffman, then a frequency floor is raised and the
// tree rebuilt until the depth fits: a uniform distribution has depth
// ceil(log2(n)) <= 9 for our alphabets, so this always terminates, and the
// result is a genuine Huffman tree, hence Kraft-valid by construction.

function huffmanLengths(freq, maxLen) {
  const n = freq.length;
  const len = new Uint8Array(n);
  const syms = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) syms.push(i);
  if (syms.length === 0) return len;
  if (syms.length === 1) { len[syms[0]] = 1; return len; }
  let floor = 0;
  for (;;) {
    // Heap of [weight, tiebreak, nodeIndex]; nodes live in two parallel arrays.
    const w = [];       // node weight
    const left = [];    // child node or -1
    const right = [];
    const sym = [];     // leaf symbol or -1
    const heap = [];
    const push = (idx) => {
      heap.push(idx);
      let c = heap.length - 1;
      while (c > 0) {
        const p = (c - 1) >> 1;
        if (w[heap[p]] < w[heap[c]] || (w[heap[p]] === w[heap[c]] && heap[p] < heap[c])) break;
        const t = heap[p]; heap[p] = heap[c]; heap[c] = t; c = p;
      }
    };
    const pop = () => {
      const top = heap[0];
      const last = heap.pop();
      if (heap.length > 0) {
        heap[0] = last;
        let p = 0;
        for (;;) {
          const l = p * 2 + 1, r = l + 1;
          let m = p;
          if (l < heap.length && (w[heap[l]] < w[heap[m]] || (w[heap[l]] === w[heap[m]] && heap[l] < heap[m]))) m = l;
          if (r < heap.length && (w[heap[r]] < w[heap[m]] || (w[heap[r]] === w[heap[m]] && heap[r] < heap[m]))) m = r;
          if (m === p) break;
          const t = heap[p]; heap[p] = heap[m]; heap[m] = t; p = m;
        }
      }
      return top;
    };
    for (const s of syms) {
      const idx = w.length;
      w.push(Math.max(freq[s], floor)); left.push(-1); right.push(-1); sym.push(s);
      push(idx);
    }
    while (heap.length > 1) {
      const a = pop(), b = pop();
      const idx = w.length;
      w.push(w[a] + w[b]); left.push(a); right.push(b); sym.push(-1);
      push(idx);
    }
    const root = heap[0];
    len.fill(0);
    let max = 0;
    const stack = [[root, 0]];
    while (stack.length) {
      const [node, d] = stack.pop();
      if (sym[node] >= 0) { len[sym[node]] = d; if (d > max) max = d; }
      else { stack.push([left[node], d + 1]); stack.push([right[node], d + 1]); }
    }
    if (max <= maxLen) return len;
    floor = floor === 0 ? 1 : floor * 2;
  }
}

// Canonical Huffman codes from lengths: returns {codes, lens} as Uint32Arrays.
function canonicalCodes(len) {
  const n = len.length;
  const blCount = new Uint32Array(16);
  for (let i = 0; i < n; i++) blCount[len[i]]++;
  const nextCode = new Uint32Array(16);
  let code = 0;
  for (let b = 1; b < 16; b++) { code = (code + blCount[b - 1]) << 1; nextCode[b] = code; }
  const codes = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    const l = len[i];
    if (l !== 0) { codes[i] = nextCode[l]; nextCode[l]++; }
  }
  return { codes, lens: len };
}

// Reverse `len` low bits of a code (DEFLATE writes Huffman codes MSB-first
// into the LSB-first bit stream, so the code bits must be bit-reversed).
function reverseBits(code, len) {
  let r = 0;
  for (let i = 0; i < len; i++) { r = (r << 1) | (code & 1); code >>>= 1; }
  return r;
}

// ---- DEFLATE tables (RFC 1951 constants) ---------------------------------

const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXT = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXT = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

// Length symbol (0..28) for a match length 3..258, and the extra bits value.
function lengthSymbol(len) {
  let lo = 0, hi = 28;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (LEN_BASE[mid] <= len) lo = mid; else hi = mid - 1; }
  return lo;
}
function distSymbol(dist) {
  let lo = 0, hi = 29;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (DIST_BASE[mid] <= dist) lo = mid; else hi = mid - 1; }
  return lo;
}

// Fixed Huffman tables (RFC 1951 section 3.2.6).
function fixedTables() {
  const litLen = new Uint8Array(288);
  for (let i = 0; i < 144; i++) litLen[i] = 8;
  for (let i = 144; i < 256; i++) litLen[i] = 9;
  for (let i = 256; i < 280; i++) litLen[i] = 7;
  for (let i = 280; i < 288; i++) litLen[i] = 8;
  const distLen = new Uint8Array(30);
  distLen.fill(5);
  return { lit: canonicalCodes(litLen), dist: canonicalCodes(distLen) };
}
const FIXED = fixedTables();

// Order in which code-length code lengths are transmitted.
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

// A token: literals are {lit: byte}; matches are {len, dist}.
// Tokens are stored in three parallel arrays for speed:
//   tokKind: 0 = literal, 1 = match; tokA: byte or length; tokB: 0 or distance.

function countFrequencies(kind, a, b, from, to, litFreq, distFreq) {
  litFreq.fill(0); distFreq.fill(0);
  for (let i = from; i < to; i++) {
    if (kind[i] === 0) litFreq[a[i]]++;
    else { litFreq[257 + lengthSymbol(a[i])]++; distFreq[distSymbol(b[i])]++; }
  }
  litFreq[256] = 1; // end-of-block, always present
}

// Run-length encode a code-length sequence with DEFLATE symbols 16/17/18.
function rleLengths(seq) {
  const sym = [], val = [];
  let i = 0;
  while (i < seq.length) {
    const v = seq[i];
    let run = 1;
    while (i + run < seq.length && seq[i + run] === v) run++;
    const total = run;
    if (v === 0) {
      while (run >= 11) { const take = Math.min(run, 138); sym.push(18); val.push(take - 11); run -= take; }
      if (run >= 3) { sym.push(17); val.push(run - 3); run = 0; }
      while (run > 0) { sym.push(0); val.push(0); run--; }
    } else {
      sym.push(v); val.push(0); run--;
      while (run >= 3) { const take = Math.min(run, 6); sym.push(16); val.push(take - 3); run -= take; }
      while (run > 0) { sym.push(v); val.push(0); run--; }
    }
    i += total;
  }
  return { sym, val };
}

// Emit the dynamic-block header for the given lit/dist lengths.
function writeDynamicHeader(w, litLen, distLen) {
  // HLIT = (lit/len code count) - 257 = (highest used index + 1) - 257.
  let hlit = 0;
  for (let i = 286; i >= 257; i--) if (litLen[i] !== 0) { hlit = i - 256; break; }
  let hdist = 0;
  for (let i = 29; i >= 1; i--) if (distLen[i] !== 0) { hdist = i; break; }
  const nLit = hlit + 257, nDist = hdist + 1;
  const seq = new Uint8Array(nLit + nDist);
  for (let i = 0; i < nLit; i++) seq[i] = litLen[i];
  for (let i = 0; i < nDist; i++) seq[nLit + i] = distLen[i];
  const rle = rleLengths(seq);
  const clFreq = new Uint32Array(19);
  for (const s of rle.sym) clFreq[s]++;
  const clLen = huffmanLengths(clFreq, 7);
  let hclen = 18;
  for (let i = 18; i >= 4; i--) if (clLen[CL_ORDER[i]] !== 0) { hclen = i; break; }
  w.bits(2, 2);            // BTYPE = 10 (dynamic)
  w.bits(hlit, 5);
  w.bits(hdist, 5);
  // HCLEN field = (number of code-length lengths) - 4 = (hclen + 1) - 4.
  w.bits(hclen - 3, 4);
  for (let i = 0; i <= hclen; i++) w.bits(clLen[CL_ORDER[i]], 3);
  const cl = canonicalCodes(clLen);
  const CL_EXT = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 7];
  for (let k = 0; k < rle.sym.length; k++) {
    const s = rle.sym[k];
    w.bits(reverseBits(cl.codes[s], cl.lens[s]), cl.lens[s]);
    if (CL_EXT[s] > 0) w.bits(rle.val[k], CL_EXT[s]);
  }
}

// Emit tokens [from, to) with the given lit/dist canonical codes, then EOB.
function writeTokens(w, kind, a, b, from, to, lit, dist) {
  for (let i = from; i < to; i++) {
    if (kind[i] === 0) {
      const s = a[i];
      w.bits(reverseBits(lit.codes[s], lit.lens[s]), lit.lens[s]);
    } else {
      const len = a[i], d = b[i];
      const ls = lengthSymbol(len);
      const sym = 257 + ls;
      w.bits(reverseBits(lit.codes[sym], lit.lens[sym]), lit.lens[sym]);
      if (LEN_EXT[ls] > 0) w.bits(len - LEN_BASE[ls], LEN_EXT[ls]);
      const ds = distSymbol(d);
      w.bits(reverseBits(dist.codes[ds], dist.lens[ds]), dist.lens[ds]);
      if (DIST_EXT[ds] > 0) w.bits(d - DIST_BASE[ds], DIST_EXT[ds]);
    }
  }
  w.bits(reverseBits(lit.codes[256], lit.lens[256]), lit.lens[256]); // end of block
}

// Bit cost of tokens [from, to) under the given lengths (header excluded).
function tokensBitCost(kind, a, b, from, to, litLen, distLen) {
  let bits = 0;
  for (let i = from; i < to; i++) {
    if (kind[i] === 0) bits += litLen[a[i]];
    else {
      const ls = lengthSymbol(a[i]);
      const ds = distSymbol(b[i]);
      bits += litLen[257 + ls] + LEN_EXT[ls] + distLen[ds] + DIST_EXT[ds];
    }
  }
  return bits + litLen[256];
}

// ---- match finding --------------------------------------------------------
// For every position, the longest match (length, distance) in the 32 KiB
// window before it. Hash chains over 3-byte sequences; the chain is walked
// most-recent-first, so distances grow along it and the walk stops past the
// window. A candidate must beat the current best length, checked first on
// the byte that would extend it, so most candidates are rejected on one
// comparison. CHAIN_CAP and NICE_LEN are fixed work budgets (deterministic).

const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;
const CHAIN_CAP = 192;
const NICE_LEN = 128;

// For every position, the longest match (length, distance) in the 32 KiB
// window before it, plus the NEAREST match with length >= 3 (the first
// chain entry that matches): a slightly shorter near match often beats a
// long far one once distance extra bits are charged, so the DP is offered
// both. The chain walk digs deep (up to 512) while matches stay poor and
// stops early once a long one is found — the work budget stays fixed.

function findMatches(data) {
  const n = data.length;
  const lenArr = new Uint16Array(n);
  const distArr = new Int32Array(n);
  const lenArr2 = new Uint16Array(n);
  const distArr2 = new Int32Array(n);
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n);
  for (let i = 0; i + 2 < n; i++) {
    const h = (((data[i] << 10) ^ (data[i + 1] << 5) ^ data[i + 2]) * 2654435761) >>> (32 - HASH_BITS);
    prev[i] = head[h];
    head[h] = i;
    let bestLen = 0, bestDist = 0;
    let nearLen = 0, nearDist = 0;
    const maxLen = Math.min(258, n - i);
    let cand = prev[i];
    let tries = 0;
    let cap = CHAIN_CAP;
    while (cand >= 0 && tries < cap) {
      tries++;
      const dist = i - cand;
      if (dist > 32768) break;
      if (bestLen < maxLen && data[cand + bestLen] === data[i + bestLen]) {
        let l = 0;
        while (l < maxLen && data[cand + l] === data[i + l]) l++;
        if (l >= 3) {
          if (nearLen === 0) { nearLen = l; nearDist = dist; }
          if (l > bestLen) {
            bestLen = l; bestDist = dist;
            if (l >= NICE_LEN) break;
            if (l >= 32) cap = 128;
          }
        }
      }
      cand = prev[cand];
    }
    if (bestLen >= 3) { lenArr[i] = bestLen; distArr[i] = bestDist; }
    if (nearLen >= 3 && nearDist !== bestDist) { lenArr2[i] = nearLen; distArr2[i] = nearDist; }
  }
  return { lenArr, distArr, lenArr2, distArr2 };
}

// ---- optimal parse (shortest path) ----------------------------------------
// Forward DP over the byte stream. At each position the choices are: emit
// one literal, or emit a match (the longest found, its length-symbol base,
// or a 3-byte match — the cheap alternatives that can win when a long match
// is followed by a poor position). Costs are exact bit counts under the
// current Huffman lengths, so the parse is optimal for that cost model.
// Returns tokens as three parallel arrays (kind 0 literal / 1 match).

function optimalParse(data, lenArr, distArr, litCost, distCost, lenArr2, distArr2) {
  const n = data.length;
  const cost = new Float64Array(n + 1);
  cost.fill(Infinity);
  cost[0] = 0;
  const fromJ = new Int32Array(n + 1);
  const lenJ = new Uint16Array(n + 1);
  const distJ = new Int32Array(n + 1);
  // Offer one match (L bytes at distance D) to the DP: the longest, its
  // length-symbol base, and a 3-byte match — the cheap alternatives that can
  // win when a long match is followed by a poor position.
  const offerMatch = (i, c, L, D) => {
    // Full distance cost: code length AND its extra bits (up to 13).
    const dc = distCost[distSymbol(D)] + DIST_EXT[distSymbol(D)];
    const ls = lengthSymbol(L);
    const base = LEN_BASE[ls];
    const emit = (m) => {
      const s = lengthSymbol(m);
      const mc = c + litCost[257 + s] + LEN_EXT[s] + dc;
      const j = i + m;
      if (mc < cost[j]) { cost[j] = mc; fromJ[j] = i; lenJ[j] = m; distJ[j] = D; }
    };
    emit(L);
    if (base >= 3 && base < L) emit(base);
    if (L > 3) emit(3);
  };
  for (let i = 0; i < n; i++) {
    const c = cost[i];
    const ncLit = c + litCost[data[i]];
    if (ncLit < cost[i + 1]) { cost[i + 1] = ncLit; fromJ[i + 1] = i; lenJ[i + 1] = 0; }
    const L = lenArr[i];
    if (L >= 3) offerMatch(i, c, L, distArr[i]);
    const L2 = lenArr2 ? lenArr2[i] : 0;
    if (L2 >= 3) offerMatch(i, c, L2, distArr2[i]);
  }
  const kind = [], a = [], b = [];
  let j = n;
  while (j > 0) {
    const i = fromJ[j];
    if (lenJ[j] === 0) { kind.push(0); a.push(data[j - 1]); b.push(0); }
    else { kind.push(1); a.push(lenJ[j]); b.push(distJ[j]); }
    j = i;
  }
  kind.reverse(); a.reverse(); b.reverse();
  return { kind, a, b };
}

function costsFromLengths(len) {
  const c = new Float64Array(len.length);
  for (let i = 0; i < len.length; i++) c[i] = len[i];
  return c;
}

function fixedCosts() {
  const lit = new Float64Array(288);
  for (let i = 0; i < 144; i++) lit[i] = 8;
  for (let i = 144; i < 256; i++) lit[i] = 9;
  for (let i = 256; i < 280; i++) lit[i] = 7;
  for (let i = 280; i < 288; i++) lit[i] = 8;
  const dist = new Float64Array(30);
  dist.fill(5);
  return { lit, dist };
}

// ---- block splitting + emission -------------------------------------------
// Tokens are cut into blocks of at most BLOCK_INPUT input bytes; adjacent
// blocks are merged greedily when one dynamic Huffman table for the union
// beats the two separate blocks. Each block is emitted with the cheaper of
// dynamic / fixed Huffman, or stored when both lose to raw bytes.

const BLOCK_INPUT = 160000;

function encodeBlocks(tokens, data) {
  const { kind, a, b } = tokens;
  const nt = kind.length;
  // Cut into blocks by input position.
  const bounds = []; // token-index ranges [from, to)
  const inRanges = []; // input byte ranges [from, to)
  let t = 0, pos = 0;
  while (t < nt) {
    const from = t, iFrom = pos;
    let acc = 0;
    while (t < nt && acc < BLOCK_INPUT) {
      if (kind[t] === 0) { acc += 1; pos += 1; }
      else { acc += a[t]; pos += a[t]; }
      t++;
    }
    bounds.push([from, t]);
    inRanges.push([iFrom, pos]);
  }
  const litFreq = new Uint32Array(288);
  const distFreq = new Uint32Array(30);
  // Per-block analysis: frequencies, dynamic/fixed estimates, chosen mode.
  const blocks = [];
  for (let bi = 0; bi < bounds.length; bi++) {
    const [from, to] = bounds[bi];
    countFrequencies(kind, a, b, from, to, litFreq, distFreq);
    let hasMatch = false;
    for (let i = from; i < to; i++) if (kind[i] === 1) { hasMatch = true; break; }
    if (!hasMatch) distFreq[0] = 1;
    const litLen = huffmanLengths(litFreq, 15);
    const distLen = huffmanLengths(distFreq, 15);
    const dynBits = dynamicHeaderBits(litLen, distLen) + tokensBitCost(kind, a, b, from, to, litLen, distLen);
    const fixBits = 3 + tokensBitCost(kind, a, b, from, to, FIXED.lit.lens, FIXED.dist.lens);
    const rawBits = (inRanges[bi][1] - inRanges[bi][0]) * 8 + 40;
    let mode = 'dyn', bits = dynBits;
    if (fixBits < bits) { mode = 'fix'; bits = fixBits; }
    if (rawBits < bits) { mode = 'stored'; bits = rawBits; }
    blocks.push({ from, to, iFrom: inRanges[bi][0], iTo: inRanges[bi][1], litFreq: litFreq.slice(), distFreq: distFreq.slice(), litLen, distLen, mode, bits, hasMatch });
  }
  // Greedy left-to-right merge: one dynamic table for the union when cheaper.
  const merged = [];
  for (const blk of blocks) {
    if (merged.length === 0) { merged.push(blk); continue; }
    const prevB = merged[merged.length - 1];
    if (prevB.mode === 'stored' || blk.mode === 'stored') { merged.push(blk); continue; }
    const uLit = new Uint32Array(288), uDist = new Uint32Array(30);
    for (let i = 0; i < 288; i++) uLit[i] = prevB.litFreq[i] + blk.litFreq[i];
    for (let i = 0; i < 30; i++) uDist[i] = prevB.distFreq[i] + blk.distFreq[i];
    if (!prevB.hasMatch && !blk.hasMatch) uDist[0] = 1;
    const uLitLen = huffmanLengths(uLit, 15);
    const uDistLen = huffmanLengths(uDist, 15);
    const uDyn = dynamicHeaderBits(uLitLen, uDistLen) + tokensBitCost(kind, a, b, prevB.from, blk.to, uLitLen, uDistLen);
    const uFix = 3 + tokensBitCost(kind, a, b, prevB.from, blk.to, FIXED.lit.lens, FIXED.dist.lens);
    const uBits = Math.min(uDyn, uFix);
    if (uBits < prevB.bits + blk.bits) {
      merged[merged.length - 1] = {
        from: prevB.from, to: blk.to, iFrom: prevB.iFrom, iTo: blk.iTo,
        litFreq: uLit, distFreq: uDist, litLen: uLitLen, distLen: uDistLen,
        mode: uDyn <= uFix ? 'dyn' : 'fix', bits: uBits,
        hasMatch: prevB.hasMatch || blk.hasMatch,
      };
    } else merged.push(blk);
  }
  // Emit.
  const w = new BitWriter(data.length >> 2);
  for (let bi = 0; bi < merged.length; bi++) {
    const blk = merged[bi];
    const last = bi === merged.length - 1 ? 1 : 0;
    if (blk.mode === 'stored') {
      w.bits(last, 1);
      w.bits(0, 2);
      w.align();
      const chunk = data.subarray(blk.iFrom, blk.iTo);
      const len = chunk.length;
      w.grow(len + 4);
      w.buf[w.pos++] = len & 0xff; w.buf[w.pos++] = (len >>> 8) & 0xff;
      w.buf[w.pos++] = (~len) & 0xff; w.buf[w.pos++] = ((~len) >>> 8) & 0xff;
      w.buf.set(chunk, w.pos); w.pos += len;
    } else if (blk.mode === 'fix') {
      w.bits(last, 1);
      w.bits(1, 2);
      writeTokens(w, kind, a, b, blk.from, blk.to, FIXED.lit, FIXED.dist);
    } else {
      w.bits(last, 1);
      writeDynamicHeader(w, blk.litLen, blk.distLen);
      const lit = canonicalCodes(blk.litLen);
      const dist = canonicalCodes(blk.distLen);
      writeTokens(w, kind, a, b, blk.from, blk.to, lit, dist);
    }
  }
  w.align();
  return w.bytes();
}

// Exact bit cost of a dynamic header for the given lengths.
function dynamicHeaderBits(litLen, distLen) {
  const w = new BitWriter(1024);
  w.bits(0, 1); // placeholder BFINAL, counted the same either way
  writeDynamicHeader(w, litLen, distLen);
  w.align();
  return w.pos * 8;
}

// ---- whole-stream encoder -------------------------------------------------
// Match finding once, DP parse under fixed costs, one refinement round under
// a dynamic Huffman built from the first parse's tokens, then block-split
// emission. Deterministic throughout.

function encodeStream(data) {
  const { lenArr, distArr, lenArr2, distArr2 } = findMatches(data);
  const fc = fixedCosts();
  let tokens = optimalParse(data, lenArr, distArr, fc.lit, fc.dist, lenArr2, distArr2);
  // Two refinement rounds: re-fit the dynamic Huffman code to the previous
  // parse's tokens and re-parse. Each round moves the parse closer to the
  // code the tokens will actually be written with (zopfli iterates this
  // many more times; two rounds is the fixed-work sweet spot here).
  for (let round = 0; round < 2; round++) {
    const litFreq = new Uint32Array(288);
    const distFreq = new Uint32Array(30);
    countFrequencies(tokens.kind, tokens.a, tokens.b, 0, tokens.kind.length, litFreq, distFreq);
    let hasMatch = false;
    for (let i = 0; i < tokens.kind.length; i++) if (tokens.kind[i] === 1) { hasMatch = true; break; }
    if (!hasMatch) distFreq[0] = 1;
    const litLen = huffmanLengths(litFreq, 15);
    const distLen = huffmanLengths(distFreq, 15);
    tokens = optimalParse(data, lenArr, distArr, costsFromLengths(litLen), costsFromLengths(distLen), lenArr2, distArr2);
  }
  return encodeBlocks(tokens, data);
}

// Greedy-LZ cost estimate with a per-block breakdown. One hash-chain pass
// (chain cap 32) collects token frequencies per block; each block's bit cost
// is then scored under the Huffman code implied by the GLOBAL frequencies,
// plus a header allowance on the total. The total ranks forms and plans;
// the per-block costs drive plan recombination (each block takes its
// cheapest plan). Far closer to the real encoder's size than fixed Huffman
// costs, so it ranks plans correctly.
function estimateCostBlocks(data, blockBytes) {
  const n = data.length;
  const nBlocks = Math.max(1, Math.ceil(n / blockBytes));
  const litBlock = new Uint32Array(nBlocks * 288);
  const distBlock = new Uint32Array(nBlocks * 30);
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n);
  let i = 0;
  while (i < n) {
    const b = (i / blockBytes) | 0;
    if (i + 2 >= n) { litBlock[b * 288 + data[i]]++; i++; continue; }
    const h = (((data[i] << 10) ^ (data[i + 1] << 5) ^ data[i + 2]) * 2654435761) >>> (32 - HASH_BITS);
    let bestLen = 0, bestDist = 0;
    const maxLen = Math.min(258, n - i);
    let cand = head[h];
    let tries = 0;
    // Chain cap 32 (not 8): with only 8 the walk never reaches the
    // row-stride match one row back on unfiltered data, where the same
    // triple recurs every few bytes, and fixed-None plans are then scored
    // ~30% worse than they really are.
    while (cand >= 0 && tries < 32) {
      tries++;
      const dist = i - cand;
      if (dist > 32768) break;
      if (bestLen < maxLen && data[cand + bestLen] === data[i + bestLen]) {
        let l = 0;
        while (l < maxLen && data[cand + l] === data[i + l]) l++;
        if (l > bestLen) { bestLen = l; bestDist = dist; if (l >= 32) break; }
      }
      cand = prev[cand];
    }
    prev[i] = head[h];
    head[h] = i;
    if (bestLen >= 3) {
      litBlock[b * 288 + 257 + lengthSymbol(bestLen)]++;
      distBlock[b * 30 + distSymbol(bestDist)]++;
      for (let k = 1; k < bestLen; k++) {
        const j = i + k;
        if (j + 2 < n) {
          const hj = (((data[j] << 10) ^ (data[j + 1] << 5) ^ data[j + 2]) * 2654435761) >>> (32 - HASH_BITS);
          prev[j] = head[hj];
          head[hj] = j;
        }
      }
      i += bestLen;
    } else {
      litBlock[b * 288 + data[i]]++;
      i++;
    }
  }
  const litFreq = new Uint32Array(288);
  const distFreq = new Uint32Array(30);
  for (let b = 0; b < nBlocks; b++) {
    for (let s = 0; s < 288; s++) litFreq[s] += litBlock[b * 288 + s];
    for (let s = 0; s < 30; s++) distFreq[s] += distBlock[b * 30 + s];
  }
  litFreq[256] = 1;
  const litLen = huffmanLengths(litFreq, 15);
  const distLen = huffmanLengths(distFreq, 15);
  const perBlock = new Float64Array(nBlocks);
  for (let b = 0; b < nBlocks; b++) {
    let bits = 0;
    for (let s = 0; s < 288; s++) bits += litBlock[b * 288 + s] * litLen[s];
    // Length-symbol extra bits: only symbols 257..285 exist (LEN_EXT has 29
    // entries); reading past it would multiply by undefined and poison the sum.
    for (let s = 257; s <= 285; s++) bits += litBlock[b * 288 + s] * LEN_EXT[s - 257];
    for (let s = 0; s < 30; s++) bits += distBlock[b * 30 + s] * (distLen[s] + DIST_EXT[s]);
    perBlock[b] = bits / 8;
  }
  let total = 120; // header allowance
  for (let b = 0; b < nBlocks; b++) total += perBlock[b];
  return { total, perBlock };
}

function estimateCost(data) { return estimateCostBlocks(data, data.length).total; }

// ---- PNG decoding ---------------------------------------------------------
// The kit's input is a stored RGBA PNG (colour type 6, rows unfiltered), but
// the decoder below handles every filter type and colour type 6 input, so a
// differently-packed input still decodes.

function decodePng(buf) {
  if (buf.length < 8 || buf[0] !== 0x89 || buf[1] !== 0x50 || buf[2] !== 0x4e || buf[3] !== 0x47) {
    throw new Error('not a PNG');
  }
  let off = 8, w = 0, h = 0, bitDepth = 0, colorType = 0;
  const idat = [];
  while (off + 8 <= buf.length) {
    const len = (buf[off] << 24) | (buf[off + 1] << 16) | (buf[off + 2] << 8) | buf[off + 3];
    const type = String.fromCharCode(buf[off + 4], buf[off + 5], buf[off + 6], buf[off + 7]);
    const dataStart = off + 8;
    if (type === 'IHDR') {
      w = (buf[dataStart] << 24) | (buf[dataStart + 1] << 16) | (buf[dataStart + 2] << 8) | buf[dataStart + 3];
      h = (buf[dataStart + 4] << 24) | (buf[dataStart + 5] << 16) | (buf[dataStart + 6] << 8) | buf[dataStart + 7];
      bitDepth = buf[dataStart + 8];
      colorType = buf[dataStart + 9];
    } else if (type === 'IDAT') {
      idat.push(buf.subarray(dataStart, dataStart + len));
    } else if (type === 'IEND') break;
    off = dataStart + len + 4;
  }
  if (w !== W || h !== H || bitDepth !== 8 || colorType !== 6) {
    throw new Error(`unexpected PNG: ${w}x${h} depth ${bitDepth} type ${colorType}`);
  }
  const total = idat.reduce((s, c) => s + c.length, 0);
  const z = new Uint8Array(total);
  let p = 0;
  for (const c of idat) { z.set(c, p); p += c.length; }
  const raw = inflateSync(z);
  const rowBytes = W * 4;
  const rgba = new Uint8Array(NPIX * 4);
  let src = 0;
  for (let y = 0; y < H; y++) {
    const f = raw[src++];
    const row = raw.subarray(src, src + rowBytes);
    src += rowBytes;
    const out = rgba.subarray(y * rowBytes, (y + 1) * rowBytes);
    const prev = y === 0 ? null : rgba.subarray((y - 1) * rowBytes, y * rowBytes);
    unfilterRow(f, row, prev, out, 4);
  }
  return rgba;
}

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

function unfilterRow(f, row, prev, out, bpp) {
  const n = row.length;
  if (f === 0) { out.set(row); return; }
  if (f === 1) {
    for (let i = 0; i < n; i++) {
      const left = i >= bpp ? out[i - bpp] : 0;
      out[i] = (row[i] + left) & 0xff;
    }
  } else if (f === 2) {
    for (let i = 0; i < n; i++) {
      const up = prev ? prev[i] : 0;
      out[i] = (row[i] + up) & 0xff;
    }
  } else if (f === 3) {
    for (let i = 0; i < n; i++) {
      const left = i >= bpp ? out[i - bpp] : 0;
      const up = prev ? prev[i] : 0;
      out[i] = (row[i] + ((left + up) >> 1)) & 0xff;
    }
  } else if (f === 4) {
    for (let i = 0; i < n; i++) {
      const left = i >= bpp ? out[i - bpp] : 0;
      const up = prev ? prev[i] : 0;
      const upLeft = (i >= bpp && prev) ? prev[i - bpp] : 0;
      out[i] = (row[i] + paeth(left, up, upLeft)) & 0xff;
    }
  } else throw new Error(`bad filter ${f}`);
}

// Filter one row with filter f (0..4) into `out` (same length as row).
function filterRow(f, row, prev, out, bpp) {
  const n = row.length;
  if (f === 0) { out.set(row); return; }
  if (f === 1) {
    for (let i = 0; i < n; i++) {
      const left = i >= bpp ? row[i - bpp] : 0;
      out[i] = (row[i] - left) & 0xff;
    }
  } else if (f === 2) {
    for (let i = 0; i < n; i++) {
      const up = prev ? prev[i] : 0;
      out[i] = (row[i] - up) & 0xff;
    }
  } else if (f === 3) {
    for (let i = 0; i < n; i++) {
      const left = i >= bpp ? row[i - bpp] : 0;
      const up = prev ? prev[i] : 0;
      out[i] = (row[i] - ((left + up) >> 1)) & 0xff;
    }
  } else {
    for (let i = 0; i < n; i++) {
      const left = i >= bpp ? row[i - bpp] : 0;
      const up = prev ? prev[i] : 0;
      const upLeft = (i >= bpp && prev) ? prev[i - bpp] : 0;
      out[i] = (row[i] - paeth(left, up, upLeft)) & 0xff;
    }
  }
}

// Signed byte value, for the minimum-sum heuristic (PNG spec section 12.8).
function signedByte(b) { return b < 128 ? b : b - 256; }

// ---- image analysis -------------------------------------------------------
// One pass: opaque?, grey?, distinct colours (up to 256, with counts),
// the single transparent key value if the image has one.

function analyse(rgba) {
  let opaque = true, grey = true;
  const counts = new Map();
  let many = false;
  for (let d = 0; d < rgba.length; d += 4) {
    const r = rgba[d], g = rgba[d + 1], b = rgba[d + 2], a = rgba[d + 3];
    if (a !== 255) opaque = false;
    if (r !== g || r !== b) grey = false;
    if (!many) {
      const key = ((r << 24) | (g << 16) | (b << 8) | a) >>> 0;
      const k = counts.get(key);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(key, 1);
      } else counts.set(key, k + 1);
    }
  }
  let colours = null;
  if (!many) {
    colours = [];
    for (const [key, count] of counts) {
      colours.push({
        r: (key >>> 24) & 0xff, g: (key >>> 16) & 0xff,
        b: (key >>> 8) & 0xff, a: key & 0xff, count,
      });
    }
  }
  // Single transparent value (grey or RGB) usable as a tRNS key.
  let tKey = -1, tKeyOk = true;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) { tKeyOk = false; break; }
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (tKey === -1) tKey = v;
    else if (tKey !== v) { tKeyOk = false; break; }
  }
  if (tKeyOk && tKey !== -1) {
    for (let d = 0; d < rgba.length; d += 4) {
      if (rgba[d + 3] !== 255) continue;
      const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
      if (v === tKey) { tKeyOk = false; break; }
    }
  }
  return { opaque, grey, colours, tKey: tKeyOk ? tKey : -1 };
}

// ---- colour forms ---------------------------------------------------------
// A form: { colorType, ch, samples (Uint8Array, no filter bytes),
//           plte (Uint8Array|null), trns (Uint8Array|null), overhead (bytes
//           of PLTE+tRNS+IHDR chunk framing, for screening) }.

function buildForms(rgba, info) {
  const forms = [];
  const n = NPIX;
  // RGBA (always available).
  forms.push({ name: 'rgba', colorType: 6, ch: 4, samples: rgba, plte: null, trns: null, overhead: 0 });
  if (info.opaque) {
    const rgb = new Uint8Array(n * 3);
    for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += 3) {
      rgb[s] = rgba[d]; rgb[s + 1] = rgba[d + 1]; rgb[s + 2] = rgba[d + 2];
    }
    forms.push({ name: 'rgb', colorType: 2, ch: 3, samples: rgb, plte: null, trns: null, overhead: 0 });
  }
  if (info.grey) {
    const g = new Uint8Array(n);
    for (let i = 0, d = 0; i < n; i++, d += 4) g[i] = rgba[d];
    forms.push({ name: 'grey', colorType: 0, ch: 1, samples: g, plte: null, trns: null, overhead: 0 });
    const ga = new Uint8Array(n * 2);
    for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += 2) { ga[s] = rgba[d]; ga[s + 1] = rgba[d + 3]; }
    forms.push({ name: 'greyalpha', colorType: 4, ch: 2, samples: ga, plte: null, trns: null, overhead: 0 });
  }
  if (info.tKey !== -1) {
    // tRNS key form: drop the alpha channel entirely.
    if (info.grey) {
      const g = new Uint8Array(n);
      for (let i = 0, d = 0; i < n; i++, d += 4) g[i] = rgba[d];
      const trns = new Uint8Array(2);
      trns[0] = (info.tKey >>> 8) & 0xff; trns[1] = info.tKey & 0xff;
      forms.push({ name: 'grey-trns', colorType: 0, ch: 1, samples: g, plte: null, trns, overhead: 14 });
    } else {
      const rgb = new Uint8Array(n * 3);
      for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += 3) {
        rgb[s] = rgba[d]; rgb[s + 1] = rgba[d + 1]; rgb[s + 2] = rgba[d + 2];
      }
      const trns = new Uint8Array(6);
      trns[0] = 0; trns[1] = (info.tKey >>> 16) & 0xff;
      trns[2] = 0; trns[3] = (info.tKey >>> 8) & 0xff;
      trns[4] = 0; trns[5] = info.tKey & 0xff;
      forms.push({ name: 'rgb-trns', colorType: 2, ch: 3, samples: rgb, plte: null, trns, overhead: 18 });
    }
  }
  if (info.colours) {
    // Palette, two orders: transparent entries first (short tRNS), then by
    // count desc; and by luminance ascending. Index samples are built once
    // per order via a lookup table from the 32-bit colour key.
    const orders = [];
    const byCount = info.colours.slice().sort((x, y) => {
      const tx = x.a === 0 ? 0 : 1, ty = y.a === 0 ? 0 : 1;
      if (tx !== ty) return tx - ty;
      return y.count - x.count;
    });
    orders.push(['pal-count', byCount]);
    const lum = (c) => 0.299 * c.r + 0.587 * c.g + 0.114 * c.b;
    orders.push(['pal-lum', info.colours.slice().sort((x, y) => lum(x) - lum(y) || y.count - x.count)]);
    for (const [name, order] of orders) {
      const lut = new Map();
      const plte = new Uint8Array(order.length * 3);
      const trnsFull = new Uint8Array(order.length);
      let lastOpaque = -1;
      for (let i = 0; i < order.length; i++) {
        const c = order[i];
        lut.set(((c.r << 24) | (c.g << 16) | (c.b << 8) | c.a) >>> 0, i);
        plte[i * 3] = c.r; plte[i * 3 + 1] = c.g; plte[i * 3 + 2] = c.b;
        trnsFull[i] = c.a;
        if (c.a !== 255) lastOpaque = i;
      }
      const trns = lastOpaque >= 0 ? trnsFull.subarray(0, lastOpaque + 1) : null;
      const idx = new Uint8Array(n);
      for (let i = 0, d = 0; i < n; i++, d += 4) {
        const key = ((rgba[d] << 24) | (rgba[d + 1] << 16) | (rgba[d + 2] << 8) | rgba[d + 3]) >>> 0;
        idx[i] = lut.get(key);
      }
      const overhead = 12 + plte.length + (trns ? 12 + trns.length : 0);
      forms.push({ name, colorType: 3, ch: 1, samples: idx, plte, trns, overhead });
    }
  }
  return forms;
}

// ---- filter plans ---------------------------------------------------------
// Two per-row plans: 'msad' picks the filter minimising the sum of absolute
// signed filtered bytes (PNG spec 12.8); 'entropy' picks the filter whose
// row histogram has the lowest estimated bit cost. The winning form is
// screened under both plans and the better kept (dual-plan recombination,
// light form: the whole stream comes from one plan; per-block recombination
// would cost a second full deflate pass per block).

const LOGTAB = (() => {
  const t = new Float64Array(65536);
  for (let i = 1; i < 65536; i++) t[i] = Math.log2(i);
  return t;
})();

function buildFiltered(samples, ch, plan) {
  const rowBytes = W * ch;
  const out = new Uint8Array(H * (rowBytes + 1));
  const tmp = new Uint8Array(rowBytes);
  const hist = new Uint32Array(256);
  let o = 0;
  for (let y = 0; y < H; y++) {
    const row = samples.subarray(y * rowBytes, (y + 1) * rowBytes);
    const prev = y === 0 ? null : samples.subarray((y - 1) * rowBytes, y * rowBytes);
    let bestF = 0, bestScore = Infinity;
    for (let f = 0; f < 5; f++) {
      filterRow(f, row, prev, tmp, ch);
      let score;
      if (plan === 'msad') {
        let s = 0;
        for (let i = 0; i < rowBytes; i++) s += Math.abs(signedByte(tmp[i]));
        score = s;
      } else {
        hist.fill(0);
        for (let i = 0; i < rowBytes; i++) hist[tmp[i]]++;
        let s = 0;
        for (let v = 0; v < 256; v++) { const c = hist[v]; if (c) s -= c * LOGTAB[c]; }
        score = s;
      }
      if (score < bestScore) { bestScore = score; bestF = f; }
    }
    filterRow(bestF, row, prev, tmp, ch);
    out[o++] = bestF;
    out.set(tmp, o); o += rowBytes;
  }
  return out;
}

// ---- PNG writing ----------------------------------------------------------

function pngChunk(type, data) {
  const out = new Uint8Array(12 + data.length);
  out[0] = (data.length >>> 24) & 0xff;
  out[1] = (data.length >>> 16) & 0xff;
  out[2] = (data.length >>> 8) & 0xff;
  out[3] = data.length & 0xff;
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  const crc = crc32(out, 4, 8 + data.length);
  out[8 + data.length] = (crc >>> 24) & 0xff;
  out[9 + data.length] = (crc >>> 16) & 0xff;
  out[10 + data.length] = (crc >>> 8) & 0xff;
  out[11 + data.length] = crc & 0xff;
  return out;
}

function writePng(form, rawDeflate, filtered) {
  const z = new Uint8Array(rawDeflate.length + 6);
  z[0] = 0x78; z[1] = 0x9c;
  z.set(rawDeflate, 2);
  const ad = adler32(filtered);
  const o = 2 + rawDeflate.length;
  z[o] = (ad >>> 24) & 0xff; z[o + 1] = (ad >>> 16) & 0xff;
  z[o + 2] = (ad >>> 8) & 0xff; z[o + 3] = ad & 0xff;
  const ihdr = new Uint8Array(13);
  ihdr[0] = (W >>> 24) & 0xff; ihdr[1] = (W >>> 16) & 0xff;
  ihdr[2] = (W >>> 8) & 0xff; ihdr[3] = W & 0xff;
  ihdr[4] = (H >>> 24) & 0xff; ihdr[5] = (H >>> 16) & 0xff;
  ihdr[6] = (H >>> 8) & 0xff; ihdr[7] = H & 0xff;
  ihdr[8] = 8; ihdr[9] = form.colorType; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
  const parts = [new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), pngChunk('IHDR', ihdr)];
  if (form.plte) parts.push(pngChunk('PLTE', form.plte));
  if (form.trns) parts.push(pngChunk('tRNS', form.trns));
  parts.push(pngChunk('IDAT', z));
  parts.push(pngChunk('IEND', new Uint8Array(0)));
  const total = parts.reduce((s, p) => s + p.length, 0);
  const out = new Uint8Array(total);
  let p = 0;
  for (const part of parts) { out.set(part, p); p += part.length; }
  return out;
}

// ---- general PNG decoder (self-check only) --------------------------------
// Decodes any checker-accepted PNG (types 0/2/3/4/6, depth 8) back to RGBA.

function decodePngAny(buf) {
  if (buf.length < 8 || buf[0] !== 0x89) throw new Error('not a PNG');
  let off = 8, w = 0, h = 0, bitDepth = 0, colorType = 0;
  let plte = null, trns = null;
  const idat = [];
  while (off + 8 <= buf.length) {
    const len = (buf[off] << 24) | (buf[off + 1] << 16) | (buf[off + 2] << 8) | buf[off + 3];
    const type = String.fromCharCode(buf[off + 4], buf[off + 5], buf[off + 6], buf[off + 7]);
    const ds = off + 8;
    if (type === 'IHDR') {
      w = (buf[ds] << 24) | (buf[ds + 1] << 16) | (buf[ds + 2] << 8) | buf[ds + 3];
      h = (buf[ds + 4] << 24) | (buf[ds + 5] << 16) | (buf[ds + 6] << 8) | buf[ds + 7];
      bitDepth = buf[ds + 8]; colorType = buf[ds + 9];
    } else if (type === 'PLTE') plte = buf.subarray(ds, ds + len);
    else if (type === 'tRNS') trns = buf.subarray(ds, ds + len);
    else if (type === 'IDAT') idat.push(buf.subarray(ds, ds + len));
    else if (type === 'IEND') break;
    off = ds + len + 4;
  }
  if (w !== W || h !== H || bitDepth !== 8) throw new Error('bad IHDR in output');
  const ch = colorType === 0 ? 1 : colorType === 2 ? 3 : colorType === 3 ? 1 : colorType === 4 ? 2 : 4;
  const total = idat.reduce((s, c) => s + c.length, 0);
  const z = new Uint8Array(total);
  let p = 0;
  for (const c of idat) { z.set(c, p); p += c.length; }
  const raw = inflateSync(z);
  const rowBytes = W * ch;
  const rgba = new Uint8Array(NPIX * 4);
  const rowBuf = new Uint8Array(rowBytes);
  let src = 0;
  let prevRow = null;
  for (let y = 0; y < H; y++) {
    const f = raw[src++];
    const row = raw.subarray(src, src + rowBytes);
    src += rowBytes;
    unfilterRow(f, row, prevRow, rowBuf, ch);
    prevRow = rowBuf.slice();
    const orow = rgba.subarray(y * W * 4, (y + 1) * W * 4);
    if (colorType === 6) orow.set(rowBuf);
    else if (colorType === 2) {
      for (let i = 0, d = 0, s = 0; i < W; i++, d += 3, s += 4) {
        orow[s] = rowBuf[d]; orow[s + 1] = rowBuf[d + 1]; orow[s + 2] = rowBuf[d + 2];
        orow[s + 3] = trns && rowBuf[d] === trns[1] && rowBuf[d + 1] === trns[3] && rowBuf[d + 2] === trns[5] ? 0 : 255;
      }
    } else if (colorType === 0) {
      for (let i = 0, s = 0; i < W; i++, s += 4) {
        const g = rowBuf[i];
        orow[s] = g; orow[s + 1] = g; orow[s + 2] = g;
        orow[s + 3] = trns && g === trns[1] ? 0 : 255;
      }
    } else if (colorType === 4) {
      for (let i = 0, d = 0, s = 0; i < W; i++, d += 2, s += 4) {
        const g = rowBuf[d];
        orow[s] = g; orow[s + 1] = g; orow[s + 2] = g; orow[s + 3] = rowBuf[d + 1];
      }
    } else if (colorType === 3) {
      if (!plte) throw new Error('palette without PLTE');
      for (let i = 0, s = 0; i < W; i++, s += 4) {
        const idx = rowBuf[i] * 3;
        orow[s] = plte[idx]; orow[s + 1] = plte[idx + 1]; orow[s + 2] = plte[idx + 2];
        orow[s + 3] = trns && rowBuf[i] < trns.length ? trns[rowBuf[i]] : 255;
      }
    } else throw new Error(`unsupported colour type ${colorType}`);
  }
  return rgba;
}

// ---- per-instance pipeline ------------------------------------------------

// One fixed filter for every row (filter 0 = none is often the best plan
// on flat/UI screenshots: unfiltered rows keep the exact repeats that LZ77
// exploits, while adaptive filters can destroy them).
function buildFixedFiltered(samples, ch, f) {
  const rowBytes = W * ch;
  const out = new Uint8Array(H * (rowBytes + 1));
  const tmp = new Uint8Array(rowBytes);
  let o = 0;
  for (let y = 0; y < H; y++) {
    const row = samples.subarray(y * rowBytes, (y + 1) * rowBytes);
    const prev = y === 0 ? null : samples.subarray((y - 1) * rowBytes, y * rowBytes);
    filterRow(f, row, prev, tmp, ch);
    out[o++] = f;
    out.set(tmp, o); o += rowBytes;
  }
  return out;
}

function encodeImage(rgba) {
  const info = analyse(rgba);
  const forms = buildForms(rgba, info);
  // Stage 1: pick the colour form by its min-sum plan's estimated cost.
  let best = null;
  for (const form of forms) {
    const stream = buildFiltered(form.samples, form.ch, 'msad');
    const est = estimateCost(stream) + form.overhead + 60;
    if (!best || est < best.est) best = { form, stream, est, plan: 'msad' };
  }
  // Stage 2: every filter plan for the winning form, with per-block costs.
  // Fixed-None wins on flat/UI images, adaptive wins on gradients and
  // photo-like patches; the estimate picks per image and per block.
  const rowBytes = W * best.form.ch;
  const blockBytes = 40 * (rowBytes + 1);
  const planList = [];
  planList.push({ name: 'msad', stream: best.stream, est: estimateCostBlocks(best.stream, blockBytes) });
  planList.push({ name: 'entropy', stream: buildFiltered(best.form.samples, best.form.ch, 'entropy'), est: null });
  for (let f = 0; f < 5; f++) planList.push({ name: 'fixed' + f, stream: buildFixedFiltered(best.form.samples, best.form.ch, f), est: null });
  for (let pi = 1; pi < planList.length; pi++) planList[pi].est = estimateCostBlocks(planList[pi].stream, blockBytes);
  let bestPlan = planList[0];
  for (const p of planList) if (p.est.total < bestPlan.est.total) bestPlan = p;
  // Stage 3: recombine — each 40-row block takes its cheapest plan. Rows
  // are filter-encoded against the true previous sample row, so mixing plans
  // across blocks stays exactly decodable; only match context at the
  // boundaries changes. Use the recombined stream only when its estimated
  // total beats the best single plan by more than 2%.
  const nBlocks = bestPlan.est.perBlock.length;
  let recombTotal = 120;
  const blockPlan = new Array(nBlocks);
  for (let b = 0; b < nBlocks; b++) {
    let bi = 0;
    for (let pi = 1; pi < planList.length; pi++) if (planList[pi].est.perBlock[b] < planList[bi].est.perBlock[b]) bi = pi;
    blockPlan[b] = bi;
    recombTotal += planList[bi].est.perBlock[b];
  }
  let stream, plan;
  if (recombTotal < bestPlan.est.total * 0.98) {
    stream = new Uint8Array(bestPlan.stream.length);
    for (let b = 0; b < nBlocks; b++) {
      const from = b * blockBytes;
      const to = Math.min((b + 1) * blockBytes, stream.length);
      stream.set(planList[blockPlan[b]].stream.subarray(from, to), from);
    }
    plan = 'recomb';
  } else {
    stream = bestPlan.stream;
    plan = bestPlan.name;
  }
  const raw = encodeStream(stream);
  const png = writePng(best.form, raw, stream);
  return { png, form: best.form.name, plan, bytes: png.length };
}

// Fallback: fixed Paeth + zlib level 9, always valid, always beats nothing.
// Used when the optimal path throws or the self-check fails.
function fallbackPng(rgba) {
  const rowBytes = W * 4;
  const stream = new Uint8Array(H * (rowBytes + 1));
  const tmp = new Uint8Array(rowBytes);
  let o = 0;
  for (let y = 0; y < H; y++) {
    const row = rgba.subarray(y * rowBytes, (y + 1) * rowBytes);
    const prev = y === 0 ? null : rgba.subarray((y - 1) * rowBytes, y * rowBytes);
    filterRow(4, row, prev, tmp, 4);
    stream[o++] = 4;
    stream.set(tmp, o); o += rowBytes;
  }
  const z = deflateSync(stream, { level: 9 });
  const raw = z.subarray(2, z.length - 4);
  return writePng({ colorType: 6, ch: 4, plte: null, trns: null }, raw, stream);
}

function pixelsEqual(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

// ---- main -----------------------------------------------------------------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const inFile = join(I, id, 'image.png');
  const outDir = join(O, id);
  mkdirSync(outDir, { recursive: true });
  const outFile = join(outDir, 'image.png');
  let done = false;
  try {
    const inputBytes = readFileSync(inFile);
    const rgba = decodePng(new Uint8Array(inputBytes));
    let png = null;
    try {
      const r = encodeImage(rgba);
      if (pixelsEqual(decodePngAny(r.png), rgba)) {
        png = r.png;
        console.error(`${id}: ${r.form}/${r.plan} ${r.bytes} bytes`);
      } else {
        console.error(`${id}: self-check mismatch, fallback`);
      }
    } catch (e) {
      console.error(`${id}: encoder failed (${e && e.message}), fallback`);
    }
    if (!png) {
      try { png = fallbackPng(rgba); }
      catch (e2) { console.error(`${id}: fallback failed (${e2 && e2.message}), copying input`); }
    }
    if (png) writeFileSync(outFile, png);
    else writeFileSync(outFile, inputBytes); // input itself is a valid exact PNG
    done = true;
  } catch (e) {
    console.error(`${id}: FATAL (${e && e.message}), copying input`);
    try {
      const inputBytes = readFileSync(inFile);
      writeFileSync(outFile, inputBytes);
      done = true;
    } catch (e2) { console.error(`${id}: cannot even copy input: ${e2 && e2.message}`); }
  }
  if (!done) console.error(`${id}: NO OUTPUT WRITTEN`);
}
