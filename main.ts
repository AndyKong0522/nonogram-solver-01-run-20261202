import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

interface Puzzle {
  width: number;
  height: number;
  rows: Int32Array[];
  cols: Int32Array[];
}

interface SearchConfig {
  damp: number;
  temp: number;
  stages: number[];
  stepIt: number;
  batch: number;
  btCap: number;
  colFirst: boolean;
  seed: number;
  useAgree: boolean;
  freezeT: number;
}

function parseClue(line: string): Int32Array {
  const s = line.trim();
  if (s === '' || s === '0') return new Int32Array(0);
  const parts = s.split(/\s+/);
  const out = new Int32Array(parts.length);
  for (let i = 0; i < parts.length; i++) out[i] = Number(parts[i]);
  return out;
}

function parsePuzzle(text: string): Puzzle {
  const raw = text.trim().split(/\r?\n/);
  const [wStr, hStr] = raw[0]!.trim().split(/\s+/);
  const width = Number(wStr);
  const height = Number(hStr);
  const rows: Int32Array[] = new Array(height);
  const cols: Int32Array[] = new Array(width);
  for (let r = 0; r < height; r++) rows[r] = parseClue(raw[1 + r]!);
  for (let c = 0; c < width; c++) cols[c] = parseClue(raw[1 + height + c]!);
  return { width, height, rows, cols };
}

class NonogramSolver {
  readonly W: number;
  readonly H: number;
  readonly N: number;
  readonly numLines: number;

  // 1 = EMPTY ('.'), 2 = FILLED ('#'), 3 = UNKNOWN
  readonly grid: Uint8Array;
  readonly trail: Int32Array;
  trailLen = 0;

  readonly cellRow: Uint8Array;
  readonly cellCol: Uint8Array;

  readonly lineLen: Int32Array;
  readonly lineStart: Int32Array;
  readonly lineStep: Int32Array;
  readonly lineClue: Int32Array[];
  readonly lineMinI: Int32Array[];
  readonly lineSlack: Int32Array;
  readonly lineSum: Int32Array;
  readonly lineCost: Int32Array;
  readonly lineUnk: Int32Array;

  // Min-heap priority queue of dirty lines
  readonly inQueue: Uint8Array;
  readonly heapLine: Int32Array;
  readonly heapKey: Int32Array;
  heapSize = 0;

  // Scratch buffers for exact line DP
  readonly cellBuf: Uint8Array;
  readonly prefEmpty: Int32Array;
  readonly dpF: Uint8Array;
  readonly sMin: Int32Array;
  readonly sMax: Int32Array;
  curB: Uint8Array;
  prevB: Uint8Array;
  readonly canEmpty: Uint8Array;
  readonly fillDiff: Int32Array;

  // Scratch buffers for log-odds Sum-Product BP
  readonly cntF: Float64Array;
  cntB1: Float64Array;
  cntB2: Float64Array;
  readonly rowScale: Float64Array;
  readonly w0: Float64Array;
  readonly w1: Float64Array;
  readonly fillP: Float64Array;
  readonly emptyP: Float64Array;
  readonly llrR: Float64Array;
  readonly llrC: Float64Array;
  readonly llrTot: Float64Array;
  readonly candBuf: Uint8Array;
  readonly lineOk: Uint8Array;

  // Scratch buffers for exact both-ways probing
  readonly probeStamp: Int32Array;
  readonly probeVal: Uint8Array;
  stampCounter = 0;
  readonly commonCells: Int32Array;
  readonly commonVals: Uint8Array;

  // Iterative DFS stacks (eliminates JS recursion depth risk)
  readonly smallCell: Int32Array;
  readonly smallVal: Uint8Array;
  readonly smallBase: Int32Array;
  readonly smallPhase: Uint8Array;
  readonly decDepth: Int32Array;
  readonly decCell: Int32Array;
  readonly decVal: Uint8Array;
  readonly decBase: Int32Array;
  readonly decPhase: Uint8Array;

  // Deterministic work budgeting
  workUnits = 0;
  readonly maxWork: number;
  curBudgetCap = 0;
  btLeft = 0;
  smallBt = 0;
  curCfg: SearchConfig | null = null;

  constructor(puzzle: Puzzle, maxWorkOverride?: number) {
    const W = puzzle.width;
    const H = puzzle.height;
    const N = W * H;
    const numLines = H + W;
    this.W = W;
    this.H = H;
    this.N = N;
    this.numLines = numLines;

    this.grid = new Uint8Array(N);
    this.grid.fill(3);
    this.trail = new Int32Array(N);

    this.cellRow = new Uint8Array(N);
    this.cellCol = new Uint8Array(N);
    for (let r = 0; r < H; r++) {
      const base = r * W;
      for (let c = 0; c < W; c++) {
        this.cellRow[base + c] = r;
        this.cellCol[base + c] = c;
      }
    }

    this.lineLen = new Int32Array(numLines);
    this.lineStart = new Int32Array(numLines);
    this.lineStep = new Int32Array(numLines);
    this.lineClue = new Array(numLines);
    this.lineMinI = new Array(numLines);
    this.lineSlack = new Int32Array(numLines);
    this.lineSum = new Int32Array(numLines);
    this.lineCost = new Int32Array(numLines);
    this.lineUnk = new Int32Array(numLines);

    const maxSide = Math.max(W, H);
    let maxDp = 1;

    for (let li = 0; li < numLines; li++) {
      const isRow = li < H;
      const len = isRow ? W : H;
      const clue = isRow ? puzzle.rows[li]! : puzzle.cols[li - H]!;
      const K = clue.length;
      this.lineLen[li] = len;
      this.lineStart[li] = isRow ? li * W : li - H;
      this.lineStep[li] = isRow ? 1 : W;
      this.lineClue[li] = clue;
      this.lineUnk[li] = len;

      const minI = new Int32Array(K + 1);
      let sum = 0;
      minI[0] = 0;
      for (let j = 0; j < K; j++) {
        const b = clue[j]!;
        sum += b;
        minI[j + 1] = minI[j]! + b + 1;
      }
      this.lineMinI[li] = minI;
      this.lineSum[li] = sum;
      const slack = K === 0 ? len : len - (sum + K - 1);
      this.lineSlack[li] = slack;
      const cost = K === 0 ? len : (K + 1) * (Math.max(0, slack) + 1);
      this.lineCost[li] = cost;
      if (cost > maxDp) maxDp = cost;
    }

    this.inQueue = new Uint8Array(numLines);
    this.heapLine = new Int32Array(numLines + 1);
    this.heapKey = new Int32Array(numLines + 1);

    this.cellBuf = new Uint8Array(maxSide);
    this.prefEmpty = new Int32Array(maxSide + 1);
    this.dpF = new Uint8Array(maxDp);
    this.sMin = new Int32Array(maxSide + 2);
    this.sMax = new Int32Array(maxSide + 2);
    this.curB = new Uint8Array(maxSide + 2);
    this.prevB = new Uint8Array(maxSide + 2);
    this.canEmpty = new Uint8Array(maxSide);
    this.fillDiff = new Int32Array(maxSide + 1);

    this.cntF = new Float64Array(maxDp);
    this.cntB1 = new Float64Array(maxSide + 2);
    this.cntB2 = new Float64Array(maxSide + 2);
    this.rowScale = new Float64Array(maxSide + 2);
    this.w0 = new Float64Array(maxSide + 1);
    this.w1 = new Float64Array(maxSide + 1);
    this.fillP = new Float64Array(maxSide + 1);
    this.emptyP = new Float64Array(maxSide + 1);
    this.llrR = new Float64Array(N);
    this.llrC = new Float64Array(N);
    this.llrTot = new Float64Array(N);
    this.candBuf = new Uint8Array(N);
    this.lineOk = new Uint8Array(numLines);

    this.probeStamp = new Int32Array(N);
    this.probeVal = new Uint8Array(N);
    this.commonCells = new Int32Array(N);
    this.commonVals = new Uint8Array(N);

    this.smallCell = new Int32Array(N + 2);
    this.smallVal = new Uint8Array(N + 2);
    this.smallBase = new Int32Array(N + 2);
    this.smallPhase = new Uint8Array(N + 2);
    this.decDepth = new Int32Array(N + 2);
    this.decCell = new Int32Array(N + 2);
    this.decVal = new Uint8Array(N + 2);
    this.decBase = new Int32Array(N + 2);
    this.decPhase = new Uint8Array(N + 2);

    this.maxWork = maxWorkOverride ?? Math.max(40_000_000, N * 200_000);
    this.curBudgetCap = this.maxWork;
  }

  private enqueue(li: number): void {
    if (this.inQueue[li]) return;
    this.inQueue[li] = 1;
    const unk = this.lineUnk[li]!;
    const key = unk === 0 ? li : ((this.lineCost[li]! + unk * 4) << 8) | li;
    let i = this.heapSize++;
    const hl = this.heapLine;
    const hk = this.heapKey;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (hk[p]! <= key) break;
      hl[i] = hl[p]!;
      hk[i] = hk[p]!;
      i = p;
    }
    hl[i] = li;
    hk[i] = key;
  }

  private dequeue(): number {
    const hl = this.heapLine;
    const hk = this.heapKey;
    const res = hl[0]!;
    const n = --this.heapSize;
    if (n > 0) {
      const lastL = hl[n]!;
      const lastK = hk[n]!;
      let i = 0;
      const half = n >> 1;
      while (i < half) {
        let c = (i << 1) + 1;
        const r = c + 1;
        if (r < n && hk[r]! < hk[c]!) c = r;
        if (lastK <= hk[c]!) break;
        hl[i] = hl[c]!;
        hk[i] = hk[c]!;
        i = c;
      }
      hl[i] = lastL;
      hk[i] = lastK;
    }
    this.inQueue[res] = 0;
    return res;
  }

  private clearQueue(): void {
    const hl = this.heapLine;
    const inQ = this.inQueue;
    for (let i = 0; i < this.heapSize; i++) inQ[hl[i]!] = 0;
    this.heapSize = 0;
  }

  private assign(idx: number, val: number): boolean {
    const cur = this.grid[idx]!;
    if (cur === val) return true;
    if (cur !== 3) return false;
    this.grid[idx] = val;
    this.trail[this.trailLen++] = idx;
    const r = this.cellRow[idx]!;
    const c = this.cellCol[idx]!;
    this.lineUnk[r]!--;
    this.lineUnk[this.H + c]!--;
    this.enqueue(r);
    this.enqueue(this.H + c);
    return true;
  }

  private undo(savedLen: number): void {
    const grid = this.grid;
    const trail = this.trail;
    const cellRow = this.cellRow;
    const cellCol = this.cellCol;
    const lineUnk = this.lineUnk;
    const H = this.H;
    while (this.trailLen > savedLen) {
      const idx = trail[--this.trailLen]!;
      grid[idx] = 3;
      lineUnk[cellRow[idx]!]!++;
      lineUnk[H + cellCol[idx]!]!++;
    }
  }

  private verifyGrid(g: Uint8Array): boolean {
    for (let li = 0; li < this.numLines; li++) {
      const L = this.lineLen[li]!;
      const start = this.lineStart[li]!;
      const step = this.lineStep[li]!;
      const clue = this.lineClue[li]!;
      const K = clue.length;
      let bi = 0;
      let run = 0;
      for (let x = 0, pos = start; x < L; x++, pos += step) {
        if (g[pos] === 2) {
          run++;
        } else if (run > 0) {
          if (bi >= K || clue[bi] !== run) return false;
          bi++;
          run = 0;
        }
      }
      if (run > 0) {
        if (bi >= K || clue[bi] !== run) return false;
        bi++;
      }
      if (bi !== K) return false;
    }
    return true;
  }

  private solveLine(li: number): boolean {
    const L = this.lineLen[li]!;
    const start = this.lineStart[li]!;
    const step = this.lineStep[li]!;
    const clue = this.lineClue[li]!;
    const K = clue.length;
    const grid = this.grid;
    const cellBuf = this.cellBuf;

    if (K === 0) {
      this.workUnits += L;
      for (let x = 0, pos = start; x < L; x++, pos += step) {
        const v = grid[pos]!;
        if (v === 2) return false;
        if (v === 3) this.assign(pos, 1);
      }
      return true;
    }

    const slack = this.lineSlack[li]!;
    if (slack < 0) return false;

    if (this.lineUnk[li] === 0) {
      this.workUnits += L;
      let bi = 0;
      let run = 0;
      for (let x = 0, pos = start; x < L; x++, pos += step) {
        if (grid[pos] === 2) {
          run++;
        } else if (run > 0) {
          if (bi >= K || clue[bi] !== run) return false;
          bi++;
          run = 0;
        }
      }
      if (run > 0) {
        if (bi >= K || clue[bi] !== run) return false;
        bi++;
      }
      return bi === K;
    }

    if (slack === 0) {
      this.workUnits += L;
      let x = 0;
      for (let j = 0; j < K; j++) {
        const b = clue[j]!;
        for (let t = 0; t < b; t++, x++) {
          if (!this.assign(start + x * step, 2)) return false;
        }
        if (j + 1 < K) {
          if (!this.assign(start + x * step, 1)) return false;
          x++;
        }
      }
      return true;
    }

    const prefEmpty = this.prefEmpty;
    prefEmpty[0] = 0;
    let pe = 0;
    let pf = 0;
    for (let x = 0, pos = start; x < L; x++, pos += step) {
      const v = grid[pos]!;
      cellBuf[x] = v;
      if (v === 1) pe++;
      else if (v === 2) pf++;
      prefEmpty[x + 1] = pe;
    }

    const sumBlocks = this.lineSum[li]!;
    if (pf > sumBlocks || L - pe < sumBlocks) return false;

    const stride = slack + 1;
    const minI = this.lineMinI[li]!;
    const dpF = this.dpF;
    const sMin = this.sMin;
    const sMax = this.sMax;

    dpF[0] = 1;
    let prevLo = 0;
    let prevHi = 0;
    for (let s = 1; s <= slack; s++) {
      if (cellBuf[s - 1] !== 2) {
        dpF[s] = 1;
        prevHi = s;
      } else {
        break;
      }
    }
    sMin[0] = 0;
    sMax[0] = prevHi;

    for (let j = 1; j <= K; j++) {
      const b = clue[j - 1]!;
      const mi = minI[j]!;
      const pBase = minI[j - 1]!;
      const rowOff = j * stride;
      const prevOff = rowOff - stride;
      let curLo = -1;
      let curHi = -1;
      for (let s = prevLo; s <= slack; s++) {
        const pos = mi + s - 1;
        if (pos < L && cellBuf[pos] === 2) {
          dpF[rowOff + s] = 0;
          continue;
        }
        let ok = s > prevLo && dpF[rowOff + s - 1] ? 1 : 0;
        if (!ok && s <= prevHi && dpF[prevOff + s]) {
          const p = pBase + s;
          if (prefEmpty[p + b] === prefEmpty[p]) ok = 1;
        }
        dpF[rowOff + s] = ok;
        if (ok) {
          if (curLo < 0) curLo = s;
          curHi = s;
        }
      }
      this.workUnits += slack - prevLo + 1;
      if (curHi < 0) return false;
      sMin[j] = curLo;
      sMax[j] = curHi;
      prevLo = curLo;
      prevHi = curHi;
    }

    if (sMax[K] !== slack) return false;

    const canEmpty = this.canEmpty;
    const fillDiff = this.fillDiff;
    canEmpty.fill(0, 0, L);
    fillDiff.fill(0, 0, L + 1);
    let curB = this.curB;
    let prevB = this.prevB;
    curB.fill(0, sMin[K]!, slack + 1);
    curB[slack] = 1;

    for (let j = K; j >= 1; j--) {
      const b = clue[j - 1]!;
      const mi = minI[j]!;
      const pBase = minI[j - 1]!;
      const rowOff = j * stride;
      const prevOff = rowOff - stride;
      const jLo = sMin[j]!;
      const jHi = sMax[j]!;
      const pLo = sMin[j - 1]!;
      const pHi = sMax[j - 1]!;
      prevB.fill(0, pLo, pHi + 1);
      for (let s = jHi; s >= jLo; s--) {
        if (!curB[s]) continue;
        const pos = mi + s - 1;
        if (s > jLo && dpF[rowOff + s - 1]) {
          curB[s - 1] = 1;
          if (pos < L) canEmpty[pos] = 1;
        }
        if (s <= pHi && dpF[prevOff + s]) {
          const p = pBase + s;
          if (prefEmpty[p + b] === prefEmpty[p]) {
            prevB[s] = 1;
            fillDiff[p]!++;
            fillDiff[p + b]!--;
            if (pos < L) canEmpty[pos] = 1;
          }
        }
      }
      this.workUnits += jHi - jLo + 1;
      const tmp = curB;
      curB = prevB;
      prevB = tmp;
    }
    this.curB = curB;
    this.prevB = prevB;

    for (let s = sMax[0]!; s >= 1; s--) {
      if (curB[s]) {
        curB[s - 1] = 1;
        canEmpty[s - 1] = 1;
      }
    }

    let fillCount = 0;
    for (let x = 0, pos = start; x < L; x++, pos += step) {
      fillCount += fillDiff[x]!;
      const mask = (canEmpty[x] ? 1 : 0) | (fillCount > 0 ? 2 : 0);
      if (mask !== cellBuf[x]) {
        if (mask === 0) return false;
        this.assign(pos, mask);
      }
    }
    return true;
  }

  private propagate(): boolean {
    while (this.heapSize > 0) {
      if (!this.solveLine(this.dequeue())) {
        this.clearQueue();
        return false;
      }
    }
    return true;
  }

  // Exact both-ways probing with intersection deduction
  private probeCells(cands: Int32Array, count: number): number {
    const N = this.N;
    const grid = this.grid;
    const trail = this.trail;
    const pStamp = this.probeStamp;
    const pVal = this.probeVal;
    const cCells = this.commonCells;
    const cVals = this.commonVals;
    let progress = false;

    for (let ci = 0; ci < count; ci++) {
      const u = cands[ci]!;
      if (grid[u] !== 3) continue;
      const base = this.trailLen;

      this.assign(u, 2);
      const ok1 = this.propagate();
      if (ok1 && this.trailLen === N) return 2;
      if (!ok1) {
        this.undo(base);
        if (!this.assign(u, 1) || !this.propagate()) return -1;
        if (this.trailLen === N) return 2;
        progress = true;
        continue;
      }
      const st = ++this.stampCounter;
      for (let t = base; t < this.trailLen; t++) {
        const x = trail[t]!;
        pStamp[x] = st;
        pVal[x] = grid[x]!;
      }
      this.undo(base);

      this.assign(u, 1);
      const ok0 = this.propagate();
      if (ok0 && this.trailLen === N) return 2;
      if (!ok0) {
        this.undo(base);
        if (!this.assign(u, 2) || !this.propagate()) return -1;
        if (this.trailLen === N) return 2;
        progress = true;
        continue;
      }
      let cLen = 0;
      for (let t = base; t < this.trailLen; t++) {
        const x = trail[t]!;
        if (pStamp[x] === st && pVal[x] === grid[x]) {
          cCells[cLen] = x;
          cVals[cLen] = grid[x]!;
          cLen++;
        }
      }
      this.undo(base);

      if (cLen > 0) {
        for (let k = 0; k < cLen; k++) {
          if (!this.assign(cCells[k]!, cVals[k]!)) return -1;
        }
        if (!this.propagate()) return -1;
        if (this.trailLen === N) return 2;
        progress = true;
      }
    }
    return progress ? 1 : 0;
  }

  private bpLine(li: number, inLlr: Float64Array, outLlr: Float64Array, damping: number, temp: number): boolean {
    const L = this.lineLen[li]!;
    const start = this.lineStart[li]!;
    const step = this.lineStep[li]!;
    const clue = this.lineClue[li]!;
    const K = clue.length;
    const grid = this.grid;
    if (this.lineUnk[li] === 0 || K === 0) return true;

    const slack = this.lineSlack[li]!;
    const stride = slack + 1;
    const minI = this.lineMinI[li]!;

    const w0 = this.w0;
    const w1 = this.w1;
    const prefE = this.prefEmpty;
    prefE[0] = 0;
    let pe = 0;
    for (let x = 0, pos = start; x < L; x++, pos += step) {
      const v = grid[pos]!;
      if (v === 1) {
        w0[x] = 1.0;
        w1[x] = 0.0;
        pe++;
      } else if (v === 2) {
        w0[x] = 0.0;
        w1[x] = 1.0;
      } else {
        let llr = inLlr[pos]! * temp;
        if (llr > 10.0) llr = 10.0;
        else if (llr < -10.0) llr = -10.0;
        const p = 1.0 / (1.0 + Math.exp(-llr));
        w1[x] = p;
        w0[x] = 1.0 - p;
      }
      prefE[x + 1] = pe;
    }
    w0[L] = 1.0;
    w1[L] = 0.0;

    const cntF = this.cntF;
    const rowScale = this.rowScale;
    const sMin = this.sMin;
    const sMax = this.sMax;
    cntF[0] = 1.0;
    let prevLo = 0;
    let prevHi = 0;
    for (let s = 1; s <= slack; s++) {
      const ew = w0[s - 1]!;
      if (ew > 0.0) {
        cntF[s] = cntF[s - 1]! * ew;
        prevHi = s;
      } else {
        break;
      }
    }
    sMin[0] = 0;
    sMax[0] = prevHi;
    rowScale[0] = 1.0;

    let ops = L * 2 + prevHi + 1;

    for (let j = 1; j <= K; j++) {
      const b = clue[j - 1]!;
      const mi = minI[j]!;
      const pBase = minI[j - 1]!;
      const rOff = j * stride;
      const pOff = rOff - stride;
      let mx = 0.0;
      let curLo = -1;
      let curHi = -1;
      let rowOps = slack - prevLo + 1;
      for (let s = prevLo; s <= slack; s++) {
        const pos = mi + s - 1;
        const ew = w0[pos]!;
        if (ew === 0.0) {
          cntF[rOff + s] = 0.0;
          continue;
        }
        let val = s > prevLo ? cntF[rOff + s - 1]! * ew : 0.0;
        if (s <= prevHi) {
          const prev = cntF[pOff + s]!;
          if (prev > 0.0) {
            const p = pBase + s;
            if (prefE[p + b] === prefE[p]) {
              let prod = prev * ew;
              for (let t = p; t < p + b; t++) prod *= w1[t]!;
              val += prod;
              rowOps += b;
            }
          }
        }
        cntF[rOff + s] = val;
        if (val > 0.0) {
          if (curLo < 0) curLo = s;
          curHi = s;
          if (val > mx) mx = val;
        }
      }
      ops += rowOps;
      if (mx <= 1e-300 || !Number.isFinite(mx)) {
        this.workUnits += ops;
        return false;
      }
      rowScale[j] = mx;
      const inv = 1.0 / mx;
      for (let s = curLo; s <= curHi; s++) cntF[rOff + s]! *= inv;
      ops += curHi - curLo + 1;
      sMin[j] = curLo;
      sMax[j] = curHi;
      prevLo = curLo;
      prevHi = curHi;
    }

    if (sMax[K] !== slack) {
      this.workUnits += ops;
      return false;
    }
    const total = cntF[K * stride + slack]!;
    if (total <= 1e-300 || !Number.isFinite(total)) {
      this.workUnits += ops;
      return false;
    }

    const fillP = this.fillP;
    const emptyP = this.emptyP;
    fillP.fill(0.0, 0, L);
    emptyP.fill(0.0, 0, L);
    let curB = this.cntB1;
    let prevB = this.cntB2;
    curB.fill(0.0, sMin[K]!, slack + 1);
    curB[slack] = 1.0 / total;

    for (let j = K; j >= 1; j--) {
      const b = clue[j - 1]!;
      const mi = minI[j]!;
      const pBase = minI[j - 1]!;
      const rOff = j * stride;
      const pOff = rOff - stride;
      const invScale = 1.0 / rowScale[j]!;
      const jLo = sMin[j]!;
      const jHi = sMax[j]!;
      const pLo = sMin[j - 1]!;
      const pHi = sMax[j - 1]!;
      prevB.fill(0.0, pLo, pHi + 1);
      let rowOps = jHi - jLo + 1;
      for (let s = jHi; s >= jLo; s--) {
        const cb = curB[s]!;
        if (cb === 0.0) continue;
        const pos = mi + s - 1;
        const ew = w0[pos]!;
        if (ew === 0.0) continue;
        if (s > jLo && cntF[rOff + s - 1]! > 0.0) {
          const mass = cntF[rOff + s - 1]! * ew * cb;
          curB[s - 1]! += ew * cb;
          if (pos < L) emptyP[pos]! += mass;
        }
        if (s <= pHi) {
          const prev = cntF[pOff + s]!;
          if (prev > 0.0) {
            const p = pBase + s;
            if (prefE[p + b] === prefE[p]) {
              let bw = ew * invScale;
              for (let t = p; t < p + b; t++) bw *= w1[t]!;
              const mass = prev * bw * cb;
              prevB[s]! += bw * cb;
              for (let x = p; x < p + b; x++) fillP[x]! += mass;
              if (pos < L) emptyP[pos]! += mass;
              rowOps += b * 2;
            }
          }
        }
      }
      ops += rowOps;
      const tmp = curB;
      curB = prevB;
      prevB = tmp;
    }
    this.cntB1 = curB;
    this.cntB2 = prevB;

    for (let s = sMax[0]!; s >= 1; s--) {
      const cb = curB[s]!;
      if (cb === 0.0) continue;
      const ew = w0[s - 1]!;
      if (ew > 0.0 && cntF[s - 1]! > 0.0) {
        emptyP[s - 1]! += cntF[s - 1]! * ew * cb;
        curB[s - 1]! += ew * cb;
      }
    }
    ops += sMax[0]! + 1 + L * 2;
    this.workUnits += ops;

    for (let x = 0, pos = start; x < L; x++, pos += step) {
      if (grid[pos] !== 3) continue;
      const m1 = fillP[x]! / w1[x]!;
      const m0 = emptyP[x]! / w0[x]!;
      if (Number.isFinite(m1) && Number.isFinite(m0) && m1 + m0 > 0.0) {
        let ext = Math.log((m1 + 1e-12) / (m0 + 1e-12));
        if (Number.isFinite(ext)) {
          if (ext > 14.0) ext = 14.0;
          else if (ext < -14.0) ext = -14.0;
          outLlr[pos] = damping * outLlr[pos]! + (1.0 - damping) * ext;
        }
      }
    }
    return true;
  }

  private runBP(iters: number, reset: boolean, damp: number, colFirst: boolean, temp: number, seed: number): void {
    const N = this.N;
    const H = this.H;
    const W = this.W;
    const grid = this.grid;
    const llrR = this.llrR;
    const llrC = this.llrC;
    const llrTot = this.llrTot;

    if (reset) {
      if (seed === 0) {
        llrR.fill(0.0);
        llrC.fill(0.0);
      } else {
        for (let i = 0; i < N; i++) {
          const h1 = Math.imul((i + 1) ^ (seed * 2654435761), 2246822519) >>> 0;
          const h2 = Math.imul((i + 7) ^ (seed * 1597334677), 3266489917) >>> 0;
          llrR[i] = ((h1 & 1023) / 1024 - 0.5) * 0.6;
          llrC[i] = ((h2 & 1023) / 1024 - 0.5) * 0.6;
        }
      }
    }

    for (let it = 0; it < iters; it++) {
      if (this.workUnits >= this.curBudgetCap) break;
      const d = reset && it === 0 && seed === 0 ? 0.0 : damp;
      if (!colFirst) {
        for (let r = 0; r < H; r++) this.bpLine(r, llrC, llrR, d, temp);
        for (let c = 0; c < W; c++) this.bpLine(H + c, llrR, llrC, d, temp);
      } else {
        for (let c = 0; c < W; c++) this.bpLine(H + c, llrR, llrC, d, temp);
        for (let r = 0; r < H; r++) this.bpLine(r, llrC, llrR, d, temp);
      }
    }

    for (let i = 0; i < N; i++) {
      llrTot[i] = grid[i] !== 3 ? (grid[i] === 2 ? 100.0 : -100.0) : llrR[i]! + llrC[i]!;
    }
  }

  private evalRounded(): number {
    const N = this.N;
    const numLines = this.numLines;
    const grid = this.grid;
    const llrTot = this.llrTot;
    const candBuf = this.candBuf;
    const lineOk = this.lineOk;

    for (let i = 0; i < N; i++) {
      candBuf[i] = grid[i] !== 3 ? grid[i]! : llrTot[i]! >= 0.0 ? 2 : 1;
    }

    let bad = 0;
    for (let li = 0; li < numLines; li++) {
      const L = this.lineLen[li]!;
      const start = this.lineStart[li]!;
      const step = this.lineStep[li]!;
      const clue = this.lineClue[li]!;
      const K = clue.length;
      let bi = 0;
      let run = 0;
      let ok = true;
      for (let x = 0, pos = start; x < L; x++, pos += step) {
        if (candBuf[pos] === 2) {
          run++;
        } else if (run > 0) {
          if (bi >= K || clue[bi] !== run) {
            ok = false;
            break;
          }
          bi++;
          run = 0;
        }
      }
      if (ok && run > 0) {
        if (bi >= K || clue[bi] !== run) ok = false;
        bi++;
      }
      if (ok && bi === K) {
        lineOk[li] = 1;
      } else {
        lineOk[li] = 0;
        bad++;
      }
    }

    if (bad === 0) {
      grid.set(candBuf);
      this.trailLen = N;
    }
    return bad;
  }

  private tryBPRepair(minAgree: number, maxBt: number, requireAgree: boolean): boolean {
    const bad = this.evalRounded();
    if (bad === 0) return true;
    if (bad > this.numLines * 0.48) return false;

    const W = this.W;
    const H = this.H;
    const N = this.N;
    const grid = this.grid;
    const llrR = this.llrR;
    const llrC = this.llrC;
    const llrTot = this.llrTot;
    const candBuf = this.candBuf;
    const lineOk = this.lineOk;

    const base = this.trailLen;
    let ok = true;
    let frozen = 0;
    const totThresh = minAgree * 2.0;
    for (let r = 0; r < H && ok; r++) {
      if (!lineOk[r]) continue;
      for (let c = 0; c < W; c++) {
        if (!lineOk[H + c]) continue;
        const idx = r * W + c;
        if (grid[idx] !== 3) continue;
        let take: boolean;
        if (requireAgree) {
          const lr = llrR[idx]!;
          const lc = llrC[idx]!;
          take = lr * lc > 0.0 && Math.abs(lr) >= minAgree && Math.abs(lc) >= minAgree;
        } else {
          take = Math.abs(llrTot[idx]!) >= totThresh;
        }
        if (take) {
          if (!this.assign(idx, candBuf[idx]!)) {
            ok = false;
            break;
          }
          frozen++;
        }
      }
    }

    if (ok && frozen > 0 && this.propagate()) {
      if (this.trailLen === N) return true;
      if (N - this.trailLen <= 900) {
        this.smallBt = maxBt;
        if (this.dfsSmall() === 1) return true;
      }
    }
    this.undo(base);
    this.clearQueue();
    return false;
  }

  // Iterative exact DFS ordered by most-constrained line first
  private dfsSmall(): number {
    const N = this.N;
    const grid = this.grid;
    const llrR = this.llrR;
    const llrC = this.llrC;
    const llrTot = this.llrTot;
    const stCell = this.smallCell;
    const stVal = this.smallVal;
    const stBase = this.smallBase;
    const stPhase = this.smallPhase;

    let sp = 0;
    let ret = -2;

    while (true) {
      if (ret === -2) {
        if (this.trailLen === N) return 1;
        if (this.smallBt <= 0 || this.workUnits >= this.curBudgetCap) {
          ret = 0;
        } else {
          let bestLi = -1;
          let bestUnk = 1_000_000;
          for (let li = 0; li < this.numLines; li++) {
            const unk = this.lineUnk[li]!;
            if (unk > 0 && unk < bestUnk) {
              bestUnk = unk;
              bestLi = li;
            }
          }
          if (bestLi < 0) return 1;

          const L = this.lineLen[bestLi]!;
          const st = this.lineStart[bestLi]!;
          const step = this.lineStep[bestLi]!;
          let u = -1;
          let bestSc = -1e9;
          for (let x = 0, pos = st; x < L; x++, pos += step) {
            if (grid[pos] === 3) {
              const lr = llrR[pos]!;
              const lc = llrC[pos]!;
              const sc =
                lr * lc > 0.0
                  ? Math.min(Math.abs(lr), Math.abs(lc)) * 10.0 + Math.abs(llrTot[pos]!)
                  : Math.abs(llrTot[pos]!);
              if (u < 0 || sc > bestSc) {
                bestSc = Number.isFinite(sc) ? sc : -1e9;
                u = pos;
              }
            }
          }
          if (u < 0) return 1;

          const v1 = llrTot[u]! >= 0.0 ? 2 : 1;
          const base = this.trailLen;
          stCell[sp] = u;
          stVal[sp] = v1;
          stBase[sp] = base;
          stPhase[sp] = 1;
          sp++;

          if (this.assign(u, v1) && this.propagate()) {
            ret = -2;
          } else {
            ret = -1;
          }
        }
      }

      while (ret !== -2) {
        if (sp === 0) return ret;
        sp--;
        const u = stCell[sp]!;
        const v1 = stVal[sp]!;
        const base = stBase[sp]!;
        const phase = stPhase[sp]!;

        this.undo(base);
        this.clearQueue();

        if (phase === 1) {
          if (ret === 0) continue;
          this.smallBt--;
          if (this.smallBt <= 0 || this.workUnits >= this.curBudgetCap) {
            ret = 0;
            continue;
          }
          if (this.assign(u, 3 - v1) && this.propagate()) {
            stCell[sp] = u;
            stVal[sp] = v1;
            stBase[sp] = base;
            stPhase[sp] = 2;
            sp++;
            ret = -2;
          } else {
            this.undo(base);
            this.clearQueue();
            ret = -1;
          }
        }
        // phase === 2: already undone to base, keep propagating ret (0 or -1)
      }
    }
  }

  private pickDecimateCell(useAgree: boolean): { cell: number; conf: number; val: number } {
    const N = this.N;
    const grid = this.grid;
    const llrR = this.llrR;
    const llrC = this.llrC;
    const llrTot = this.llrTot;

    let bestCell = -1;
    let bestScore = -1e9;
    let bestConf = 0.0;
    let bestVal = 2;

    if (useAgree) {
      for (let i = 0; i < N; i++) {
        if (grid[i] !== 3) continue;
        const lr = llrR[i]!;
        const lc = llrC[i]!;
        const lt = llrTot[i]!;
        let sc: number;
        let conf: number;
        if (lr * lc > 0.0) {
          conf = Math.min(Math.abs(lr), Math.abs(lc));
          sc = conf * 100.0 + Math.abs(lt);
        } else {
          conf = 0.0;
          sc = Math.abs(lt) * 0.1;
        }
        if (bestCell < 0 || sc > bestScore) {
          bestScore = Number.isFinite(sc) ? sc : -1e9;
          bestConf = Number.isFinite(conf) ? conf : 0.0;
          bestCell = i;
          bestVal = lt >= 0.0 ? 2 : 1;
        }
      }
    } else {
      for (let i = 0; i < N; i++) {
        if (grid[i] !== 3) continue;
        const lt = llrTot[i]!;
        const a = Math.abs(lt);
        if (bestCell < 0 || a > bestScore) {
          bestScore = Number.isFinite(a) ? a : -1e9;
          bestConf = Number.isFinite(a) ? a * 0.5 : 0.0;
          bestCell = i;
          bestVal = lt >= 0.0 ? 2 : 1;
        }
      }
    }
    return { cell: bestCell, conf: bestConf, val: bestVal };
  }

  private dfsDecimate(): number {
    const cfg = this.curCfg!;
    const N = this.N;
    const stDepth = this.decDepth;
    const stCell = this.decCell;
    const stVal = this.decVal;
    const stBase = this.decBase;
    const stPhase = this.decPhase;

    let sp = 0;
    let curDepth = 0;
    let curSteps = 0;
    let ret = -2;

    while (true) {
      if (ret === -2) {
        if (this.trailLen === N) return 1;
        if (this.workUnits >= this.curBudgetCap || this.btLeft <= 0) {
          ret = 0;
        } else {
          const rem = N - this.trailLen;
          if (rem <= 180) {
            this.smallBt = 600;
            const r = this.dfsSmall();
            if (r === 1) return 1;
            ret = r === -1 ? -1 : 0;
          } else {
            let pick = this.pickDecimateCell(cfg.useAgree);
            if (pick.cell < 0) return 1;

            const maxBatch =
              pick.conf >= 5.0
                ? Math.min(cfg.batch, Math.max(2, (rem * 0.02) | 0))
                : pick.conf >= 2.5
                  ? Math.min(cfg.batch, 4)
                  : 1;

            if (curSteps >= maxBatch) {
              const it = pick.conf >= 4.0 ? cfg.stepIt : cfg.stepIt + 6;
              this.runBP(it, false, cfg.damp, cfg.colFirst, cfg.temp, 0);
              const bad = this.evalRounded();
              if (bad === 0) return 1;
              if (bad <= this.numLines * 0.45 && this.tryBPRepair(3.0, 80, cfg.useAgree)) return 1;
              if (this.workUnits >= this.curBudgetCap) {
                ret = 0;
              } else {
                curSteps = 0;
                pick = this.pickDecimateCell(cfg.useAgree);
                if (pick.cell < 0) return 1;
              }
            }

            if (ret === -2) {
              const base = this.trailLen;
              stDepth[sp] = curDepth;
              stCell[sp] = pick.cell;
              stVal[sp] = pick.val;
              stBase[sp] = base;
              stPhase[sp] = 1;
              sp++;

              if (this.assign(pick.cell, pick.val) && this.propagate()) {
                const gained = this.trailLen - base;
                curDepth = curDepth + 1;
                curSteps = gained > 15 ? maxBatch : curSteps + 1;
                ret = -2;
              } else {
                ret = -1;
              }
            }
          }
        }
      }

      while (ret !== -2) {
        if (sp === 0) return ret;
        sp--;
        const depth = stDepth[sp]!;
        const cell = stCell[sp]!;
        const val = stVal[sp]!;
        const base = stBase[sp]!;
        const phase = stPhase[sp]!;

        this.undo(base);
        this.clearQueue();

        if (phase === 1) {
          if (ret === 0) continue;
          this.btLeft--;
          if (this.workUnits >= this.curBudgetCap || this.btLeft <= 0) {
            ret = 0;
            continue;
          }

          if (depth === 0) {
            if (!this.assign(cell, 3 - val) || !this.propagate()) {
              this.undo(base);
              this.clearQueue();
              ret = -1;
              continue;
            }
            if (this.trailLen === N) return 1;
            this.runBP(12, false, cfg.damp, cfg.colFirst, cfg.temp, 0);
            if (this.evalRounded() === 0) return 1;
            stDepth[sp] = 0;
            stCell[sp] = cell;
            stVal[sp] = val;
            stBase[sp] = base;
            stPhase[sp] = 2;
            sp++;
            curDepth = 0;
            curSteps = 0;
            ret = -2;
          } else {
            if (this.assign(cell, 3 - val) && this.propagate()) {
              this.runBP(cfg.stepIt + 4, false, cfg.damp, cfg.colFirst, cfg.temp, 0);
              if (this.evalRounded() === 0) return 1;
              stDepth[sp] = depth;
              stCell[sp] = cell;
              stVal[sp] = val;
              stBase[sp] = base;
              stPhase[sp] = 2;
              sp++;
              curDepth = depth + 1;
              curSteps = 0;
              ret = -2;
            } else {
              this.undo(base);
              this.clearQueue();
              ret = -1;
            }
          }
        }
        // phase === 2: already undone to base, keep propagating ret (0 or -1)
      }
    }
  }

  // Returns: 1 = verified solution found, -1 = provably unsolvable (no speculative freeze), 0 = inconclusive
  private runConfig(cfg: SearchConfig, budgetCap: number): number {
    const W = this.W;
    const H = this.H;
    const N = this.N;
    const grid = this.grid;
    const llrR = this.llrR;
    const llrC = this.llrC;
    const candBuf = this.candBuf;
    const lineOk = this.lineOk;
    const rootTrail = this.trailLen;
    this.curBudgetCap = budgetCap;

    let first = true;
    for (const addIt of cfg.stages) {
      if (this.workUnits >= budgetCap) {
        this.undo(rootTrail);
        this.clearQueue();
        return 0;
      }
      this.runBP(addIt, first, cfg.damp, cfg.colFirst, cfg.temp, first ? cfg.seed : 0);
      first = false;
      const bad = this.evalRounded();
      if (bad === 0) {
        if (this.verifyGrid(this.grid)) return 1;
        this.undo(rootTrail);
        this.clearQueue();
        return 0;
      }
      if (bad <= this.numLines * 0.45) {
        if (this.tryBPRepair(2.0, 120, cfg.useAgree) || this.tryBPRepair(6.0, 120, cfg.useAgree)) {
          if (this.verifyGrid(this.grid)) return 1;
          this.undo(rootTrail);
          this.clearQueue();
          return 0;
        }
      }
    }

    // Optional iterative high-agreement patch freezing
    if (cfg.freezeT > 0.0) {
      for (let pass = 0; pass < 14 && this.workUnits < budgetCap; pass++) {
        const bad = this.evalRounded();
        if (bad === 0) {
          if (this.verifyGrid(this.grid)) return 1;
          this.undo(rootTrail);
          this.clearQueue();
          return 0;
        }
        if (this.tryBPRepair(1.5, 140, true)) {
          if (this.verifyGrid(this.grid)) return 1;
          this.undo(rootTrail);
          this.clearQueue();
          return 0;
        }
        const before = this.trailLen;
        const agreeT = pass === 0 ? cfg.freezeT : Math.max(3.5, cfg.freezeT - 2.0 * Math.min(pass, 4));
        let ok = true;
        let added = 0;
        for (let r = 0; r < H && ok; r++) {
          if (!lineOk[r]) continue;
          for (let c = 0; c < W; c++) {
            if (!lineOk[H + c]) continue;
            const idx = r * W + c;
            if (grid[idx] !== 3) continue;
            const lr = llrR[idx]!;
            const lc = llrC[idx]!;
            if (lr * lc > 0.0 && Math.abs(lr) >= agreeT && Math.abs(lc) >= agreeT) {
              if (!this.assign(idx, candBuf[idx]!)) {
                ok = false;
                break;
              }
              added++;
            }
          }
        }
        if (!ok || added < 12 || !this.propagate()) {
          this.undo(before);
          this.clearQueue();
          break;
        }
        if (this.trailLen === N) {
          if (this.verifyGrid(this.grid)) return 1;
          this.undo(rootTrail);
          this.clearQueue();
          return 0;
        }
        this.runBP(28, false, cfg.damp, cfg.colFirst, cfg.temp, 0);
      }
    }

    const speculative = this.trailLen > rootTrail;
    this.btLeft = cfg.btCap;
    this.curCfg = cfg;
    this.curBudgetCap = budgetCap;
    const res = this.dfsDecimate();
    if (res === 1) {
      if (this.verifyGrid(this.grid)) return 1;
      this.undo(rootTrail);
      this.clearQueue();
      return 0;
    }
    this.undo(rootTrail);
    this.clearQueue();
    if (res === -1 && !speculative) return -1;
    return 0;
  }

  solve(): Uint8Array {
    for (let li = 0; li < this.numLines; li++) this.enqueue(li);
    if (!this.propagate()) return this.grid;
    if (this.trailLen === this.N) return this.grid;

    // Exact both-ways probing on small/medium remaining unknowns
    if (this.N - this.trailLen <= 250) {
      const cands = new Int32Array(this.N - this.trailLen);
      let k = 0;
      for (let i = 0; i < this.N; i++) {
        if (this.grid[i] === 3) cands[k++] = i;
      }
      const pr = this.probeCells(cands, k);
      if (pr === 2 || pr === -1) return this.grid;
    }

    const configs: SearchConfig[] = [
      { damp: 0.50, temp: 1.00, stages: [45, 75, 100], stepIt: 5, batch: 12, btCap: 10, colFirst: false, seed: 0, useAgree: true,  freezeT: 10.0 },
      { damp: 0.60, temp: 1.00, stages: [60, 100, 140], stepIt: 8, batch: 8, btCap: 16, colFirst: true,  seed: 0, useAgree: false, freezeT: 0.0  },
      { damp: 0.55, temp: 1.00, stages: [80, 120],     stepIt: 6, batch: 8,  btCap: 16, colFirst: false, seed: 1, useAgree: true,  freezeT: 6.0  },
      { damp: 0.65, temp: 0.85, stages: [55, 85, 100], stepIt: 6, batch: 8,  btCap: 16, colFirst: true,  seed: 2, useAgree: true,  freezeT: 11.5 },
      { damp: 0.45, temp: 1.00, stages: [90, 140],     stepIt: 8, batch: 4,  btCap: 22, colFirst: false, seed: 3, useAgree: false, freezeT: 0.0  },
      { damp: 0.70, temp: 0.90, stages: [80, 120],     stepIt: 8, batch: 4,  btCap: 26, colFirst: true,  seed: 4, useAgree: true,  freezeT: 12.0 },
    ];

    const rootTrail = this.trailLen;
    const remBudget = Math.max(0, this.maxWork - this.workUnits);
    const finalReserve = Math.floor(remBudget / 7);
    const configLimit = this.maxWork - finalReserve;

    for (let i = 0; i < configs.length && this.workUnits < configLimit; i++) {
      const fairShare = Math.floor((configLimit - this.workUnits) / (configs.length - i));
      if (fairShare <= 0) break;
      const res = this.runConfig(configs[i]!, this.workUnits + fairShare);
      if (res === 1) {
        if (this.verifyGrid(this.grid)) return this.grid;
        this.undo(rootTrail);
        this.clearQueue();
      } else if (res === -1) {
        return this.grid;
      }
    }

    // Final exact fallback: most-constrained-line DFS with reserved budget
    this.curBudgetCap = this.maxWork;
    this.smallBt = 50_000;
    this.dfsSmall();
    return this.grid;
  }

  format(): string {
    const W = this.W;
    const H = this.H;
    const grid = this.grid;
    const lines: string[] = new Array(H);
    for (let r = 0; r < H; r++) {
      let s = '';
      const base = r * W;
      for (let c = 0; c < W; c++) {
        s += grid[base + c] === 2 ? '#' : '.';
      }
      lines[r] = s;
    }
    return lines.join('\n') + '\n';
  }
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I).sort();
const items = ids.map((id) => {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const n = puzzle.width * puzzle.height;
  return { id, puzzle, weight: Math.max(400, n) };
});

const order = items.slice().sort((a, b) => a.weight - b.weight || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

const TOTAL_WORK_BUDGET = 3_400_000_000;
let remTotalWork = TOTAL_WORK_BUDGET;
let remWeight = 0;
for (const it of order) remWeight += it.weight;

for (const it of order) {
  const n = it.puzzle.width * it.puzzle.height;
  const share = remWeight > 0 ? Math.floor((remTotalWork * it.weight) / remWeight) : 0;
  const perPuzzleMax = Math.max(40_000_000, Math.min(Math.floor(TOTAL_WORK_BUDGET * 0.30), n * 200_000));
  const budget = Math.max(2_000_000, Math.min(perPuzzleMax, share));
  const solver = new NonogramSolver(it.puzzle, budget);
  solver.solve();
  remTotalWork = Math.max(0, remTotalWork - solver.workUnits);
  remWeight -= it.weight;
  mkdirSync(join(O, it.id), { recursive: true });
  writeFileSync(join(O, it.id, 'solution.txt'), solver.format());
}
