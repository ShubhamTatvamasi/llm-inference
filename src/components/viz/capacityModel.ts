/* First-order capacity model used by the capacity-planning chapter.
   Roofline-style estimates: decode reads weights + KV once per step; prefill is compute-bound.
   Efficiency factors are rough; real numbers come from load tests. */
import { contextError, kvBytesForContext, kvReplication, type GPU, type Model } from '../../data/hardware';
import { peakFlops, touchedWeightBytes, attnFlops, prefillAttnFlops, linkPerDir, BW_EFF, FLOP_EFF, STEP_OVERHEAD, MEM_UTIL, runtimeOverhead } from '../lab/labModel';

export interface PlanIn {
  model: Model; gpu: GPU; tp: number;
  wBytes: number; kvBytes: number;
  prompt: number; output: number;   // average tokens per request
  rps: number;                      // arrival rate, requests/s
  tpotSlo: number;                  // ms
  ttftSlo: number;                  // s
  util: number;                     // target utilisation of SLO capacity (headroom)
  memUtil?: number;                 // gpu_memory_utilization
}

// same efficiency constants as the Lab (src/components/lab/labModel.ts), imported so the two
// first-order models cannot drift apart

export function flopsTotal(g: GPU, tp: number, wBytes: number) {
  return peakFlops(g, wBytes) * tp * FLOP_EFF; // same precision → tensor-core rules as the Lab
}

/** Seconds per decode step for a batch of B sequences with average context ctx. */
export function stepTime(m: Model, g: GPU, tp: number, wBytes: number, kvBytes: number, B: number, ctx: number) {
  const bw = g.bwTBs * 1e12 * tp * BW_EFF;
  // MoE: the more tokens in the batch, the more distinct experts get touched (see labModel.touchedWeightBytes)
  const mem = (touchedWeightBytes(m, wBytes, B) + B * kvBytesForContext(m, ctx, kvBytes) * kvReplication(m, tp)) / bw;
  const comp = (2 * m.activeParams * B + attnFlops(m, ctx) * B) / flopsTotal(g, tp, wBytes);
  // Two all-reduces per layer: ring latency plus the activation bytes crossing the fabric.
  // Keep this identical to labModel.decodeStep(); omitting the bandwidth term understates TPOT at large batches.
  const comm = tp > 1
    ? 2 * m.layers * (12e-6 * Math.log2(tp) + (2 * (tp - 1) / tp) * (B * m.hidden * 2) / linkPerDir(g))
    : 0;
  return Math.max(mem, comp) + comm + STEP_OVERHEAD;
}

/** Seconds to prefill one prompt (linear matmuls + quadratic attention). */
export function prefillTime(m: Model, g: GPU, tp: number, wBytes: number, prompt: number) {
  const f = flopsTotal(g, tp, wBytes);
  const linear = 2 * m.activeParams * prompt;
  const attn = prefillAttnFlops(m, prompt); // causal QKᵀ + AV, sliding-window aware
  const wRead = touchedWeightBytes(m, wBytes, prompt) / (g.bwTBs * 1e12 * tp * BW_EFF);
  return Math.max((linear + attn) / f, wRead);
}

export function plan(p: PlanIn) {
  const contextIssue = contextError(p.model, p.prompt, p.output);
  const memUtil = p.memUtil ?? MEM_UTIL;
  const totalMem = p.gpu.memGB * 1e9 * p.tp;
  const budget = totalMem * memUtil;
  const weights = p.model.params * p.wBytes;
  const overhead = runtimeOverhead(totalMem, p.tp);
  const kvAvail = budget - weights - overhead;
  const weightsFit = kvAvail > 0;
  const fits = !contextIssue && weightsFit;
  const seqTokens = p.prompt + p.output;
  const kvSeq = kvBytesForContext(p.model, seqTokens, p.kvBytes) * kvReplication(p.model, p.tp); // across the TP group
  const kvTok = kvSeq / seqTokens;
  const maxSeqMem = fits ? Math.floor(kvAvail / kvSeq) : 0;
  const hasSequenceCapacity = fits && maxSeqMem >= 1;
  const avgCtx = p.prompt + p.output / 2;
  const pT = prefillTime(p.model, p.gpu, p.tp, p.wBytes, p.prompt);

  // Effective TPOT includes time stolen by other requests' prefills. Derive it directly
  // from the request cycle, just as the Lab does, without a throughput-inflating share cap.
  const evalB = (B: number) => {
    const st = stepTime(p.model, p.gpu, p.tp, p.wBytes, p.kvBytes, B, avgCtx);
    const cycle = (p.output * st) / B + pT;
    const rpsRep = 1 / cycle;
    return { st, cycle, rpsRep, tpot: (B * cycle) / p.output };
  };
  const empty = { st: NaN, cycle: NaN, rpsRep: 0, tpot: NaN };
  let C = 0, best = hasSequenceCapacity ? evalB(1) : empty;
  const lim = Math.min(maxSeqMem, 1024);
  for (let B = 1; B <= lim; B++) {
    const e = evalB(B);
    if (e.tpot * 1000 <= p.tpotSlo) { C = B; best = e; } else break;
  }
  const limitedBy: 'memory' | 'latency' | 'none' = !hasSequenceCapacity ? 'none' : C === maxSeqMem || C === 1024 ? 'memory' : 'latency';
  const rpsRep = C > 0 ? best.rpsRep : 0;
  const outTokS = rpsRep * p.output;
  const replicas = rpsRep > 0 ? Math.max(1, Math.ceil(p.rps / (rpsRep * p.util))) : Infinity;
  const gpus = replicas * p.tp;
  const costHr = gpus * p.gpu.pricePerHr;
  const outPerHr = p.rps * p.output * 3600;
  const costPerM = costHr / (outPerHr / 1e6);
  const ttft = hasSequenceCapacity ? pT : NaN; // prefill emits the first token; excludes queueing
  const e2e = hasSequenceCapacity ? ttft + (p.output - 1) * best.tpot : NaN;
  const inflight = p.rps * e2e; // Little's law
  return {
    totalMem, budget, weights, overhead, kvAvail, fits, weightsFit, hasSequenceCapacity, contextError: contextIssue,
    kvTok, kvSeq, maxSeqMem, pT, C,
    step: best.st, tpot: best.tpot, rpsRep, outTokS, replicas, gpus, costHr, costPerM,
    ttft, e2e, inflight, limitedBy, ttftOk: hasSequenceCapacity && pT <= p.ttftSlo,
  };
}

export const money = (x: number) => (!isFinite(x) ? '—' : x >= 100 ? `$${Math.round(x).toLocaleString('en-US')}` : `$${x.toFixed(2)}`);
