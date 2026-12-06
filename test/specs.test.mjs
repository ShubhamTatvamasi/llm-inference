/* Invariant tests for the numeric core: the first-order performance model, the KV-cache maths,
   and the agreement between the slim calculator GPU list (gpus.ts) and the full catalog
   (accelerators.ts). Run with:  npm test   (node --import ./test/register.mjs --test test/) */
import { describe, test } from 'node:test';
import assert from 'node:assert/strict';

import { GPUS, getGPU } from '../src/data/gpus.ts';
import { MODELS, contextError, fullAttentionLayers, getModel, kvBytesForContext, kvBytesPerToken, kvBytesPerGpu, kvReplication } from '../src/data/hardware.ts';
import { ACCELS } from '../src/data/accelerators.ts';
import { decodeCeiling, isSram, placement, priceMid } from '../src/data/accelType.ts';
import { attnFlops, attnFlopsPerCtx, peakFlops, prefillAttnFlops, touchedWeightBytes, evaluate, memory, decodeStep, linkPerDir } from '../src/components/lab/labModel.ts';
import { DEFAULT, EXERCISES, PRESETS, TPS, summarize, suggest, normalizeState } from '../src/components/lab/labCoach.ts';
import { LAB_GPUS, getLabAccel, getLabGPU, labEligible, maxLabTP, resolveLabGPUId } from '../src/components/lab/labCatalog.ts';
import { toGPU } from '../src/components/hw/hwShared.ts';
import { plan, stepTime } from '../src/components/viz/capacityModel.ts';

const llama8b = getModel('llama3-8b');
const llama2 = getModel('llama2-7b');
const deepseek = getModel('deepseek-v3');
const kimi = getModel('kimi-k2');
const gpt20 = getModel('gpt-oss-20b');
const mixtral = getModel('mixtral-8x7b');
const h100 = getGPU('h100');

describe('KV-cache bytes', () => {
  test('Llama 3.1 8B in BF16 is 128 KiB per token (the number quoted in the chapter)', () => {
    assert.equal(kvBytesPerToken(llama8b, 2), 131072); // 2 × 32 layers × 8 kv heads × 128 d_head × 2 B
  });
  test('MHA Llama 2 7B is 4× larger (32 KV heads)', () => {
    assert.equal(kvBytesPerToken(llama2, 2), 2 * 32 * 32 * 128 * 2); // 524288
  });
  test('MLA (DeepSeek-V3) caches the compressed latent only', () => {
    assert.equal(kvBytesPerToken(deepseek, 2), 61 * 576 * 2); // layers × mlaDim × bytes
  });
});

describe('KV replication under tensor parallelism', () => {
  test('GQA: heads shard until TP exceeds the KV-head count, then replicate', () => {
    assert.equal(kvReplication(llama8b, 1), 1);   // 8 heads, 1 GPU
    assert.equal(kvReplication(llama8b, 8), 1);   // 8 heads, 8 GPUs → one head each
    assert.equal(kvReplication(llama8b, 16), 2);  // 8 heads, 16 GPUs → each head on 2 ranks
  });
  test('MLA: every rank keeps the full latent', () => {
    assert.equal(kvReplication(deepseek, 8), 8);
  });
  test('per-GPU KV is consistent with the replication factor', () => {
    for (const tp of [1, 2, 4, 8, 16]) {
      assert.ok(Math.abs(kvBytesPerGpu(llama8b, tp) * tp / kvReplication(llama8b, tp) - kvBytesPerToken(llama8b)) < 1e-6);
    }
    // GQA: doubling TP beyond the KV-head count doesn't change per-GPU KV
    assert.equal(kvBytesPerGpu(llama8b, 8), kvBytesPerGpu(llama8b, 16));
  });
});

describe('weight reads (MoE "touched experts")', () => {
  test('dense models always read all parameters', () => {
    assert.equal(touchedWeightBytes(llama8b, 2, 1), llama8b.params * 2);
    assert.equal(touchedWeightBytes(llama8b, 2, 1000), llama8b.params * 2);
  });
  test('MoE reads the active set at batch 1 and approaches every expert for a large batch', () => {
    const b1 = touchedWeightBytes(mixtral, 1, 1);
    const bBig = touchedWeightBytes(mixtral, 1, 4096);
    assert.ok(b1 >= mixtral.activeParams && b1 < mixtral.params, `batch-1 read ${b1} outside (active, total)`);
    assert.ok(bBig > b1 && bBig < mixtral.params * 1.01);
  });
  test('MoE weight reads grow monotonically with the batch', () => {
    let prev = 0;
    for (const b of [1, 2, 4, 8, 16, 64, 256]) {
      const v = touchedWeightBytes(mixtral, 1, b);
      assert.ok(v >= prev, `read fell at B=${b}`);
      prev = v;
    }
  });
});

describe('precision → tensor-core peak (peakFlops)', () => {
  test('BF16 weights run at BF16 peak', () => {
    assert.equal(peakFlops(h100, 2), h100.bf16TF * 1e12);
  });
  test('FP8 weights fall back to INT8 on chips without FP8 (A100)', () => {
    assert.equal(peakFlops(getGPU('a100'), 1), getGPU('a100').int8TOPS * 1e12);
  });
  test('4-bit weights use FP4 tensor cores where available (B200)', () => {
    assert.equal(peakFlops(getGPU('b200'), 0.5), getGPU('b200').fp4TF * 1e12);
  });
  test('4-bit weights without FP4 or FP8 fall back to BF16, not INT8 (A100)', () => {
    assert.equal(peakFlops(getGPU('a100'), 0.5), getGPU('a100').bf16TF * 1e12);
  });
});

describe('decode step', () => {
  test('is decomposed consistently: tMem = weights + KV, step ≥ tMem + comm', () => {
    const d = decodeStep({ model: llama8b, gpu: h100, tp: 1, wBytes: 2, kvBytes: 2, prompt: 2048, output: 512, batch: 1 });
    assert.ok(Math.abs(d.tMem - (d.tWeights + d.tKV)) < 1e-12);
    assert.ok(d.step >= d.tMem + d.tComm);
    assert.ok(d.step > 0 && d.ctx === 2048 + 256);
  });
  test('single-stream BF16 decode is memory-bound and dominated by weights', () => {
    const d = decodeStep({ model: llama8b, gpu: h100, tp: 1, wBytes: 2, kvBytes: 2, prompt: 2048, output: 512, batch: 1 });
    assert.equal(d.bound, 'weights');
    assert.ok(d.tWeights > d.tKV);
  });
  test('tensor parallelism reduces the weight read per GPU', () => {
    const one = decodeStep({ model: llama8b, gpu: h100, tp: 1, wBytes: 2, kvBytes: 2, prompt: 2048, output: 512, batch: 1 });
    const two = decodeStep({ model: llama8b, gpu: h100, tp: 8, wBytes: 2, kvBytes: 2, prompt: 2048, output: 512, batch: 1 });
    assert.ok(two.tWeights < one.tWeights); // ¼ still visible once comm/overhead are excluded
  });
});

describe('memory budgeting', () => {
  test('the default Lab setup (8B BF16 on 1×H100, b=32) fits with headroom', () => {
    const m = memory({ model: llama8b, gpu: h100, tp: 1, wBytes: 2, kvBytes: 2, prompt: 2048, output: 512, batch: 32 });
    assert.ok(m.fits);
    assert.ok(m.maxSeqs >= 32, `only ${m.maxSeqs} sequences fit`);
  });
  test('a 70B BF16 model does not fit on one RTX 4090', () => {
    const m = memory({ model: getModel('llama3-70b'), gpu: getGPU('rtx4090'), tp: 1, wBytes: 2, kvBytes: 2, prompt: 1024, output: 256, batch: 1 });
    assert.ok(!m.fits || m.maxSeqs < 1);
  });
});

describe('evaluate (end to end)', () => {
  test('throughput equals per-user speed × batch, and cost is finite', () => {
    const r = evaluate({ model: llama8b, gpu: h100, tp: 1, wBytes: 2, kvBytes: 2, prompt: 2048, output: 512, batch: 32 });
    assert.ok(Math.abs(r.total - r.perUser * 32) < 1e-6);
    assert.ok(r.ttft > 0 && r.e2e > r.ttft && r.perUser > 1 && r.perUser < 500);
    assert.ok(r.costPerM > 0 && r.step > 0);
  });
  test('bigger batch grows total throughput', () => {
    const b1 = evaluate({ model: llama8b, gpu: h100, tp: 1, wBytes: 2, kvBytes: 2, prompt: 2048, output: 512, batch: 1 });
    const b64 = evaluate({ model: llama8b, gpu: h100, tp: 1, wBytes: 2, kvBytes: 2, prompt: 2048, output: 512, batch: 64 });
    assert.ok(b64.total > b1.total);
  });
  test('prefill-heavy throughput follows the full request cycle without a 95% cap', () => {
    const input = { model: llama8b, gpu: h100, tp: 1, wBytes: 2, kvBytes: 2, prompt: 8192, output: 16, batch: 48 };
    const r = evaluate(input);
    const cycle = (input.output * r.step) / input.batch + r.pf.tCompute;
    assert.ok(r.pfShare > 0.95, `expected prefill-heavy setup, got ${r.pfShare}`);
    assert.ok(Math.abs(r.total - input.output / cycle) < 1e-9);
    assert.ok(Math.abs(r.reqPerS - 1 / cycle) < 1e-12);
    assert.ok(Math.abs(r.tpot - input.batch * cycle / input.output) < 1e-12);
    assert.ok(Math.abs(r.total - r.perUser * input.batch) < 1e-9);
  });
});

describe('capacity planning', () => {
  test('uses the Lab decode arithmetic, including tensor-parallel activation traffic', () => {
    const input = { model: llama8b, gpu: h100, tp: 8, wBytes: 2, kvBytes: 2, prompt: 2048, output: 512, batch: 64 };
    const lab = decodeStep(input);
    const capacity = stepTime(input.model, input.gpu, input.tp, input.wBytes, input.kvBytes, input.batch, input.prompt + input.output / 2);
    assert.ok(Math.abs(capacity - lab.step) < 1e-12, `capacity ${capacity} != Lab ${lab.step}`);
    assert.ok(lab.tComm > 2 * input.model.layers * 12e-6 * Math.log2(input.tp), 'test must exercise the bandwidth term');
  });
  test('produces a deployment with at least the requested GPUs and a sane TPOT', () => {
    const p = plan({ model: getModel('llama3-70b'), gpu: h100, tp: 2, wBytes: 1, kvBytes: 1, prompt: 3000, output: 500, rps: 1, tpotSlo: 200, ttftSlo: 10, util: 0.7 });
    assert.ok(p.gpus >= 2 && Math.abs(p.gpus % 2) < 1e-9);
    assert.ok(p.tpot > 0 && p.costPerM > 0 && p.ttft > 0);
  });
  test('more traffic → more replicas', () => {
    const low = plan({ model: getModel('llama3-70b'), gpu: h100, tp: 2, wBytes: 1, kvBytes: 1, prompt: 3000, output: 500, rps: 0.1, tpotSlo: 200, ttftSlo: 10, util: 0.7 });
    const high = plan({ model: getModel('llama3-70b'), gpu: h100, tp: 2, wBytes: 1, kvBytes: 1, prompt: 3000, output: 500, rps: 50, tpotSlo: 200, ttftSlo: 10, util: 0.7 });
    assert.ok(high.gpus >= low.gpus);
  });
  test('zero full-length KV slots produces no fictitious batch-1 timings', () => {
    const p = plan({ model: llama8b, gpu: getGPU('rtx4090'), tp: 1, wBytes: 2, kvBytes: 2, prompt: 32000, output: 4000, rps: 1, tpotSlo: 200, ttftSlo: 10, util: 0.7 });
    assert.ok(p.weightsFit && p.fits);
    assert.equal(p.maxSeqMem, 0);
    assert.equal(p.hasSequenceCapacity, false);
    assert.equal(p.C, 0);
    assert.equal(p.limitedBy, 'none');
    assert.ok(Number.isNaN(p.tpot) && Number.isNaN(p.e2e));
  });
  test('contexts beyond the model window are invalid, not costed', () => {
    const p = plan({ model: llama2, gpu: h100, tp: 1, wBytes: 2, kvBytes: 2, prompt: 4000, output: 97, rps: 1, tpotSlo: 200, ttftSlo: 10, util: 0.7 });
    assert.match(p.contextError, /4,096-token context window/);
    assert.equal(p.hasSequenceCapacity, false);
    assert.ok(Number.isNaN(p.tpot));
    assert.equal(contextError(llama2, 4000, 96), null);
  });
  test('Lab summaries reject an output that alone exceeds the context window', () => {
    const s = summarize({ m: 'llama2-7b', g: 'h100', tp: 1, w: 'bf16', kv: 'bf16', p: 512, o: 8192, b: 1, s: 0 });
    assert.match(s.context, /context window/);
    assert.equal(s.fits, false);
  });
});

describe('calculator GPU list ↔ full catalog (no silent drift)', () => {
  const byCalc = new Map(ACCELS.filter((a) => a.calc).map((a) => [a.calc, a]));
  test('every GPU in gpus.ts comes from a catalog entry with that calc id', () => {
    assert.equal(GPUS.length, byCalc.size);
    assert.deepEqual(new Set(GPUS.map((g) => g.id)), new Set(byCalc.keys()));
    for (const g of GPUS) assert.ok(byCalc.has(g.id), `no catalog entry with calc="${g.id}"`);
  });
  test('numeric specs match the catalog exactly', () => {
    for (const g of GPUS) {
      const a = byCalc.get(g.id);
      assert.ok(a, `${g.id} missing from catalog`);
      assert.equal(g.memGB, a.memGB, `${g.id} memGB`);
      assert.equal(g.bwTBs, a.bwTBs, `${g.id} bwTBs`);
      assert.equal(g.bf16TF, a.bf16 ?? 0, `${g.id} bf16TF`);
      assert.equal(g.fp8TF, a.fp8 ?? null, `${g.id} fp8TF`);
      assert.equal(g.fp4TF, a.fp4 ?? null, `${g.id} fp4TF`);
      assert.equal(g.int8TOPS, a.int8 ?? null, `${g.id} int8TOPS`);
      assert.equal(g.linkGBs, a.link?.GBs ?? 32, `${g.id} linkGBs`);
      assert.equal(g.sms, a.cores ?? 0, `${g.id} sms`);
      assert.equal(g.l2MB, a.sramMB ?? 0, `${g.id} l2MB`);
      assert.equal(g.smemKB, a.smemKB ?? 0, `${g.id} smemKB`);
      const want = a.price ? Math.round(((a.price[0] + a.price[1]) / 2) * 100) / 100 : 0;
      assert.equal(g.pricePerHr, want, `${g.id} pricePerHr`);
    }
  });
  test('getGPU resolves every id and ids are unique', () => {
    assert.equal(new Set(GPUS.map((g) => g.id)).size, GPUS.length);
    for (const g of GPUS) assert.equal(getGPU(g.id).id, g.id);
  });
});

describe('catalog sanity', () => {
  test('every chip has positive, finite specs and a source', () => {
    for (const a of ACCELS) {
      assert.ok(a.memGB > 0 && a.bwTBs > 0, `${a.id} must have memory + bandwidth`);
      assert.ok(Number.isFinite(a.bwTBs), `${a.id} bwTBs finite`);
      assert.ok((a.sources ?? []).length > 0, `${a.id} needs at least one source`);
    }
  });
  test('decode ceiling rises with bandwidth', () => {
    const w = 16.06e9; // Llama 8B in BF16
    const h1 = ACCELS.find((a) => a.calc === 'h100');
    const h2 = ACCELS.find((a) => a.calc === 'h200');
    assert.ok(h1 && h2, 'catalog needs calc ids h100/h200');
    assert.ok(decodeCeiling(h2, w) > decodeCeiling(h1, w));
  });
  test('priced catalog entries have a finite midpoint for cost math', () => {
    for (const a of ACCELS) {
      if (a.price) { const m = priceMid(a); assert.ok(m != null && m > 0 && Number.isFinite(m), `${a.id} price midpoint`); }
    }
  });
});

describe('Hardware Fit topology', () => {
  test('leaving a two-GPU NVLink bridge falls back to per-direction PCIe bandwidth', () => {
    const a = ACCELS.find((x) => x.id === 'a100-80gb-pcie');
    assert.ok(a);
    const bridged = toGPU(a, 2);
    const pcie = toGPU(a, 4);
    assert.equal(linkPerDir(bridged), 300e9);
    assert.equal(linkPerDir(pcie), 32e9);
    assert.ok(linkPerDir(pcie) < linkPerDir(bridged));
  });
});

describe('Lab accelerator catalog', () => {
  const expected = ACCELS.filter(labEligible);
  test('is derived from the eligible ACCELS rather than copied into gpus.ts', () => {
    assert.ok(expected.length >= 50, `only ${expected.length} eligible catalog entries`);
    assert.equal(LAB_GPUS.length, expected.length);
    assert.equal(LAB_GPUS.length, new Set(LAB_GPUS.map((g) => g.id)).size, 'canonical ids must be unique');
    assert.equal(LAB_GPUS.length, new Set(LAB_GPUS.map((g) => g.accelId)).size, 'catalog ids must be unique');
    for (const g of LAB_GPUS) {
      const a = getLabAccel(g.accelId);
      assert.ok(a, `${g.id} must resolve to a catalog entry`);
      assert.equal(g.id, a.calc ?? a.id);
      assert.equal(g.bf16TF, a.bf16);
      assert.equal(g.memGB, a.memGB);
      assert.equal(g.bwTBs, a.bwTBs);
    }
  });

  test('legacy share ids are aliases of the same catalog entries', () => {
    for (const g of GPUS) {
      const a = ACCELS.find((x) => x.calc === g.id);
      assert.ok(a, `${g.id} lost its calc mapping`);
      assert.equal(resolveLabGPUId(g.id), g.id);
      assert.equal(getLabGPU(g.id).accelId, a.id);
      assert.equal(getLabGPU(a.id).id, g.id, `${a.id} should preserve the legacy canonical id`);
      assert.equal(getLabGPU(g.id).pricePerHr, g.pricePerHr);
    }
  });

  test('missing prices stay unavailable and are never zero', () => {
    const unpriced = expected.filter((a) => a.price == null);
    assert.ok(unpriced.length > 0);
    assert.equal(LAB_GPUS.filter((g) => g.pricePerHr == null).length, unpriced.length);
    for (const a of unpriced) {
      const g = getLabGPU(a.calc ?? a.id);
      assert.equal(g.pricePerHr, null, `${g.id} must not invent a price`);
      assert.notEqual(g.pricePerHr, 0);
    }
  });

  test('TP is capped at a documented non-multi-node scale-up domain', () => {
    for (const g of LAB_GPUS) {
      const a = getLabAccel(g.accelId);
      const max = maxLabTP(g.id);
      assert.ok(max >= 1 && TPS.includes(max), `${g.id} cap ${max} must be a Lab choice`);
      for (const tp of TPS.filter((t) => t <= max)) {
        const selected = getLabGPU(g.id, tp);
        assert.notEqual(placement(a, tp), 'multi-node', `${g.id} at TP=${tp} crossed nodes`);
        assert.ok(selected.bf16TF > 0 && selected.linkGBs > 0, `${g.id} at TP=${tp} has unusable topology`);
      }
    }
    // Local unified-memory devices without a documented multi-device link do not pretend to be
    // an eight-card PCIe server. A server card still gets its normal 8-GPU host.
    assert.equal(maxLabTP('apple-m3-ultra'), 1);
    assert.equal(maxLabTP('l40s'), 8);
    assert.equal(maxLabTP('gb200'), 64);
  });

  test('A100 PCIe changes topology with the selected TP', () => {
    assert.equal(linkPerDir(getLabGPU('a100-80gb-pcie', 1)), 300e9);
    assert.equal(linkPerDir(getLabGPU('a100-80gb-pcie', 2)), 300e9);
    assert.equal(linkPerDir(getLabGPU('a100-80gb-pcie', 4)), 32e9);
  });

  test('unpriced hardware is explorable but never cost-ranked', () => {
    const st = { ...DEFAULT, g: 'gb200', tp: 1 };
    const s = summarize(st);
    assert.equal(s.fits, true);
    assert.ok(Number.isFinite(s.total) && s.total > 0);
    assert.ok(Number.isNaN(s.cost), 'unpriced hardware must not produce a numeric cost');

    const choices = suggest(st);
    assert.ok(choices.length > 0);
    for (const choice of choices.filter((x) => x.ch === 'gpu')) {
      assert.ok(Number.isFinite(choice.cost) && choice.cost > 0, 'hardware switches must be priced');
      assert.ok(getLabAccel(choice.st.g).price, 'hardware switch must resolve to a catalog-priced id');
    }
    for (const choice of suggest({ ...DEFAULT })) assert.ok(Number.isFinite(choice.cost) && choice.cost > 0);
  });
});

describe('MODELS catalog', () => {
  test('models are internally consistent and large enough for the Lab', () => {
    assert.ok(MODELS.length >= 18, `only ${MODELS.length} models`);
    assert.equal(MODELS.length, new Set(MODELS.map((m) => m.id)).size, 'model ids must be unique');
    for (const m of MODELS) {
      assert.ok(m.params > 0 && m.layers > 0 && m.hidden > 0, `${m.id} positive dims`);
      assert.ok(m.activeParams > 0 && m.activeParams <= m.params, `${m.id} active <= total`);
      assert.ok(Number.isInteger(m.layers) && Number.isInteger(m.heads) && Number.isInteger(m.kvHeads), `${m.id} integer shape`);
      assert.ok(m.heads > 0 && m.kvHeads > 0 && m.heads % m.kvHeads === 0, `${m.id} query heads must shard evenly into KV heads`);
      assert.ok(m.maxCtx >= 4096 && Number.isFinite(kvBytesPerToken(m, 2)), `${m.id} context and KV`);
      assert.ok(m.source.startsWith('https://huggingface.co/'), `${m.id} needs an auditable model source`);
      assert.equal(new URL(m.source).protocol, 'https:', `${m.id} source must be a URL`);
      if (!m.experts) assert.equal(m.activeParams, m.params, `${m.id} dense active params must equal total`);
      if (m.experts) assert.ok(m.experts.active <= m.experts.total && m.experts.active >= 1, `${m.id} expert counts`);
      if (m.attn === 'MLA') assert.ok(m.mlaDim > 0, `${m.id} MLA needs a latent dimension`);
      if (m.attentionPattern) {
        const p = m.attentionPattern;
        assert.ok(p.slidingWindow > 0 && p.slidingLayers > 0 && p.slidingLayers < m.layers, `${m.id} sliding pattern`);
        assert.notEqual(m.attn, 'MLA', `${m.id} MLA + sliding is not modelled`);
      }
    }
  });

  test('covers small dense, large dense, MoE and MLA entries', () => {
    assert.ok(MODELS.some((m) => !m.experts && m.params < 10e9));
    assert.ok(MODELS.some((m) => !m.experts && m.params > 100e9));
    assert.ok(MODELS.some((m) => m.experts && m.experts.total > 100));
    assert.ok(MODELS.some((m) => m.attn === 'MLA'));
  });

  test('sliding attention uses windowed KV and FLOPs after the window fills', () => {
    const fullPerToken = kvBytesPerToken(gpt20, 2);
    assert.equal(kvBytesForContext(gpt20, 128), fullPerToken * 128);
    const perLayerToken = 2 * gpt20.kvHeads * gpt20.headDim * 2;
    assert.equal(kvBytesForContext(gpt20, 256), perLayerToken * (12 * 256 + 12 * 128));
    assert.ok(kvBytesForContext(gpt20, 256) < fullPerToken * 256);
    assert.equal(attnFlops(gpt20, 128), attnFlopsPerCtx(gpt20) * 128);
    assert.ok(attnFlops(gpt20, 256) < attnFlopsPerCtx(gpt20) * 256);
    assert.equal(kvBytesForContext(deepseek, 100), kvBytesPerToken(deepseek, 2) * 100);
  });

  test('sliding prefill keeps the full-prefix convention and adds one window per later token', () => {
    const w = gpt20.attentionPattern.slidingWindow;
    const perLayer = 2 * gpt20.heads * gpt20.headDim;
    const fullPrefix = (tokens) => perLayer * gpt20.layers * tokens * tokens;
    const expected = (tokens) => perLayer * (
      fullAttentionLayers(gpt20) * tokens * tokens
      + gpt20.attentionPattern.slidingLayers * (tokens <= w ? tokens * tokens : tokens * w)
    );

    // The boundary is identical to the full-attention formula: all layers still fit in the window.
    assert.equal(prefillAttnFlops(gpt20, 128), fullPrefix(128));
    assert.equal(prefillAttnFlops(gpt20, 128), perLayer * gpt20.layers * 128 * 128);

    // At 129 the first 128 tokens keep the full-prefix approximation and token 129 adds a
    // 128-token window: 128² + 128, not 129·128 − 128·127/2.
    assert.equal(prefillAttnFlops(gpt20, 129), expected(129));
    assert.equal(expected(129), perLayer * (fullAttentionLayers(gpt20) * 129 * 129 + gpt20.attentionPattern.slidingLayers * (128 * 128 + 128)));
    assert.equal(prefillAttnFlops(gpt20, 256), expected(256));
    assert.ok(prefillAttnFlops(gpt20, 256) < fullPrefix(256));
  });

  test('new MoE and MLA architectures use the configured dimensions', () => {
    assert.equal(kvBytesPerToken(kimi, 2), 61 * 576 * 2);
    assert.equal(kvBytesForContext(kimi, 4096), 61 * 576 * 2 * 4096);
    const gptRead = touchedWeightBytes(gpt20, 1, 1);
    assert.ok(gptRead >= gpt20.activeParams && gptRead < gpt20.params);
    assert.ok(touchedWeightBytes(gpt20, 1, 128) > gptRead);
    const kimiRead = touchedWeightBytes(kimi, 1, 1);
    assert.ok(kimiRead >= kimi.activeParams && kimiRead < kimi.params);
    assert.equal(getModel('deepseek-r1').maxCtx, 163840);
    assert.equal(gpt20.attentionPattern.slidingWindow, 128);
    assert.equal(kimi.experts.total, 384);
    assert.equal(kimi.experts.shared, 1);
  });
});

describe('latest open-weight models', () => {
  const NEW_IDS = [
    'llama4-scout', 'llama4-maverick', 'gemma3-27b', 'deepseek-v32-exp',
    'qwen3-next-80b-a3b', 'glm-46', 'minimax-m2', 'mistral-large-3',
    'jamba-15-large', 'kimi-k2-thinking', 'qwen3-coder-480b-a35b',
  ];
  const scout = getModel('llama4-scout');
  const maverick = getModel('llama4-maverick');
  const gemma = getModel('gemma3-27b');
  const dsa = getModel('deepseek-v32-exp');
  const qwen = getModel('qwen3-next-80b-a3b');
  const jamba = getModel('jamba-15-large');

  test('catalog reaches 30 models and contains every new id', () => {
    assert.ok(MODELS.length >= 30, `only ${MODELS.length} models`);
    for (const id of NEW_IDS) assert.ok(getModel(id), `${id} is missing`);
    assert.equal(getModel('llama4-scout').maxCtx, 10485760);
    assert.equal(getModel('llama4-maverick').maxCtx, 1048576);
    assert.equal(getModel('glm-46').maxCtx, 202752);
    assert.equal(getModel('minimax-m2').experts.shared, undefined);
  });

  test('chunked, sliding and hybrid metadata agree with the layer counts', () => {
    for (const m of [scout, maverick]) {
      assert.equal(m.attentionPattern.kind, 'chunked');
      assert.equal(m.attentionPattern.slidingWindow, 8192);
      assert.equal(m.attentionPattern.slidingLayers, 36);
      assert.equal(fullAttentionLayers(m), 12);
      assert.equal(m.attentionPattern.slidingLayers + fullAttentionLayers(m), m.layers);
    }
    assert.equal(gemma.attentionPattern.kind, 'sliding');
    assert.equal(gemma.attentionPattern.slidingWindow, 1024);
    assert.equal(gemma.attentionPattern.slidingLayers, 52);
    assert.equal(fullAttentionLayers(gemma), 10);
    assert.equal(gemma.attentionPattern.slidingLayers + fullAttentionLayers(gemma), gemma.layers);

    assert.equal(qwen.recurrentAttention.kind, 'gated-delta-net');
    assert.equal(qwen.recurrentAttention.layers + qwen.recurrentAttention.fullLayers, qwen.layers);
    assert.equal(qwen.recurrentAttention.layers, 36);
    assert.equal(qwen.recurrentAttention.fullLayers, 12);
    assert.equal(qwen.recurrentAttention.stateElemsPerLayer, 548864);
    assert.equal(qwen.recurrentAttention.updateFlopsPerTokenPerLayer, 2097152);

    assert.equal(jamba.recurrentAttention.kind, 'mamba');
    assert.equal(jamba.recurrentAttention.layers + jamba.recurrentAttention.fullLayers, jamba.layers);
    assert.equal(jamba.recurrentAttention.layers, 63);
    assert.equal(jamba.recurrentAttention.fullLayers, 9);
    assert.equal(jamba.recurrentAttention.stateElemsPerLayer, 311296);
    assert.equal(jamba.recurrentAttention.updateFlopsPerTokenPerLayer, 1048576);

    assert.deepEqual(dsa.sparseAttention, { topK: 2048, indexerHeads: 64, indexerHeadDim: 128 });
  });

  test('Gemma 3 27B mixes 52 sliding layers with 10 full layers exactly', () => {
    const perLayerToken = 2 * gemma.kvHeads * gemma.headDim * 2;
    assert.equal(kvBytesForContext(gemma, 2048, 2), perLayerToken * (10 * 2048 + 52 * 1024));
  });

  test('Llama 4 chunked decode uses the current chunk position, not a window', () => {
    const perLayer = 4 * scout.heads * scout.headDim;
    // At 8193 tokens the 36 chunked layers are one token into their next 8K chunk; 12 layers are full.
    assert.equal(attnFlops(scout, 8193), perLayer * (12 * 8193 + 36 * 1));
    assert.equal(attnFlops(scout, 8192), perLayer * (12 * 8192 + 36 * 8192));
    assert.equal(attnFlops(scout, 1048576), perLayer * (12 * 1048576 + 36 * 8192));
  });

  test('Llama 4 chunked prefill uses exact first-order chunk pairs', () => {
    const perLayer = 2 * scout.heads * scout.headDim;
    const pairs = 8192 * 8192 + 808 * 808;
    assert.equal(prefillAttnFlops(scout, 9000), perLayer * (12 * 9000 * 9000 + 36 * pairs));
  });

  test('Qwen3-Next hybrid KV is context-growing full layers plus fixed recurrent state', () => {
    const perLayerToken = 2 * qwen.kvHeads * qwen.headDim * 2;
    const fixedState = 36 * 548864 * 2;
    assert.equal(kvBytesForContext(qwen, 2048, 2), perLayerToken * (12 * 2048) + fixedState);
    assert.equal(kvBytesForContext(qwen, 0, 2), fixedState);
    assert.equal(kvBytesForContext(qwen, 262144, 2), perLayerToken * (12 * 262144) + fixedState);
    assert.ok(Number.isNaN(kvBytesForContext(qwen, -1, 2)));
    assert.ok(Number.isNaN(kvBytesForContext(qwen, Infinity, 2)));
    // The context-growing per-token bound uses only the 12 full layers.
    assert.equal(kvBytesPerToken(qwen, 2), perLayerToken * 12);
  });

  test('Qwen3-Next recurrent update work is context-independent', () => {
    const perLayerFullToken = 4 * qwen.heads * qwen.headDim;
    const update = 36 * 2097152;
    assert.equal(attnFlops(qwen, 1000), perLayerFullToken * 12 * 1000 + update);
    assert.equal(attnFlops(qwen, 5000), perLayerFullToken * 12 * 5000 + update);
    assert.equal(attnFlops(qwen, 5000) - attnFlops(qwen, 1000), perLayerFullToken * 12 * 4000);
    assert.equal(prefillAttnFlops(qwen, 1000), 2 * qwen.heads * qwen.headDim * 12 * 1000 * 1000 + update * 1000);
  });

  test('Jamba fixed Mamba state plus 9 full layers matches the paper-scale KV', () => {
    const perLayerToken = 2 * jamba.kvHeads * jamba.headDim * 2;
    const fullKv = perLayerToken * 9 * 262144;
    const fixedState = 63 * 311296 * 2;
    assert.equal(kvBytesForContext(jamba, 262144, 2), fullKv + fixedState);
    assert.ok(Math.abs((fullKv + fixedState) / 9e9 - 1) < 0.1, 'expected roughly the paper’s 9 GB KV claim');
    assert.equal(attnFlops(jamba, 2048), 4 * jamba.heads * jamba.headDim * 9 * 2048 + 63 * 1048576);
  });

  test('DSA retains full MLA KV while capping only main-attention compute', () => {
    assert.equal(kvBytesPerToken(dsa, 2), 61 * 576 * 2);
    assert.equal(kvBytesForContext(dsa, 4096, 2), 61 * 576 * 2 * 4096);
    const perCtx = 2 * dsa.layers * dsa.heads * (dsa.mlaDim + (dsa.mlaDim - 64));
    const indexer = 2 * dsa.layers * 64 * 128;
    assert.equal(attnFlops(dsa, 2048), perCtx * 2048 + indexer * 2048);
    assert.equal(attnFlops(dsa, 2049), perCtx * 2048 + indexer * 2049);
    assert.equal(attnFlops(dsa, 2049) - attnFlops(dsa, 2048), indexer, 'the indexer keeps growing past top-k');
    assert.equal(prefillAttnFlops(dsa, 4096), 2 * dsa.layers * dsa.heads * dsa.headDim * 4096 * 2048 + dsa.layers * 64 * 128 * 4096 * 4096);
  });
});

describe('Lab presets, exercises and share state', () => {
  const valid = (st) => {
    assert.ok(MODELS.some((m) => m.id === st.m), `${st.m} is not a model`);
    assert.ok(resolveLabGPUId(st.g), `${st.g} is not a Lab accelerator`);
    assert.ok(TPS.includes(st.tp) && st.tp <= maxLabTP(st.g), `${st.g} cannot use TP=${st.tp}`);
  };

  test('default, every preset and every exercise start resolve', () => {
    valid(DEFAULT);
    for (const p of PRESETS) { valid(p.st); assert.ok(p.look.length > 20, `${p.name} needs an explanation`); }
    for (const ex of EXERCISES) { valid(ex.start); assert.ok(ex.id && ex.check); }
  });

  test('old GPU aliases and oversized TP are normalized safely', () => {
    const aliased = normalizeState({ ...DEFAULT, g: 'h100-sxm', tp: 64 });
    assert.equal(aliased.g, 'h100');
    assert.equal(aliased.tp, 8);
    assert.equal(normalizeState({ ...DEFAULT, g: 'not-a-gpu', m: 'not-a-model' }).g, DEFAULT.g);
  });

  test('unpriced presets only suggest moves that raise total throughput by at least 3%', () => {
    const preset = PRESETS.find((p) => p.st.m === 'kimi-k2');
    assert.ok(preset, 'Rack-scale MLA Kimi preset must exist');
    const cur = summarize(preset.st);
    assert.ok(cur.ok, 'the Kimi preset is a working setup');
    assert.ok(Number.isNaN(cur.cost), 'GB200 has no catalogue hourly price');

    const choices = suggest(preset.st, 10);
    assert.ok(choices.length > 0, 'the Kimi preset should still offer throughput wins');
    assert.ok(summarize({ ...preset.st, tp: 8 }).total < cur.total, 'the 8× GPU move is slower');
    assert.ok(!choices.some((s) => s.label === '8× GPUs'), 'a move that lowers total throughput must not be suggested');
    for (const s of choices.filter((x) => x.ch !== 'gpu')) {
      assert.ok(Number.isFinite(s.dTotal) && s.dTotal >= 0.03, `${s.label} must improve total throughput by at least 3%`);
      assert.ok(summarize(s.st).total >= cur.total * 1.03, `${s.label} must beat the current total throughput`);
    }
  });

  test('every exercise has a reachable solution at its fixed workload', () => {
    const solutions = {
      fit: { w: 'int4', tp: 2 },
      batch: { b: 64 },
      context: { kv: 'fp8' },
      cost: { w: 'fp8', kv: 'fp8', b: 96 },
      hardware: { g: 'b200', tp: 4, w: 'fp8', kv: 'fp8', b: 384 },
    };
    for (const ex of EXERCISES) {
      const st = { ...ex.start, ...solutions[ex.id] };
      const s = summarize(st);
      assert.ok(ex.check(st, s), `${ex.id} has no reachable tested solution`);
    }
  });
});
