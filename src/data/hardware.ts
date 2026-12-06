import { type GPU, GPUS, getGPU } from './gpus';
export { type GPU, GPUS, getGPU };

/* Shared, reusable reference numbers so every chapter quotes the same specs.
   GPU numbers come from src/data/gpus.ts (the calculator list, in sync with the full catalog in
   accelerators.ts — verified by test/specs.test.mjs). They are spec-sheet peak, DENSE (no 2:4
   sparsity). Treat as approximate. Model numbers come from the public model configs. */

export interface Model {
  id: string;
  name: string;
  params: number;        // total parameters
  activeParams: number;  // parameters used per token (== params for dense)
  layers: number;
  hidden: number;
  heads: number;         // query heads
  kvHeads: number;       // KV heads (== heads → MHA, 1 → MQA, else GQA)
  headDim: number;
  ffn: number;           // MLP intermediate size (per expert for MoE)
  vocab: number;
  maxCtx: number;
  attn: 'MHA' | 'GQA' | 'MQA' | 'MLA';
  mlaDim?: number;       // MLA: cached latent + rope dims per token per layer
  experts?: { total: number; active: number; shared?: number };
  /** Mixed sliding/full attention. Other layers attend to the whole context. */
  attentionPattern?: { slidingWindow: number; slidingLayers: number };
  /** Official config or model card used for the architecture and parameter counts. */
  source: string;
  /** Explicit scope or approximation notes shown in the Lab. */
  notes?: string;
}

export const MODELS: Model[] = [
  { id: 'llama2-7b', name: 'Llama 2 7B (MHA)', params: 6.74e9, activeParams: 6.74e9, layers: 32, hidden: 4096, heads: 32, kvHeads: 32, headDim: 128, ffn: 11008, vocab: 32000, maxCtx: 4096, attn: 'MHA', source: 'https://huggingface.co/meta-llama/Llama-2-7b-hf/blob/main/config.json' },
  { id: 'llama3-8b', name: 'Llama 3.1 8B', params: 8.03e9, activeParams: 8.03e9, layers: 32, hidden: 4096, heads: 32, kvHeads: 8, headDim: 128, ffn: 14336, vocab: 128256, maxCtx: 131072, attn: 'GQA', source: 'https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/blob/main/config.json' },
  { id: 'llama32-1b', name: 'Llama 3.2 1B', params: 1.24e9, activeParams: 1.24e9, layers: 16, hidden: 2048, heads: 32, kvHeads: 8, headDim: 64, ffn: 8192, vocab: 128256, maxCtx: 131072, attn: 'GQA', source: 'https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct/blob/main/config.json' },
  { id: 'qwen3-4b', name: 'Qwen3 4B Instruct 2507', params: 4.0e9, activeParams: 4.0e9, layers: 36, hidden: 2560, heads: 32, kvHeads: 8, headDim: 128, ffn: 9728, vocab: 151936, maxCtx: 262144, attn: 'GQA', source: 'https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/main/config.json', notes: '4.0B is the marketed total; config supplies the architecture. Native 256K context.' },
  { id: 'qwen3-8b', name: 'Qwen3 8B', params: 8.2e9, activeParams: 8.2e9, layers: 36, hidden: 4096, heads: 32, kvHeads: 8, headDim: 128, ffn: 12288, vocab: 151936, maxCtx: 131072, attn: 'GQA', source: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
  { id: 'qwen3-14b', name: 'Qwen3 14B', params: 14.8e9, activeParams: 14.8e9, layers: 40, hidden: 5120, heads: 40, kvHeads: 8, headDim: 128, ffn: 17408, vocab: 151936, maxCtx: 40960, attn: 'GQA', source: 'https://huggingface.co/Qwen/Qwen3-14B/blob/main/config.json', notes: 'The config lists 40,960 positions, while the model card advertises 32,768 native context and 131,072 with YaRN; 40,960 is used for the KV maths and YaRN is not assumed here.' },
  { id: 'phi-4', name: 'Phi-4 14B', params: 14.7e9, activeParams: 14.7e9, layers: 40, hidden: 5120, heads: 40, kvHeads: 10, headDim: 128, ffn: 17920, vocab: 100352, maxCtx: 16384, attn: 'GQA', source: 'https://huggingface.co/microsoft/phi-4/blob/main/config.json', notes: '14.7B is the marketed total; config supplies the architecture.' },
  { id: 'mistral-small-24b', name: 'Mistral Small 3.1 24B', params: 24e9, activeParams: 24e9, layers: 40, hidden: 5120, heads: 32, kvHeads: 8, headDim: 128, ffn: 32768, vocab: 131072, maxCtx: 131072, attn: 'GQA', source: 'https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/blob/main/config.json', notes: 'Text-only approximation from text_config with the marketed 24B total; the vision tower is not modelled.' },
  { id: 'qwen3-32b', name: 'Qwen3 32B', params: 32.8e9, activeParams: 32.8e9, layers: 64, hidden: 5120, heads: 64, kvHeads: 8, headDim: 128, ffn: 25600, vocab: 151936, maxCtx: 131072, attn: 'GQA', source: 'https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json' },
  { id: 'llama3-70b', name: 'Llama 3.1 70B', params: 70.6e9, activeParams: 70.6e9, layers: 80, hidden: 8192, heads: 64, kvHeads: 8, headDim: 128, ffn: 28672, vocab: 128256, maxCtx: 131072, attn: 'GQA', source: 'https://huggingface.co/meta-llama/Llama-3.1-70B-Instruct/blob/main/config.json' },
  { id: 'llama3-405b', name: 'Llama 3.1 405B', params: 405e9, activeParams: 405e9, layers: 126, hidden: 16384, heads: 128, kvHeads: 8, headDim: 128, ffn: 53248, vocab: 128256, maxCtx: 131072, attn: 'GQA', source: 'https://huggingface.co/meta-llama/Llama-3.1-405B-Instruct/blob/main/config.json' },
  { id: 'mixtral-8x7b', name: 'Mixtral 8x7B (MoE)', params: 46.7e9, activeParams: 12.9e9, layers: 32, hidden: 4096, heads: 32, kvHeads: 8, headDim: 128, ffn: 14336, vocab: 32000, maxCtx: 32768, attn: 'GQA', experts: { total: 8, active: 2 }, source: 'https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/main/config.json' },
  { id: 'qwen3-30b-a3b', name: 'Qwen3 30B-A3B (MoE)', params: 30.5e9, activeParams: 3.3e9, layers: 48, hidden: 2048, heads: 32, kvHeads: 4, headDim: 128, ffn: 768, vocab: 151936, maxCtx: 131072, attn: 'GQA', experts: { total: 128, active: 8 }, source: 'https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json' },
  { id: 'qwen3-235b-a22b', name: 'Qwen3 235B-A22B (MoE)', params: 235e9, activeParams: 22e9, layers: 94, hidden: 4096, heads: 64, kvHeads: 4, headDim: 128, ffn: 1536, vocab: 151936, maxCtx: 40960, attn: 'GQA', experts: { total: 128, active: 8 }, source: 'https://huggingface.co/Qwen/Qwen3-235B-A22B/blob/main/config.json', notes: '235B total / 22B active from the model card. The config lists 40,960 positions; the model card advertises 32,768 native context and 131,072 with YaRN, which is not assumed here.' },
  { id: 'gpt-oss-20b', name: 'GPT-OSS 20B (MoE)', params: 21e9, activeParams: 3.6e9, layers: 24, hidden: 2880, heads: 64, kvHeads: 8, headDim: 64, ffn: 2880, vocab: 201088, maxCtx: 131072, attn: 'GQA', experts: { total: 32, active: 4 }, attentionPattern: { slidingWindow: 128, slidingLayers: 12 }, source: 'https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json', notes: '21B total / 3.6B active marketed sizes. Alternates 12 sliding (128 tokens) and 12 full-attention layers; context-aware Lab maths is exact to that pattern. Calculators without a context argument show the conservative full-attention bound.' },
  { id: 'gpt-oss-120b', name: 'GPT-OSS 120B (MoE)', params: 117e9, activeParams: 5.1e9, layers: 36, hidden: 2880, heads: 64, kvHeads: 8, headDim: 64, ffn: 2880, vocab: 201088, maxCtx: 131072, attn: 'GQA', experts: { total: 128, active: 4 }, attentionPattern: { slidingWindow: 128, slidingLayers: 18 }, source: 'https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json', notes: '117B total / 5.1B active marketed sizes. Alternates 18 sliding (128 tokens) and 18 full-attention layers; context-aware Lab maths is exact to that pattern. Calculators without a context argument show the conservative full-attention bound.' },
  { id: 'deepseek-v3', name: 'DeepSeek-V3 671B (MoE, MLA)', params: 671e9, activeParams: 37e9, layers: 61, hidden: 7168, heads: 128, kvHeads: 128, headDim: 128, ffn: 2048, vocab: 129280, maxCtx: 131072, attn: 'MLA', mlaDim: 576, experts: { total: 256, active: 8, shared: 1 }, source: 'https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json' },
  { id: 'deepseek-r1', name: 'DeepSeek-R1 671B (MoE, MLA)', params: 671e9, activeParams: 37e9, layers: 61, hidden: 7168, heads: 128, kvHeads: 128, headDim: 128, ffn: 2048, vocab: 129280, maxCtx: 163840, attn: 'MLA', mlaDim: 576, experts: { total: 256, active: 8, shared: 1 }, source: 'https://huggingface.co/deepseek-ai/DeepSeek-R1/blob/main/config.json', notes: 'Same broad V3 architecture as DeepSeek-V3, with a 163,840-token configured context.' },
  { id: 'kimi-k2', name: 'Kimi K2 Instruct 1T (MoE, MLA)', params: 1e12, activeParams: 32e9, layers: 61, hidden: 7168, heads: 64, kvHeads: 64, headDim: 128, ffn: 2048, vocab: 163840, maxCtx: 131072, attn: 'MLA', mlaDim: 576, experts: { total: 384, active: 8, shared: 1 }, source: 'https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/main/config.json', notes: '1T total / 32B active marketed sizes. One dense layer and 384 routed experts with 8 selected plus 1 shared.' },
];

/** Layers that attend to the full context; with no attention pattern this is every layer. */
export const fullAttentionLayers = (m: Model) => m.layers - (m.attentionPattern?.slidingLayers ?? 0);

export const DTYPES = [
  { id: 'fp32', name: 'FP32', bytes: 4 },
  { id: 'bf16', name: 'BF16 / FP16', bytes: 2 },
  { id: 'fp8', name: 'FP8', bytes: 1 },
  { id: 'int8', name: 'INT8', bytes: 1 },
  { id: 'int4', name: 'INT4', bytes: 0.5 },
  { id: 'fp4', name: 'FP4', bytes: 0.5 },
] as const;

/** Full-attention KV bytes for ONE token across ALL layers. This stays the conservative upper
    bound for mixed sliding/full models; use kvBytesForContext when the context is known. */
export function kvBytesPerToken(m: Model, bytesPerElem = 2) {
  if (m.attn === 'MLA' && m.mlaDim) return m.layers * m.mlaDim * bytesPerElem;
  return 2 /* K and V */ * m.layers * m.kvHeads * m.headDim * bytesPerElem;
}

/** Exact first-order KV bytes for one complete sequence at `context` tokens. Sliding layers
    retain min(context, window); full layers retain the whole context. */
export function kvBytesForContext(m: Model, context: number, bytesPerElem = 2) {
  if (!Number.isFinite(context) || context < 0) return NaN;
  if (m.attn === 'MLA' && m.mlaDim) return m.layers * m.mlaDim * bytesPerElem * context;
  const perLayerToken = 2 * m.kvHeads * m.headDim * bytesPerElem;
  const sliding = m.attentionPattern;
  if (!sliding) return perLayerToken * m.layers * context;
  return perLayerToken * (fullAttentionLayers(m) * context + sliding.slidingLayers * Math.min(context, sliding.slidingWindow));
}

/** Copies of each token's KV a tensor-parallel group stores. GQA/MHA shard KV heads across ranks, but once
    TP exceeds the KV-head count the heads are replicated. MLA's compressed latent is shared by all heads, so
    every rank keeps the full latent: TP adds memory for weights but none for KV. */
export const kvReplication = (m: Model, tp: number) => (m.attn === 'MLA' ? tp : Math.max(1, tp / m.kvHeads));

/** KV-cache bytes for one token held by EACH GPU of a TP group. Uses the full-attention upper
    bound; the Lab and capacity planner use kvBytesForContext for mixed attention. */
export const kvBytesPerGpu = (m: Model, tp: number, bytesPerElem = 2) =>
  (kvBytesPerToken(m, bytesPerElem) * kvReplication(m, tp)) / tp;

/** Weight bytes. */
export const weightBytes = (m: Model, bytesPerParam = 2) => m.params * bytesPerParam;

export const getModel = (id: string) => MODELS.find((m) => m.id === id)!;

/** Why a workload cannot run, or null when prompt + output fits the model's context window. */
export function contextError(m: Model, prompt: number, output: number): string | null {
  if (!Number.isInteger(prompt) || !Number.isInteger(output) || prompt < 1 || output < 1) {
    return 'Prompt and output must be positive whole-token counts.';
  }
  const total = prompt + output;
  if (total > m.maxCtx) {
    return `Prompt + output (${total.toLocaleString('en-US')} tokens) exceeds ${m.name}’s ${m.maxCtx.toLocaleString('en-US')}-token context window.`;
  }
  return null;
}

export const GB = 1e9;
export const GiB = 1024 ** 3;
