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
  /** Mixed local/full attention. Sliding layers retain a window; chunked layers (Llama 4) retain
      at most one chunk. Other layers attend to the whole context. `kind` defaults to sliding. */
  attentionPattern?: { slidingWindow: number; slidingLayers: number; kind?: 'sliding' | 'chunked' };
  /** Hybrid full attention plus fixed-state recurrent layers (Gated DeltaNet or Mamba).
      The recurrent state does not grow with context. */
  recurrentAttention?: {
    kind: 'gated-delta-net' | 'mamba';
    layers: number;
    fullLayers: number;
    stateElemsPerLayer: number;
    updateFlopsPerTokenPerLayer: number;
  };
  /** DeepSeek sparse attention (DSA): top-k cached tokens feed the main attention while the
      lightning indexer scores the full context. */
  sparseAttention?: { topK: number; indexerHeads: number; indexerHeadDim: number };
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
  { id: 'llama4-scout', name: 'Llama 4 Scout 109B-A17B (MoE)', params: 109e9, activeParams: 17e9, layers: 48, hidden: 5120, heads: 40, kvHeads: 8, headDim: 128, ffn: 8192, vocab: 202048, maxCtx: 10485760, attn: 'GQA', experts: { total: 16, active: 1, shared: 1 }, attentionPattern: { slidingWindow: 8192, slidingLayers: 36, kind: 'chunked' }, source: 'https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct/blob/main/config.json', notes: 'Marketed 109B total / 17B active. Text-only approximation excluding the vision tower. 36 of 48 layers use 8,192-token chunked attention (not sliding) and 12 use full attention, with NoPE every fourth layer.' },
  { id: 'llama4-maverick', name: 'Llama 4 Maverick 400B-A17B (MoE)', params: 400e9, activeParams: 17e9, layers: 48, hidden: 5120, heads: 40, kvHeads: 8, headDim: 128, ffn: 8192, vocab: 202048, maxCtx: 1048576, attn: 'GQA', experts: { total: 128, active: 1, shared: 1 }, attentionPattern: { slidingWindow: 8192, slidingLayers: 36, kind: 'chunked' }, source: 'https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct/blob/main/config.json', notes: 'Marketed 400B total / 17B active. Text-only approximation excluding the vision tower. 36 of 48 layers use 8,192-token chunked attention (not sliding) and 12 use full attention. MoE is on alternate layers (24 MoE layers, interleave_moe_layer_step = 2).' },
  { id: 'gemma3-27b', name: 'Gemma 3 27B', params: 27e9, activeParams: 27e9, layers: 62, hidden: 5376, heads: 32, kvHeads: 16, headDim: 128, ffn: 21504, vocab: 262208, maxCtx: 131072, attn: 'GQA', attentionPattern: { slidingWindow: 1024, slidingLayers: 52, kind: 'sliding' }, source: 'https://huggingface.co/google/gemma-3-27b-it/blob/main/config.json', notes: 'Marketed 27B. Text-only approximation excluding the vision tower. 52 sliding layers (1,024-token window) plus 10 full layers, a 5:1 pattern.' },
  { id: 'deepseek-v32-exp', name: 'DeepSeek-V3.2-Exp 671B (MoE, DSA)', params: 671e9, activeParams: 37e9, layers: 61, hidden: 7168, heads: 128, kvHeads: 128, headDim: 128, ffn: 2048, vocab: 129280, maxCtx: 163840, attn: 'MLA', mlaDim: 576, experts: { total: 256, active: 8, shared: 1 }, sparseAttention: { topK: 2048, indexerHeads: 64, indexerHeadDim: 128 }, source: 'https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/config.json', notes: 'DSA (index_topk = 2,048, index_n_heads = 64, index_head_dim = 128) runs on every layer. Full latent KV is still retained for the whole context: sparse top-k reduces main-attention compute, not KV memory, and the lightning indexer still scans the full context.' },
  { id: 'qwen3-next-80b-a3b', name: 'Qwen3-Next 80B-A3B (Hybrid MoE)', params: 80e9, activeParams: 3e9, layers: 48, hidden: 2048, heads: 16, kvHeads: 2, headDim: 256, ffn: 512, vocab: 151936, maxCtx: 262144, attn: 'GQA', experts: { total: 512, active: 10, shared: 1 }, recurrentAttention: { kind: 'gated-delta-net', layers: 36, fullLayers: 12, stateElemsPerLayer: 548864, updateFlopsPerTokenPerLayer: 2097152 }, source: 'https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/config.json', notes: 'Marketed 80B total / 3B active. 12 full GQA layers plus 36 Gated DeltaNet linear-attention layers (12 repeats of 3 linear + 1 full). Each linear layer holds a fixed 548,864-element recurrent + convolution state. Fixed recurrent state follows the same conservative TP replication as GQA in this Lab.' },
  { id: 'glm-46', name: 'GLM-4.6 357B-A32B (MoE)', params: 357e9, activeParams: 32e9, layers: 92, hidden: 5120, heads: 96, kvHeads: 8, headDim: 128, ffn: 1536, vocab: 151552, maxCtx: 202752, attn: 'GQA', experts: { total: 160, active: 8, shared: 1 }, source: 'https://huggingface.co/zai-org/GLM-4.6/blob/main/config.json', notes: '200K advertised context; the configured 202,752 positions are used for the maths.' },
  { id: 'minimax-m2', name: 'MiniMax-M2 230B-A10B (MoE)', params: 230e9, activeParams: 10e9, layers: 62, hidden: 3072, heads: 48, kvHeads: 8, headDim: 128, ffn: 1536, vocab: 200064, maxCtx: 196608, attn: 'GQA', experts: { total: 256, active: 8 }, source: 'https://huggingface.co/MiniMaxAI/MiniMax-M2/blob/main/config.json', notes: 'No shared expert. attn_type_list selects full attention on every layer, despite inherited linear-attention config fields.' },
  { id: 'mistral-large-3', name: 'Mistral Large 3 675B-A41B (MoE, MLA)', params: 675e9, activeParams: 41e9, layers: 61, hidden: 7168, heads: 128, kvHeads: 128, headDim: 128, ffn: 4096, vocab: 131072, maxCtx: 262144, attn: 'MLA', mlaDim: 576, experts: { total: 128, active: 4, shared: 1 }, source: 'https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512/blob/main/params.json', notes: 'Official 675B/41B totals include a 2.5B vision encoder; the text backbone is 673B/39B. The Lab workload is text-only but totals retain deployment footprint. 256K advertised; params.json lists 294,912 positions, and the configured 262,144 is used for the maths.' },
  { id: 'jamba-15-large', name: 'Jamba 1.5 Large 398B-A94B (Hybrid MoE)', params: 398e9, activeParams: 94e9, layers: 72, hidden: 8192, heads: 64, kvHeads: 8, headDim: 128, ffn: 24576, vocab: 65536, maxCtx: 262144, attn: 'GQA', experts: { total: 16, active: 2 }, recurrentAttention: { kind: 'mamba', layers: 63, fullLayers: 9, stateElemsPerLayer: 311296, updateFlopsPerTokenPerLayer: 1048576 }, source: 'https://huggingface.co/ai21labs/AI21-Jamba-1.5-Large/blob/main/config.json', notes: '9 full-attention layers (period 8, offset 4) plus 63 Mamba layers; MoE every second layer. Each Mamba layer holds a fixed 311,296-element state. Fixed recurrent state follows the same conservative TP replication as GQA in this Lab.' },
  { id: 'kimi-k2-thinking', name: 'Kimi K2 Thinking 1T (MoE, MLA)', params: 1e12, activeParams: 32e9, layers: 61, hidden: 7168, heads: 64, kvHeads: 64, headDim: 128, ffn: 2048, vocab: 163840, maxCtx: 262144, attn: 'MLA', mlaDim: 576, experts: { total: 384, active: 8, shared: 1 }, source: 'https://huggingface.co/moonshotai/Kimi-K2-Thinking/blob/main/config.json', notes: '1T total / 32B active marketed sizes. Native INT4 checkpoint, but the Lab dtype selector remains a workload choice.' },
  { id: 'qwen3-coder-480b-a35b', name: 'Qwen3-Coder 480B-A35B (MoE)', params: 480e9, activeParams: 35e9, layers: 62, hidden: 6144, heads: 96, kvHeads: 8, headDim: 128, ffn: 2560, vocab: 151936, maxCtx: 262144, attn: 'GQA', experts: { total: 160, active: 8 }, source: 'https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct/blob/main/config.json', notes: '480B total / 35B active marketed sizes. No shared expert (shared_expert_intermediate_size = 0).' },
];

/** Layers that attend to the full context. Hybrid recurrent models expose their full-layer count
    explicitly; otherwise every layer not in the sliding/chunked pattern is full. */
export const fullAttentionLayers = (m: Model) =>
  m.recurrentAttention ? m.recurrentAttention.fullLayers : m.layers - (m.attentionPattern?.slidingLayers ?? 0);

export const DTYPES = [
  { id: 'fp32', name: 'FP32', bytes: 4 },
  { id: 'bf16', name: 'BF16 / FP16', bytes: 2 },
  { id: 'fp8', name: 'FP8', bytes: 1 },
  { id: 'int8', name: 'INT8', bytes: 1 },
  { id: 'int4', name: 'INT4', bytes: 0.5 },
  { id: 'fp4', name: 'FP4', bytes: 0.5 },
] as const;

/** Context-growing full-attention KV bytes for ONE token. For hybrid models this counts only the
    full-attention layers; their fixed recurrent state is added once per sequence by
    kvBytesForContext, so it is never multiplied by context. Use kvBytesForContext when the context
    is known. */
export function kvBytesPerToken(m: Model, bytesPerElem = 2) {
  if (m.attn === 'MLA' && m.mlaDim) return m.layers * m.mlaDim * bytesPerElem;
  const layers = m.recurrentAttention ? m.recurrentAttention.fullLayers : m.layers;
  return 2 /* K and V */ * layers * m.kvHeads * m.headDim * bytesPerElem;
}

/** Exact first-order KV bytes for one complete sequence at `context` tokens.
    - Sliding/chunked layers retain min(context, window/chunk); full layers retain the whole context.
    - Hybrid models add a fixed recurrent state per sequence that does not grow with context, so
      context 0 still leaves that state allocated.
    - DSA keeps the full MLA latent for the whole context. */
export function kvBytesForContext(m: Model, context: number, bytesPerElem = 2) {
  if (!Number.isFinite(context) || context < 0) return NaN;
  if (m.recurrentAttention) {
    const r = m.recurrentAttention;
    const perFullLayerToken = m.attn === 'MLA' && m.mlaDim
      ? m.mlaDim * bytesPerElem
      : 2 * m.kvHeads * m.headDim * bytesPerElem;
    return perFullLayerToken * r.fullLayers * context + r.layers * r.stateElemsPerLayer * bytesPerElem;
  }
  if (m.attn === 'MLA' && m.mlaDim) return m.layers * m.mlaDim * bytesPerElem * context;
  const perLayerToken = 2 * m.kvHeads * m.headDim * bytesPerElem;
  const local = m.attentionPattern;
  if (!local) return perLayerToken * m.layers * context;
  return perLayerToken * (fullAttentionLayers(m) * context + local.slidingLayers * Math.min(context, local.slidingWindow));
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
