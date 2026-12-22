import type { Locale } from '../lib/i18n';

export type PillarId =
  | 'model-architecture'
  | 'pre-training'
  | 'post-training'
  | 'inference'
  | 'hardware-kernel'
  | 'craft-notes';

export interface Pillar {
  id: PillarId;
  name: string;
  shortName: string;
  zhLabel: string;
  layerCaption: string;
  description: string;
  descriptionEn: string;
  topics: string[];
  topicsEn: string[];
}

export const BRAND = {
  repoName: 'Syscrafts',
  siteTitle: 'Syscrafts · Zuming',
  siteUrl: 'https://syscrafts.dev',
  zhName: 'Zuming 的系统手艺',
  enName: "Zuming's Systems Engineering Notes",
  shortZhName: '系统手艺',
  shortEnName: 'Systems Engineering',
  author: 'Zuming',
  authorExtended: 'Zuming (Jamlee)',
  zhSlogan: '日拱一卒，打磨大规模 AI 系统的工程手艺。',
  footerNote: '记录和分享 AI 系统工程的一线笔记与实践复盘。',
  enFooterNote: 'Engineering notes and practical retrospectives on large-scale AI systems.',
  enSlogan: 'Engineering notes on AI Systems, Post-Training & Scaling.',
  metaDescriptionZh:
    '日拱一卒，记录和分享大规模 AI 系统的工程实践与学习笔记。Engineering notes on AI Systems, Post-Training & Scaling.',
  metaDescriptionEn:
    'Engineering notes on large-scale AI systems: model architecture, pre-training, post-training RL, inference serving, and GPU/NPU kernels.',
  githubRepo: 'https://github.com/Lokiscripter/SysCraft',
  githubHandle: 'Lokiscripter',
  githubRepoName: 'SysCraft',
  xUrl: 'https://x.com/lokiscripter',
  xHandle: '@lokiscripter',
  linkedinUrl: 'https://www.linkedin.com/in/zuming-li/',
  linkedinLabel: 'Zuming Li',
} as const;

export const GISCUS_CONFIG = {
  repo: 'Lokiscripter/SysCraft',
  repoId: 'R_kgDOWChjPw',
  category: 'Announcements',
  categoryId: 'DIC_kwDOWChjP84DNr6l',
  discussionsUrl: 'https://github.com/Lokiscripter/SysCraft/discussions',
} as const;

export const PILLARS: readonly Pillar[] = [
  {
    id: 'model-architecture',
    name: 'Model Architecture',
    shortName: 'Architecture',
    zhLabel: '模型结构与架构演进',
    layerCaption: 'Attention · MoE · Residuals',
    description:
      '稀疏与线性注意力（MLA / DSA / 线性注意力）、稀疏专家结构（Latent MoE / Stable LatentMoE）、深度残差连接及归一化与门控激活演进。',
    descriptionEn:
      'Sparse and linear attention (MLA / DSA / linear attention), sparse MoE designs (Latent MoE / Stable LatentMoE), deep residual connections, and normalization and activation evolution.',
    topics: [
      'Attention 变体（MLA / DSA / 线性注意力）',
      'MoE 结构与稳定性（Latent MoE / 均衡策略）',
      '深度残差与连接机制（AttnRes / mHC）',
      '位置编码、归一化与门控激活',
    ],
    topicsEn: [
      'Attention variants (MLA / DSA / Linear Attention)',
      'MoE structure & stability (Latent MoE / Load Balancing)',
      'Deep residuals & connections (AttnRes / mHC)',
      'Positional encoding, normalization & gated activations',
    ],
  },
  {
    id: 'pre-training',
    name: 'Pre-Training',
    shortName: 'Pre-Training',
    zhLabel: '大规模预训练系统',
    layerCaption: '3D Parallelism · All-to-All · MFU',
    description:
      '分布式训练框架（Megatron / FSDP2 / TorchTitan）、并行策略（DP / TP / PP / CP / EP）、集合通信、图编译与显存 / MFU 调优。',
    descriptionEn:
      'Distributed training frameworks (Megatron / FSDP2 / TorchTitan), parallelism strategies (DP / TP / PP / CP / EP), collective communication, graph compilation, and memory / MFU tuning.',
    topics: ['Megatron / FSDP2 / TorchTitan', 'DP / TP / PP / CP / EP', '集合通信 Overlap 与图编译', '显存预算与 MFU 建模'],
    topicsEn: [
      'Megatron / FSDP2 / TorchTitan',
      'DP / TP / PP / CP / EP',
      'Collective overlap & graph compilation',
      'Memory budgeting & MFU modeling',
    ],
  },
  {
    id: 'post-training',
    name: 'Post-Training',
    shortName: 'Post-Training',
    zhLabel: 'SFT、RL 与策略蒸馏系统',
    layerCaption: 'SFT · RL (PPO / GRPO) · MOPD',
    description:
      '有监督微调（SFT）、强化学习（PPO / GRPO / DAPO、异步 RL 与训推一致性）、策略蒸馏（OPD / MOPD）及 Agentic RL 与 Harness。',
    descriptionEn:
      'Supervised fine-tuning (SFT), reinforcement learning (PPO / GRPO / DAPO, async RL, and train-infer consistency), policy distillation (OPD / MOPD), and Agentic RL harnesses.',
    topics: [
      'SFT 微调与数据/打包工程',
      'RL 算法与异步系统（PPO / GRPO / DAPO）',
      '策略蒸馏与多教师融合（OPD / MOPD）',
      '训推一致性与 Agentic RL / Harness',
    ],
    topicsEn: [
      'SFT fine-tuning & sequence packing',
      'RL algorithms & async systems (PPO / GRPO / DAPO)',
      'Policy distillation & multi-teacher fusion (OPD / MOPD)',
      'Train-infer consistency & Agentic RL / Harnesses',
    ],
  },
  {
    id: 'inference',
    name: 'Inference',
    shortName: 'Inference',
    zhLabel: '大模型推理引擎与服务调度',
    layerCaption: 'vLLM / SGLang · KV Cache · Serving',
    description:
      '推理引擎（vLLM / SGLang / TensorRT-LLM）、KV Cache 与前缀缓存（PagedAttention / RadixAttention）、PD 分离、投机解码与量化推理调度。',
    descriptionEn:
      'Inference engines (vLLM / SGLang / TensorRT-LLM), KV cache and prefix caching (PagedAttention / RadixAttention), prefill-decode disaggregation, speculative decoding, and quantized serving.',
    topics: [
      '推理引擎（vLLM / SGLang / TensorRT-LLM）',
      'KV Cache 与前缀缓存（PagedAttention / RadixAttention）',
      'PD 分离与 Continuous Batching',
      '投机解码与低精度推理',
    ],
    topicsEn: [
      'Inference engines (vLLM / SGLang / TensorRT-LLM)',
      'KV Cache & prefix caching (PagedAttention / RadixAttention)',
      'Prefill-decode disaggregation & continuous batching',
      'Speculative decoding & low-precision serving',
    ],
  },
  {
    id: 'hardware-kernel',
    name: 'Hardware & Kernel',
    shortName: 'Kernel',
    zhLabel: '底层硬件架构与高性能算子',
    layerCaption: 'GPU / NPU · FlashAttention · Triton / CUDA',
    description:
      'GPU / NPU 底层微架构与访存层次、Attention 与算子融合（FlashAttention / MLA / 线性注意力）、CUDA / Triton / Ascend 算子开发与性能剖析。',
    descriptionEn:
      'GPU / NPU microarchitecture and memory hierarchy, attention and kernel fusion (FlashAttention / MLA / linear attention), CUDA / Triton / Ascend kernels, and performance profiling.',
    topics: [
      'GPU / NPU 微架构与访存层次',
      'FlashAttention / MLA / 线性注意力',
      'CUDA / Triton / Ascend 算子开发',
      'Roofline 建模与底层性能调优',
    ],
    topicsEn: [
      'GPU / NPU microarchitecture & memory hierarchy',
      'FlashAttention / MLA / linear attention kernels',
      'CUDA / Triton / Ascend kernel development',
      'Roofline modeling & low-level tuning',
    ],
  },
  {
    id: 'craft-notes',
    name: 'Craft & Notes',
    shortName: 'Craft',
    zhLabel: '排查复盘与日常笔记',
    layerCaption: 'Debugging · Profiling · Notes',
    description:
      '线上排查与故障复盘记录、性能分析工具链，以及日常工程实践中的零散总结。',
    descriptionEn:
      'Production debugging and incident postmortems, profiling toolchains, and practical engineering notes from day-to-day systems work.',
    topics: ['集群排查与故障复盘', 'Profiler 与性能分析工具', '工程脚本与效率工具链', '日常技术备忘整理'],
    topicsEn: [
      'Cluster debugging & incident postmortems',
      'Profilers & performance analysis tools',
      'Engineering scripts & workflow tooling',
      'Day-to-day technical notes',
    ],
  },
] as const;

export const PILLAR_MAP: Record<PillarId, Pillar> = PILLARS.reduce(
  (acc, pillar) => {
    acc[pillar.id] = pillar;
    return acc;
  },
  {} as Record<PillarId, Pillar>,
);

export function getPillarDescription(pillar: Pillar, locale: Locale): string {
  return locale === 'en' ? pillar.descriptionEn : pillar.description;
}

export function getPillarSubLabel(pillar: Pillar, locale: Locale): string {
  return locale === 'en' ? pillar.layerCaption : pillar.zhLabel;
}
