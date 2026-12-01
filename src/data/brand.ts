export type PillarId =
  | 'pre-training'
  | 'rl-infra'
  | 'inference-kernel'
  | 'craft-notes';

export interface Pillar {
  id: PillarId;
  name: string;
  shortName: string;
  zhLabel: string;
  layerCaption: string;
  description: string;
  topics: string[];
}

export const BRAND = {
  repoName: 'SysCraft',
  siteTitle: 'SysCraft · Zuming',
  zhName: 'Zuming 的系统手艺',
  shortZhName: '系统手艺',
  author: 'Zuming',
  authorExtended: 'Zuming (Loki)',
  zhSlogan: '日拱一卒，打磨大规模 AI 系统的工程手艺。',
  zhSloganAlt: '回到第一性原理，讲透 AI 系统工程。',
  enSlogan: 'First-principles notes on AI Systems, RL Infra & Scaling.',
  githubRepo: 'https://github.com/Lokiscripter/SysCraft',
  githubHandle: 'Lokiscripter',
  domains: ['syscraft.dev', 'zuming.dev', 'syscraft.zuming.dev'],
} as const;

export const PILLARS: readonly Pillar[] = [
  {
    id: 'pre-training',
    name: 'Pre-Training & MoE',
    shortName: 'Pre-Training',
    zhLabel: '大规模预训练与稀疏架构',
    layerCaption: '3D Parallelism · All-to-All · MFU',
    description:
      '分布式训练框架（Megatron / FSDP2 / TorchTitan）、并行策略（DP / TP / PP / CP / EP）、集合通信、显存与 MFU 调优。',
    topics: ['Megatron / FSDP2 / TorchTitan', 'DP / TP / PP / CP / EP', '集合通信 Overlap', '显存预算与 MFU 建模'],
  },
  {
    id: 'rl-infra',
    name: 'Post-Training & RL Infra',
    shortName: 'RL Infra',
    zhLabel: '强化学习系统与后训练设施',
    layerCaption: 'AsyncFlow · Partial Rollout · Consistency',
    description:
      '强化学习算法与推导（PPO / GRPO / DAPO / 策略梯度）、异步 RL 系统架构（AsyncFlow / Dataflow / Partial Rollout）、训推一致性、Agentic RL 与 Harness。',
    topics: ['PPO / GRPO / DAPO', 'AsyncFlow 与 Dataflow', 'Partial Rollout 调度', '训推数值一致性与 Agentic Harness'],
  },
  {
    id: 'inference-kernel',
    name: 'Inference & Kernel',
    shortName: 'Inference',
    zhLabel: '推理引擎与底层硬件算子',
    layerCaption: 'RadixTree · FlashAttention · HBM/SRAM',
    description:
      '推理引擎（vLLM / SGLang / RadixTree）、KV Cache、Attention 与模型结构演进（FlashAttention / MLA / 线性注意力）、GPU / NPU 底层硬件与算子优化。',
    topics: ['vLLM / SGLang / RadixTree', 'KV Cache 与 PD 分离', 'FlashAttention / MLA / 线性注意力', 'GPU / NPU 算子与访存优化'],
  },
  {
    id: 'craft-notes',
    name: 'Craft & Notes',
    shortName: 'Craft',
    zhLabel: '工程方法论与长期笔记',
    layerCaption: 'First Principles · Profiling · Postmortem',
    description:
      '第一性原理思考、系统排查与复盘方法论、工程工具链与长期主义实践。',
    topics: ['第一性原理推导', '千卡集群排障复盘', 'Profiler 与工程工具链', '知识 Checkpoint 沉淀'],
  },
] as const;

export const PILLAR_MAP: Record<PillarId, Pillar> = PILLARS.reduce(
  (acc, pillar) => {
    acc[pillar.id] = pillar;
    return acc;
  },
  {} as Record<PillarId, Pillar>,
);

export const PRINCIPLES = [
  {
    title: '讲透底层',
    detail: '不只停留在 API 和结论，尽量交代数学直觉、系统权衡与代码及硬件层面的因果。',
  },
  {
    title: '工程导向',
    detail: '立足真实大规模训练与推理场景，沉淀经得起生产验证的经验与避坑指南。',
  },
  {
    title: '长期复利',
    detail: '不绑定短期热点框架名，持续迭代旧文，让空间随技术演进自然生长。',
  },
  {
    title: '利己利人',
    detail: '既做自己的知识 Checkpoint，也给后来者提供可直接 resume 的起点。',
  },
] as const;
