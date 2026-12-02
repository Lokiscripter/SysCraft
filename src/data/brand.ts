export type PillarId =
  | 'pre-training'
  | 'rl-infra'
  | 'inference-kernel'
  | 'craft-notes';

export type DiataxisType = 'explanation' | 'howto' | 'reference' | 'tutorial';

export interface DiataxisMeta {
  id: DiataxisType;
  label: string;
  enLabel: string;
  description: string;
}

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
  authorExtended: 'Zuming (Jamlee)',
  zhSlogan: '日拱一卒，打磨大规模 AI 系统的工程手艺。',
  footerNote: '记录和分享 AI 系统工程的一线笔记与实践复盘。',
  enSlogan: 'Engineering notes on AI Systems, RL Infra & Scaling.',
  githubRepo: 'https://github.com/Lokiscripter/SysCraft',
  githubHandle: 'Lokiscripter',
} as const;

export const DIATAXIS_TYPES: readonly DiataxisMeta[] = [
  {
    id: 'explanation',
    label: '原理解析',
    enLabel: 'Explanation',
    description: '剖析系统架构、性能边界与核心权衡',
  },
  {
    id: 'howto',
    label: '实战指南',
    enLabel: 'How-to',
    description: '面向具体工程问题的调优与排查步骤',
  },
  {
    id: 'reference',
    label: '参考速查',
    enLabel: 'Reference',
    description: '公式账本、硬件参数与拓扑配置对照',
  },
  {
    id: 'tutorial',
    label: '实践教程',
    enLabel: 'Tutorial',
    description: '从零动手跑通与验证的渐进式演练',
  },
] as const;

export const DIATAXIS_MAP: Record<DiataxisType, DiataxisMeta> = DIATAXIS_TYPES.reduce(
  (acc, item) => {
    acc[item.id] = item;
    return acc;
  },
  {} as Record<DiataxisType, DiataxisMeta>,
);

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
    zhLabel: '排查复盘与日常笔记',
    layerCaption: 'Debugging · Profiling · Notes',
    description:
      '线上排查与故障复盘记录、性能分析工具链，以及日常工程实践中的零散总结。',
    topics: ['集群排查与故障复盘', 'Profiler 与性能分析工具', '工程脚本与效率工具链', '日常技术备忘整理'],
  },
] as const;

export const PILLAR_MAP: Record<PillarId, Pillar> = PILLARS.reduce(
  (acc, pillar) => {
    acc[pillar.id] = pillar;
    return acc;
  },
  {} as Record<PillarId, Pillar>,
);
