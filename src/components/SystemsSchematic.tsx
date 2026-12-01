import { PILLARS, type PillarId } from '../data/brand';
import { getPostsByCategory } from '../data/posts';

interface SystemsSchematicProps {
  activePillar: PillarId | 'all';
  onSelectPillar: (pillar: PillarId | 'all') => void;
}

export function SystemsSchematic({ activePillar, onSelectPillar }: SystemsSchematicProps) {
  return (
    <aside className="schematic-shell" aria-label="AI 系统工程知识栈交互图谱">
      <div className="schematic-header">
        <span className="schematic-title">AI Systems Stack</span>
        <span className="schematic-hint">点击切换栏目视角</span>
      </div>

      <div className="schematic-stack" role="list">
        {PILLARS.map((pillar) => {
          const isSelected = activePillar === pillar.id;
          const count = getPostsByCategory(pillar.id).length;

          return (
            <button
              key={pillar.id}
              type="button"
              role="listitem"
              className={`schematic-layer${isSelected ? ' is-active' : ''}`}
              aria-pressed={isSelected}
              onClick={() => onSelectPillar(isSelected ? 'all' : pillar.id)}
            >
              <span className="schematic-rail-node" aria-hidden="true" />
              <span className="schematic-layer-main">
                <span className="schematic-layer-name">{pillar.name}</span>
                <span className="schematic-layer-sub">{pillar.layerCaption}</span>
              </span>
              <span className="schematic-layer-count tabular">{count} 篇</span>
            </button>
          );
        })}
      </div>
    </aside>
  );
}
