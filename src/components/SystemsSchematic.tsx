import { PILLARS, type PillarId } from '../data/brand';
import { getPostsByCategory } from '../data/posts';
import { formatNoteCount, useLocale } from '../lib/i18n';
import { useHoverTracker } from '../lib/useHoverTracker';

interface SystemsSchematicProps {
  activePillar: PillarId | 'all';
  onSelectPillar: (pillar: PillarId | 'all') => void;
}

export function SystemsSchematic({ activePillar, onSelectPillar }: SystemsSchematicProps) {
  const { locale } = useLocale();
  const isEn = locale === 'en';
  const { indicatorRef, onItemEnter, onListLeave } = useHoverTracker();

  return (
    <aside
      className="schematic-shell"
      aria-label={isEn ? 'Interactive AI Systems Engineering stack map' : 'AI 系统工程知识栈交互图谱'}
    >
      <div className="schematic-header">
        <span className="schematic-title">AI Systems Stack</span>
      </div>

      <div className="schematic-stack" role="list" onPointerLeave={onListLeave}>
        <span ref={indicatorRef} className="hover-tracker-pill schematic-hover-pill" aria-hidden="true" />
        {PILLARS.map((pillar) => {
          const isSelected = activePillar === pillar.id;
          const count = getPostsByCategory(pillar.id, locale).length;

          return (
            <button
              key={pillar.id}
              type="button"
              role="listitem"
              className={`schematic-layer${isSelected ? ' is-active' : ''}`}
              aria-pressed={isSelected}
              onPointerEnter={(e) => onItemEnter(e.currentTarget)}
              onFocus={(e) => onItemEnter(e.currentTarget)}
              onClick={() => onSelectPillar(isSelected ? 'all' : pillar.id)}
            >
              <span className="schematic-rail-node" aria-hidden="true" />
              <span className="schematic-layer-name">{pillar.name}</span>
              <span className="schematic-layer-count tabular">
                {formatNoteCount(count, locale, 'short')}
              </span>
            </button>
          );
        })}
      </div>
    </aside>
  );
}
