import { useEffect, useRef, useState } from "react";
import { Play, Star } from "lucide-react";
import type { TitleEntry } from "@/lib/types";
import { cn } from "@/lib/utils";
import { lastPlayedLabel } from "@/lib/library";
import { ArtworkImage } from "@/components/ArtworkImage";

const GAP = 20;
const PAD = 24;
const MIN_TILE_WIDTH = 264;
const TEXT_BLOCK = 56;

interface VirtualGridProps {
  items: TitleEntry[];
  selectedId: string | null;
  launchDisabled: boolean;
  favoriteBusy: boolean;
  onFavorite: (title: TitleEntry) => void;
  className?: string;
  onSelect: (id: string) => void;
  onPlay: (id: string) => void;
}

function tileSubtitle(title: TitleEntry): string {
  const played = lastPlayedLabel(title);
  if (played) return played;
  if (title.publisher) return title.publisher;
  if (title.version) return "Version " + title.version;
  return "";
}

/**
 * Responsive landscape-tile grid, virtualized by row: only visible rows
 * (plus overscan) mount. The tile button and its Play action are
 * siblings (never nested interactive elements). Play is visible even
 * without hover. Scrolling and searching never replay entrance animations.
 */
export function VirtualGrid({ items, selectedId, launchDisabled, favoriteBusy, onFavorite, className, onSelect, onPlay }: VirtualGridProps) {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [scrollTop, setScrollTop] = useState(0);
  const [viewport, setViewport] = useState({ width: 0, height: 0 });

  useEffect(() => {
    const el = rootRef.current;
    if (!el) return;
    const observer = new ResizeObserver(() => {
      setViewport({ width: el.clientWidth, height: el.clientHeight });
    });
    observer.observe(el);
    setViewport({ width: el.clientWidth, height: el.clientHeight });
    return () => observer.disconnect();
  }, []);

  const width = viewport.width;
  const cols = Math.max(1, Math.floor((width - PAD * 2 + GAP) / (MIN_TILE_WIDTH + GAP)));
  const tileWidth = width > PAD * 2 ? (width - PAD * 2 - (cols - 1) * GAP) / cols : MIN_TILE_WIDTH;
  const thumbHeight = Math.round((tileWidth * 9) / 16);
  const rowHeight = thumbHeight + TEXT_BLOCK;
  const rowStride = rowHeight + GAP;
  const rowCount = Math.ceil(items.length / cols);
  const totalHeight = rowCount === 0 ? 0 : PAD * 2 + rowCount * rowHeight + (rowCount - 1) * GAP;

  const overscan = 1;
  const startRow = Math.max(0, Math.floor(scrollTop / rowStride) - overscan);
  const endRow = Math.min(rowCount, Math.ceil((scrollTop + Math.max(viewport.height, rowStride)) / rowStride) + overscan);

  const rows: React.ReactNode[] = [];
  for (let row = startRow; row < endRow; row++) {
    const rowItems = items.slice(row * cols, row * cols + cols);
    rows.push(
      <div
        key={row}
        className="absolute inset-x-0 flex"
        style={{
          top: PAD + row * rowStride,
          height: rowHeight,
          paddingLeft: PAD,
          paddingRight: PAD,
          gap: GAP,
        }}
      >
        {rowItems.map((title) => (
          <div key={title.id} className="game-tile group relative shrink-0" style={{ width: tileWidth }}>
            <button
              type="button"
              title={title.displayName}
              onClick={() => onSelect(title.id)}
              className="game-tile-details block w-full text-left focus-visible:outline-none"
            >
              <div
                className={cn(
                  "game-tile-art relative aspect-video w-full overflow-hidden bg-secondary",
                  selectedId === title.id && "game-tile-selected"
                )}
              >
                <ArtworkImage id={title.id} name={title.displayName} className="h-full w-full" />
              </div>
              <div className={cn("game-tile-caption", !launchDisabled && "game-tile-caption-with-play")}>
                <div className="truncate text-sm font-semibold text-foreground">{title.displayName}</div>
                <div className="truncate text-xs text-muted-foreground">{tileSubtitle(title)}</div>
              </div>
            </button>
            <button type="button" disabled={favoriteBusy}
              aria-pressed={!!title.favorite}
              aria-label={(title.favorite ? "Remove from favorites: " : "Add to favorites: ") + title.displayName}
              title={title.favorite ? "Remove from favorites" : "Add to favorites"}
              onClick={() => onFavorite(title)}
              className="game-tile-favorite"
            >
              <Star className={title.favorite ? "fill-primary text-primary" : ""} />
            </button>
            {!launchDisabled ? (
              <button
                type="button"
                aria-label={"Play " + title.displayName}
                title={"Play " + title.displayName}
                onClick={() => onPlay(title.id)}
                className="game-tile-play"
              >
                <Play fill="currentColor" aria-hidden="true" />
              </button>
            ) : null}
          </div>
        ))}
      </div>
    );
  }

  return (
    <div
      ref={rootRef}
      className={cn("relative overflow-y-auto", className)}
      onScroll={(e) => setScrollTop(e.currentTarget.scrollTop)}
    >
      <div className="relative w-full" style={{ height: totalHeight }}>
        {rows}
      </div>
    </div>
  );
}
