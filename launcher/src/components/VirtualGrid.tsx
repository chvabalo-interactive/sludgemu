import { useEffect, useRef, useState } from "react";
import { Play } from "lucide-react";
import type { TitleEntry } from "@/lib/types";
import { cn } from "@/lib/utils";
import { ArtworkImage } from "@/components/ArtworkImage";

const GAP = 16;
const PAD = 16;
const MIN_TILE_WIDTH = 264;
const TEXT_BLOCK = 38;

interface VirtualGridProps {
  items: TitleEntry[];
  selectedId: string | null;
  launchDisabled: boolean;
  className?: string;
  onSelect: (id: string) => void;
  onPlay: (id: string) => void;
}

function tileSubtitle(title: TitleEntry): string {
  if (title.publisher) return title.publisher;
  if (title.version) return "Version " + title.version;
  return "";
}

/**
 * Responsive landscape-tile grid, virtualized by row: only visible rows
 * (plus overscan) mount. The tile button and its Play action are
 * siblings (never nested interactive elements): Play appears on hover
 * or keyboard focus via CSS transitions only, so scrolling and
 * searching never replay entrance animations.
 */
export function VirtualGrid({ items, selectedId, launchDisabled, className, onSelect, onPlay }: VirtualGridProps) {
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
          <div key={title.id} className="group relative shrink-0" style={{ width: tileWidth }}>
            <button
              type="button"
              onClick={() => onSelect(title.id)}
              className="block w-full text-left focus-visible:outline-none"
            >
              <div
                className={cn(
                  "relative aspect-video w-full overflow-hidden rounded-lg border border-border bg-secondary transition-colors group-hover:border-primary/60 group-focus-within:border-primary [&_img]:transition-transform [&_img]:duration-200 group-hover:[&_img]:scale-[1.03]",
                  selectedId === title.id && "border-primary ring-1 ring-primary"
                )}
              >
                <ArtworkImage id={title.id} name={title.displayName} className="h-full w-full" />
              </div>
              <div className="mt-1.5 min-w-0">
                <div className="truncate text-[13px] font-medium text-foreground">{title.displayName}</div>
                <div className="truncate text-[11px] text-muted-foreground">{tileSubtitle(title)}</div>
              </div>
            </button>
            {!launchDisabled ? (
              <button
                type="button"
                aria-label={"Play " + title.displayName}
                title={"Play " + title.displayName}
                onClick={() => onPlay(title.id)}
                className="absolute right-2.5 flex size-10 items-center justify-center rounded-full bg-primary text-primary-foreground opacity-0 shadow-lg transition-all duration-150 hover:scale-105 active:scale-95 group-hover:opacity-100 group-focus-within:opacity-100 focus-visible:opacity-100 [&_svg]:size-4"
                style={{ bottom: TEXT_BLOCK + 10 }}
              >
                <Play />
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
