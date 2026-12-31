import { useEffect, useRef, useState } from "react";
import { getArtwork } from "@/lib/api";
import { cn } from "@/lib/utils";

const CACHE_LIMIT = 48;

/** Bounded LRU session cache keyed by title id (oldest entry evicted). */
const cache = new Map<string, string | null>();
/** In-flight requests, so two tiles for one id never fetch twice. */
const inflight = new Map<string, Promise<string | null>>();

const CACHE_BYTE_LIMIT = 16 * 1024 * 1024;
let cacheBytes = 0;

function cacheSet(id: string, value: string | null): void {
  const previous = cache.get(id);
  if (previous) cacheBytes -= previous.length;
  cache.delete(id);
  cache.set(id, value);
  if (value) cacheBytes += value.length;
  while (cache.size > CACHE_LIMIT || cacheBytes > CACHE_BYTE_LIMIT) {
    const oldest = cache.keys().next().value;
    if (oldest === undefined) break;
    const evicted = cache.get(oldest);
    if (evicted) cacheBytes -= evicted.length;
    cache.delete(oldest);
  }
}

function fetchArtwork(id: string): Promise<string | null> {
  const existing = inflight.get(id);
  if (existing) return existing;
  const request = getArtwork(id)
    .then((art) => {
      const value = art ? "data:" + art.mime + ";base64," + art.dataBase64 : null;
      cacheSet(id, value);
      return value;
    })
    .catch(() => {
      cacheSet(id, null);
      return null;
    })
    .finally(() => {
      inflight.delete(id);
    });
  inflight.set(id, request);
  return request;
}

function initials(name: string): string {
  const parts = name.trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return "?";
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
}

// A local, deterministic jacket for missing package art. No external
// images, decoding, timers, or per-frame animation are involved.
function FallbackJacket({ id, name }: { id: string; name: string }) {
  let tone = 0;
  for (let i = 0; i < id.length; i++) tone = (tone * 31 + id.charCodeAt(i)) | 0;
  return (
    <div aria-hidden="true" className="game-jacket" data-tone={tone & 3}>
      <svg className="game-jacket-print" viewBox="0 0 640 360" preserveAspectRatio="xMidYMid slice" focusable="false">
        <g fill="none" stroke="currentColor">
          <circle cx="488" cy="127" r="118" strokeWidth="43" opacity=".34" />
          <circle cx="488" cy="127" r="152" strokeWidth="1.5" opacity=".62" />
          <circle cx="488" cy="127" r="168" strokeWidth="1.5" opacity=".44" />
          <path d="M66 364 328 -5 M84 364 346 -5 M102 364 364 -5 M120 364 382 -5" opacity=".34" />
        </g>
        <path d="M193 360 449 0h44L237 360Z" fill="currentColor" opacity=".12" />
      </svg>
      <span className="game-jacket-monogram">{initials(name)}</span>
    </div>
  );
}

interface ArtworkImageProps {
  id: string;
  name: string;
  className?: string;
}

/**
 * Lazily loads local artwork the first time the tile scrolls into view.
 * When the id changes (a virtualized row is recycled for another title)
 * the previous image is cleared immediately instead of lingering stale.
 */
export function ArtworkImage({ id, name, className }: ArtworkImageProps) {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [data, setData] = useState<string | null>(() => cache.get(id) ?? null);

  useEffect(() => {
    if (cache.has(id)) {
      setData(cache.get(id) ?? null);
      return;
    }
    setData(null);
    const el = rootRef.current;
    if (!el) return;
    let cancelled = false;
    const observer = new IntersectionObserver(
      (entries) => {
        if (!entries.some((entry) => entry.isIntersecting)) return;
        observer.disconnect();
        void fetchArtwork(id).then((value) => {
          if (!cancelled) setData(value);
        });
      },
      { threshold: 0.01 }
    );
    observer.observe(el);
    return () => {
      cancelled = true;
      observer.disconnect();
    };
  }, [id]);

  return (
    <div ref={rootRef} className={cn("launcher-artwork relative shrink-0 overflow-hidden bg-secondary", className)}>
      {data ? (
        <img key={id} src={data} alt="" className="game-package-art absolute inset-0 h-full w-full object-cover" draggable={false}
          onLoad={({ currentTarget: img }) => {
            // Some packages only contain a square icon. Keep it intact instead
            // of cropping its top and bottom as if it were a widescreen splash.
            img.dataset.compact = String(img.naturalWidth < img.naturalHeight * 1.25);
          }}
          onError={() => { cacheSet(id, null); setData(null); }}
        />
      ) : (
        <FallbackJacket id={id} name={name} />
      )}
    </div>
  );
}
