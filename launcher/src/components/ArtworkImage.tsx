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
        <img src={data} alt="" className="absolute inset-0 h-full w-full object-cover" draggable={false} />
      ) : (
        <div className="flex h-full w-full items-center justify-center">
          <span className="text-sm font-medium text-muted-foreground">{initials(name)}</span>
        </div>
      )}
    </div>
  );
}
