/** Adopt refreshed values only for fields the editor has not changed since its baseline.
 * Profile and hotkey properties are scalar, so equality is exact. Passing the submitted
 * draft as baseline also preserves edits made while a save is in flight. */
export function reconcileDraft<T extends object>(draft: T, baseline: T, refreshed: T): T {
  const next = { ...draft };
  for (const key of Object.keys(refreshed) as (keyof T)[]) {
    if (draft[key] === baseline[key]) next[key] = refreshed[key];
  }
  return next;
}
