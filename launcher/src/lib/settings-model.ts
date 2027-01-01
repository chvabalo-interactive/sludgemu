import type { SettingsArea } from "@/components/SettingsLayout";

/** Locate the first failure reported by the existing save validator. Unknown errors
 * stay visible in the footer even if there is no corresponding tab. */
export function settingsAreaForError(error: string | null): SettingsArea | undefined {
  if (!error) return undefined;
  if (/shortcut|local players|automatic UDP port|console model|overlay setting|achievement toast position|shader compilation position/i.test(error)) return "system";
  if (/upscal|Fullscreen|VSync|output resolution|shader cache/i.test(error)) return "display";
  if (/log level|shader backend|^Frame dump-at|^Dump-threads|^Watch-write|^Trace-exec|^Title arguments/i.test(error)) return "advanced";
  return undefined;
}
