# WPR hard-fault / VA diagnostics (SludgeMuVA profile)

Focused, reusable WPR profile for one question: **which virtual addresses
hard-fault, when, and which SludgeMu allocation lifetime owned each address
at that moment?** It is the capture half of the VA-correlation workflow in
`AGENTS.md` ("Memory diagnostics procedure") and
`tools/correlate_va_history.py`. It records nothing by itself; the commands
below are manual, elevated, and run by a human. No capture in this workflow
may be committed (`.gitignore` already excludes `*.etl`, `*wpa*.csv`,
`pix-analysis/`).

Profile file: [`sludgemu-va-hardfault.wprp`](sludgemu-va-hardfault.wprp)
(profile id `SludgeMuVA.Verbose.File`).

## What it captures, and what it deliberately drops

System keywords (all from the `SystemKeywordEnumeration` in Microsoft's
installed `WPRControlProfiles.xsd`, WPT 10.0.26100 on this machine):

| Keyword | Why |
|---|---|
| `HardFaults` | Per-event hard faults: faulting VA + timestamp (primary output) |
| `VirtualAllocation`, `VAMap` | VirtualAlloc/VirtualFree and mapping lifetimes → WPA Commit Lifetimes |
| `MemoryInfo`, `MemoryInfoWS` | System commit / standby-list / working-set snapshots |
| `DiskIO`, `DiskIOInit` | Block-level disk I/O (pagefile and asset reads) with pairs |
| `Loader`, `ProcessThread`, `CpuConfig`, `IdealProcessor` | Image/process/thread identity and CPU/QPC config, so pid/tid/VA attribution resolves |

Stacks (the only stackwalks enabled): `HardFault`, `VirtualAllocation`,
`VirtualFree`.

Dropped vs `GeneralProfile`/`ReferenceSet`: `CSwitch`, `ReadyThread`,
`SampledProfile`, `ReferenceSet`, `FootPrint`, `Session`, `ProcessCounter`,
power/DPC/interrupt classes, and every other stack. Rationale: the
2026-12-13 reference trace (`GeneralProfile` + `VirtualAllocation`,
345.9 s, pid 15028) lost 6,498,857 events and StackWalk was its dominant
stored class (see `pix-analysis/etw/run-20261213-010807/` reports); the
high-rate scheduling/sample classes were the loss risk, not the low-rate
hard-fault/commit classes this profile keeps.

Buffers: system collector 512 × 1024 KB (~512 MB ring) in file mode, event
collector 32 × 256 KB. If a smoke capture (below) still drops events, raise
`Buffers` in the `.wprp` — but note `xperf`'s own warning that larger ETW
buffers themselves add memory pressure, which matters in exactly the
scenario being measured. Prefer putting the trace on a different physical
volume than `C:\pagefile.sys` / the game assets first.

## Syntax validation actually performed (no recording was started)

Validated on this machine with WPR 10.0.26100 **without recording**
(`wpr -status` confirms "WPR is not recording"):

```powershell
wpr -profiledetails "C:\dev\sludgemu-baseline\docs\wpr\sludgemu-va-hardfault.wprp!SludgeMuVA"
```

resolves to `SludgeMuVA.Verbose.File` with exactly the keywords/stacks/
buffers above. Quirk worth knowing: `-profiledetails` wants the profile
**Name** (`!SludgeMuVA` or `!SludgeMuVA.Verbose`); the full Id
(`!SludgeMuVA.Verbose.File`) fails with "`<Profile>` element could not be
found" — reproduced against Microsoft's own
`SampleWPRControlProfiles.wprp`, so it is a selector quirk, not a profile
defect. `wpr -start` uses the `-help start` form
`[<file>!]<Name>.{light|verbose}` (its examples: `MyCustom.wprp!AudioPerf.Verbose`,
`CPU.light -recordtempto d:\test`).

`-recordtempto <folder>` (start-time only) redirects file-mode temp
staging; use it when the temp/`%TEMP%` volume is the pagefile volume.
Its syntax is validated from `wpr -help start` text only — it cannot be
exercised without starting a recording, which this validation did not do.

## Manual capture (elevated PowerShell, human-run)

Paths below are this machine's; adjust `$Out`/`$Temp` to a fast volume
separate from the pagefile if one is available.

```powershell
$Repo  = "C:\dev\sludgemu-baseline"
$Prof  = "$Repo\docs\wpr\sludgemu-va-hardfault.wprp!SludgeMuVA.Verbose"
$Stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$Out   = "D:\wpr-va\run-$Stamp"          # ETL + logs land here, never in the repo
$Temp  = "D:\wpr-va\temp-$Stamp"         # -recordtempto staging
New-Item -ItemType Directory -Force $Out, $Temp | Out-Null
$Etl   = "$Out\sludgemu-va-$Stamp.etl"
$VaCsvFinal = "$Out\va-history-final-$Stamp.csv"  # frozen copy of the VA dump (full capture's finally block)
$FaultsCsv  = "$Out\hardfaults-$Stamp.csv"        # your per-row hard-fault export (see Extraction)
```

### Smoke capture (60 s, proves dropped==0 before any full run)

```powershell
# elevated shell; nothing else launched
wpr -start $Prof -filemode -recordtempto $Temp
Start-Sleep -Seconds 60
wpr -marker "smoke-end"                    # optional anchor; see `wpr -help tracing`
wpr -stop $Etl "SludgeMuVA 60s smoke $Stamp"
wpr -status                                # expect: not recording
```

Check the stop output / trace header for lost buffers/events
(`xperf -i $Etl -a tracestats` prints `Total # Lost Buffers / # Lost Events`;
a relogged header zeroes lost buffers, so also keep WPR's own stop output).
**Do not run the full capture until smoke shows zero (or acceptably small
and explained) loss** — and state the loss count in every report. If smoke
loses events: move `$Out`/`$Temp` off the pagefile volume, then raise
`Buffers`, then re-smoke.

### Full capture (title run)

Start WPR **before** launching the emulator, and set the VA-history dump
env var before launch too (the emulator inherits it), to a run-unique path
outside the source tree. The `try`/`finally` below makes the stop and
the dump copy run even when the emulator exits normally **or crashes**
(a native exit/crash returns through `finally`; only killing the
PowerShell host itself can skip it — then run `wpr -stop $Etl ...`
manually).

Dump behavior to plan around (see `AGENTS.md`): a background streamer thread (started
from the env var at launch, independent of the ~10 s submit-driven report) appends
bounded batches directly to the path; each batch closes with a complete=1 chunk line
and a flush before producers may reuse those slots, so a reader or crash sees rows
only up to the last complete chunk. The old per-report rewrite wrote
`<path>.tmp` in the same directory and renames it over `<path>`, so a
reader or a crash sees the previous complete dump or the new one, never a
half-written file, and a failed write leaves the previous dump intact.
The snapshot rewrite is retained only as an explicit API the report no longer calls; the streamed file grows monotonically between restarts, so copy
the final file in the `finally` block before any later run reuses the path. The stream header carries stream=1, capacity, ring_overwritten at start, and the
qpc_freq/boot_qpc/boot_filetime100ns anchors; each chunk line carries its seq span,
rows, holes and dropped_overflow with complete=1, and the stream_complete trailer
carries run totals. Snapshot dumps (explicit API only) keep the older header/trailer
shape with lost_since_previous_dump and snapshot_time_filetime100ns. An interrupted
stream tail after the last complete chunk is dropped and flagged by the correlator
(stream_incomplete_tail); rows are never used half-committed. Idle checkpoint chunks bound
provable time during no-allocation periods, and each session stops at a 2,000,000-seq
budget (stream_truncated=1, 140 MiB class, not a hard byte maximum: row width varies,
checkpoints add more) with explicit truncation. The
correlator reports FOUND/NONE only inside provably retained intervals;
holes, lost counts, and queries after the snapshot resolve
`UNKNOWN_TRUNCATED` by design — that is an evidence limit, not an
attribution.

```powershell
$VaCsv = "$Out\va-history-$Stamp.csv"   # live stream path (incrementally appended per chunk; copy after exit as below)
$env:SLUDGE_VA_HISTORY_DUMP = $VaCsv     # must be set before launch
wpr -start $Prof -filemode -recordtempto $Temp
if ($LASTEXITCODE -ne 0) { throw "wpr -start failed ($LASTEXITCODE)" }
wpr -status                              # expect: recording -- fix before launching the title if not
$ExitCode = $null
try {
    & "$Repo\build\vs2026\bin\RelWithDebInfo\sludgemu.exe" --console "C:\dev\GTA6.Xbox.v1.0.2.1-CYBERLEEK\game_scarlett_master.exe"
    $ExitCode = $LASTEXITCODE
    # ... reproduce the load/pressure window while the title runs ...
} finally {
    wpr -marker "title-window-end"
    Start-Sleep -Seconds 20              # >=20 s past exit: crash/handler tail (see reference trace)
    wpr -stop $Etl "SludgeMuVA title run $Stamp"
    wpr -status                          # expect: not recording
    if (Test-Path -LiteralPath $VaCsv) {
        Copy-Item -LiteralPath $VaCsv -Destination $VaCsvFinal -Force
    }
}
"emulator exit=$ExitCode; final VA dump=$VaCsvFinal"
```

Keep the emulator log with the ETL: correlation needs the log's
`audit va-history:` lines (`events_appended`, `truncated`) from the
*same* run.

## Extraction: per-event hard-fault VA + timestamp (validated route)

Route used and validated here: the headless Microsoft
`Microsoft.Windows.EventTracing` MCP (stdio via `dotnet dnx`; see
`AGENTS.md` "Tool choice"). The Hard Faults schema has per-event
`VirtualAddress` (Address), `Timestamp`, `FaultingProcess.Id`,
`FaultingThread.Id`, `Path`, `Size` — but the MCP query API is
aggregate/group-by only, no raw row dump, and **no `Stack` property** on
that target. Grouping by `VirtualAddress` + `Timestamp` +
`FaultingThread.Id` with a `Count` aggregation yields one leaf per event
whenever timestamps are unique per (VA, thread); verify
`sum(leaf cnt) == query aggregate cnt` before trusting any export, and
keep the `cnt` column so collapsed duplicates stay visible.

Validated evidence (2026-12-13, reference ETL
`pix-analysis/etw/run-20261213-010807/sludgemu-memory-pressure.etl`,
trace `f1a98d47-19fc-4496-b0b0-0d50f844b386`, already-processed id reused
read-only): pid 15028, trace-relative 120–122 s (the late-surge onset
window) grouped as above returned aggregate `cnt=186`, **186 leaf rows,
sum(cnt)=186** — a lossless per-event export for that window, e.g. first
row `0x7ff67dcb95d0` at 120,194,890,600 ns on tid 13500. Flattening the
nested MCP JSON into
`VirtualAddress,TimestampNs,FaultingThread.Id,cnt` CSV is mechanical
(walk `groupAggregates`/`nestedGroupResults`, accumulate `key` fields).
Outputs from this validation were kept in `%TEMP%\sludgemu-wpr-va-validation\`,
outside the repo; nothing was recorded, launched, or written into
`pix-analysis/`.

Other routes, checked and **not** validated as per-row sources:

- `xperf -a hardfault` aggregates by file/process only (no VA, no per-event
  time) — useful cross-check of totals, never a correlator input.
- `xperf -a dumper -range …` timed out (280 s, discarded 11 GB partial) on
  the 5.9 GB reference ETL in the earlier analysis; unvalidated, and a
  filtered retry needs its own justification.
- WPA 11.7 CLI (`wpa -help` checked here) documents load/plugin options
  only — no table-export action. A WPA GUI table export remains
  unvalidated: confirm its column names/units from the actual header
  before use.

## Correlator input validation (against the real extracted rows)

`tools/correlate_va_history.py` was run against the 186 real extracted
rows above (columns `VirtualAddress`, `TimestampNs`,
`FaultingThread.Id`, `cnt`). Findings:

- Address column auto-detects (`VirtualAddress`); time column picks
  `TimestampNs` by substring, but its magnitude (~1.2e11) is **refused in
  auto mode** (`UNKNOWN_TIMEBASE` on every row) — by design. Always pass
  the unit explicitly:
  `--time-unit ns --trace-start-filetime100ns <FT>`, where `<FT>` is the
  trace-start FILETIME-100ns from the ETL header Start time (UTC).
  For the reference ETL: start `2026-12-12T22:12:39.7270923Z` →
  `134415871597270923` (recompute per trace; do not hard-code).
- With an empty plumbing history (0 events): `NONE=186` — proves
  address/time parsing and timebase conversion on real rows.
- With a **synthetic** one-lifetime history covering the first extracted
  VA (`synthetic_plumbing_only`, harness only, not a title-run dump):
  `FOUND=1 NONE=185` — proves the FOUND path plumbing only. **A real
  title-run VA dump now exists (2026-12-13 run-20261213-032224, used for
  the rate measurements in AGENTS.md; its pre-fix 256-byte header lacks
  QPC anchors); end-to-end same-run correlation with a repaired header and a
  paired same-run export resolved 16,179 faults as 16,066 UNKNOWN_TRUNCATED,
  113 NONE and 0 FOUND**;
  a successful correlation still requires a same-run pair
  (VA dump + hard-fault export) from the full capture above, plus the
  two-anchor clock sanity check in `AGENTS.md`.

Example (same-run pair, explicit timebase; `$VaCsvFinal` and `$FaultsCsv`
are defined in "Manual capture" above — `$VaCsvFinal` is the frozen copy
the full capture's `finally` block makes of the live dump):

```powershell
py -3 tools\correlate_va_history.py $VaCsvFinal $FaultsCsv `
    --time-unit ns --trace-start-filetime100ns <TRACE_START_FILETIME100NS> `
    --out "$Out\va-correlated-$Stamp.csv"
```

## Limitations (stated, not hidden)

- This profile's settings (512-buffer ring, `HardFault` stacks,
  `dropped==0` at smoke/full scale, `-recordtempto` staging) are
  argued from the reference trace and Microsoft samples, **not yet
  recording-validated** — no recording was started while preparing them.
- Per-provider/per-time loss breakdown cannot be recovered from a
  relogged ETL header (lost buffers are zeroed there); keep WPR stop
  output and smoke-check loss before trusting counts.
- MCP grouping can collapse faults sharing (VA, timestamp, thread);
  always reconcile `sum(cnt)` against the query aggregate.
- Hard-fault stacks from this profile are only reachable via
  xperf/WPA-style consumers; the MCP Hard Faults target exposes no
  stack property, so do not promise stack attribution from MCP queries.
- `NONE` means no retained lifetime covered the address inside a
  provably complete retained interval; `UNKNOWN_TRUNCATED` covers faults
  before the retained window, at/after a seq hole, in a lifetime whose
  reserve was overwritten, or after the dump's snapshot instant. Both are
  absence of evidence (untracked allocation, wrapped ring, dump loss, or
  unstated timebase), never an attribution and never justification for
  allocator/eviction changes.
