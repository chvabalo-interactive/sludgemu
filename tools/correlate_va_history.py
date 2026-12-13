#!/usr/bin/env python3
"""Resolve WPA Hard Fault rows against a sludgemu VA ownership history dump.

Usage:
    correlate_va_history.py HISTORY.csv WPA.csv [options]

HISTORY.csv is written by sludgemu's VA ownership tracker (set
SLUDGE_VA_HISTORY_DUMP=<path>; the CSV is rewritten on each 10 s audit
report -- see src/core/memory.h, "Virtual-address ownership history").
WPA.csv is a WPA (or compatible) CSV export carrying, per Hard Fault row, a
virtual address column and a timestamp column.

Output CSV (stdout, or --out FILE) is the WPA input with extra columns:
    va_owner_status   FOUND | NONE | UNKNOWN_TRUNCATED | UNKNOWN_TIMEBASE | AMBIGUOUS
    va_category       owner category of the covering lifetime (empty unless resolved)
    va_generation     lifetime id of the covering lifetime (address reuse changes this)
    va_base, va_size  covering lifetime's [base, base+size), hex, when resolved
    va_state          latest reserve/commit/decommit/map/unmap/backed state covering
                      the address inside the lifetime at the fault time
    va_start_time_filetime100ns, va_last_time_filetime100ns
    va_candidates     for AMBIGUOUS: "gen:category:0xbase+0xsize@<start>..<end>;..." per candidate
    va_detail         notes (truncated start, history truncation, time-base problems)

Resolution semantics (mirrored by mem_va_history_lookup in core/memory, but
stricter offline): a lifetime covers an address at time T when its RESERVE
time is <= T < its RELEASE time (start inclusive, release exclusive).
COMMIT/DECOMMIT/MAP/UNMAP/BACKED events only refine the reported state inside
a lifetime. Two lifetimes covering the same address at T resolve as
AMBIGUOUS, never a guess. FOUND/NONE are only reported inside intervals the
dump provably retained; anything else is UNKNOWN_TRUNCATED, never a guess:
  * T before the oldest retained event when pre-window history is missing
    (meta truncated=1, ring_overwritten>0, lost_since_previous_dump>0, or
    events_appended exceeding the retained rows): the covering RESERVE may
    be gone.
  * T after the provable end of the dump -- the meta
    snapshot_time_filetime100ns when present, else the newest retained
    event time (older dumps): events after the snapshot (see trailer
    events_after_snapshot) are not in this file.
  * A missing seq (hole) at or before T -- detected from seq gaps between
    retained rows, snapshot head/tail seqs that were not retained, or a
    trailer holes count exceeding the accounted gaps: the missing event
    could be a RESERVE/RELEASE/state event for this address.
  * A lifetime whose RESERVE was not retained (orphan, derived from its
    first retained event): its start is unprovable, so it never resolves
    FOUND here (detail start_truncated).

Timestamp handling: history times are FILETIME in 100 ns units since 1601.
WPA timestamps are converted to that unit per --time-unit (default auto):
  * auto: 100 ns FILETIME integers (>=1e16), unix ns/us/ms/s by magnitude,
          or a datetime string; magnitudes that could be QPC ticks or unix ms
          are refused -- pass --time-unit explicitly.
  * filetime100ns, unixns, unixus, unixms, unixs: absolute epochs, no offset.
  * qpc: ticks of the trace's QPC, converted with the history dump's clock
          anchor (boot_qpc / boot_filetime100ns / qpc_freq meta line).
  * s, ms, us, ns: relative to the trace start (WPA's default "Time (s)"
          export). These need --trace-start-filetime100ns; without it every
          row reports UNKNOWN_TIMEBASE rather than resolving on a guessed base.
--time-offset-filetime100ns N additionally shifts any converted time by N
(useful when a relative export needs a known trace-start FILETIME).
"""

import argparse
import csv
import datetime
import sys

EPOCH_DELTA_100NS = 116444736000000000  # FILETIME epoch -> unix epoch, 100 ns units
STATE_ACTIONS = {"commit", "decommit", "map", "unmap", "backed"}


def parse_int(text):
    """Parse an integer written in hex (0x..) or decimal, tolerating separators."""
    t = str(text).strip().replace(",", "").replace(" ", "")
    if not t:
        raise ValueError("empty integer")
    neg = t.startswith("-")
    if neg:
        t = t[1:]
    value = int(t, 16) if t.lower().startswith("0x") else int(t, 10)
    return -value if neg else value


def norm_header(name):
    return "".join(c for c in str(name).lower() if c.isalnum())


ADDRESS_COLUMNS = [
    "virtualaddress", "virtualaddresshex", "faultaddress", "address", "addr", "va",
]
TIME_COLUMNS = [
    "timestamp", "eventtimestamp", "time", "times", "eventtime", "starttime", "relativetime",
]


def pick_column(fieldnames, wanted, fallback_contains):
    by_norm = {norm_header(f): f for f in fieldnames if f is not None}
    for w in wanted:
        if w in by_norm:
            return by_norm[w]
    for f in fieldnames:
        if f is not None and any(s in norm_header(f) for s in fallback_contains):
            return f
    return None


class Lifetime:
    __slots__ = ("generation", "base", "size", "category", "start_time", "start_seq",
                 "end_time", "end_seq", "orphan", "events")

    def __init__(self, generation, ev):
        self.generation = generation
        self.base = ev["base"]
        self.size = ev["size"]
        self.category = ev["category"]
        self.orphan = ev["action"] != "reserve"
        self.start_time = None if self.orphan else ev["time"]
        self.start_seq = ev["seq"]
        self.end_time = None
        self.end_seq = None
        self.events = [ev]

    def covers_time(self, t):
        if self.orphan:
            # Reserve lost: provable only from the first retained event onward.
            if self.events and t < self.events[0]["time"]:
                return False
        elif self.start_time is not None and self.start_time > t:
            return False
        if self.end_time is not None and t >= self.end_time:
            return False
        return True

    def state_at(self, t, addr):
        """Latest state event (seq order, time <= t) covering addr, else reserve."""
        best = None
        for ev in self.events:
            if ev["action"] not in STATE_ACTIONS:
                continue
            if ev["time"] > t or ev["seq"] < self.start_seq:
                continue
            if self.end_seq is not None and ev["seq"] >= self.end_seq:
                continue
            if ev["base"] <= addr < ev["base"] + ev["size"]:
                if best is None or ev["seq"] > best["seq"]:
                    best = ev
        return best


def read_history(path):
    meta = {}
    rows = []
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
        # Stream dumps (SLUDGE_VA_HISTORY_DUMP) append batches closed by complete=1 chunk
        # lines: only rows up to the last complete chunk are committed. Rows after it are an
        # interrupted tail (crash mid-batch) and are dropped here, flagged in meta, so the
        # Resolver never answers from them. Snapshot dumps have no chunk lines and every row
        # is kept, exactly as before.
        header_line = None
        pending = []
        committed = []
        saw_chunk = False
        stream_complete = False
        frozen = False  # corrupt/interrupted chunk or trailer seen: nothing further commits
        corrupt = False
        chunk_holes = 0
        chunk_dropped = 0  # chunk dropped_overflow is cumulative: max, never sum
        checkpoint_time = None
        saw_complete_chunk = False
        expected_next = None
        for line in fh:
            if line.startswith("# va-history-chunk"):
                saw_chunk = True
                fields = {}
                for token in line[1:].split():
                    if "=" in token:
                        key, value = token.split("=", 1)
                        fields[key] = value
                try:
                    if frozen or not line.endswith("\n") or fields.get("complete") != "1":
                        raise ValueError("uncommitted chunk")
                    first_seq = int(fields["first_seq"])
                    last_seq = int(fields["last_seq"])
                    chunk_rows = int(fields["rows"])
                    holes = int(fields["holes"])
                    dropped = int(fields.get("dropped_overflow", "0") or "0")
                    span = last_seq - first_seq + 1
                    if expected_next is None and "ring_overwritten" in meta:
                        try:
                            expected_next = int(meta["ring_overwritten"]) + 1
                        except ValueError:
                            expected_next = None
                    seqs = []
                    for prow in pending:
                        if not prow.endswith("\n"):
                            raise ValueError("torn row")
                        seqs.append(parse_int(prow.split(",", 1)[0]))
                    if (span != chunk_rows + holes or len(seqs) != chunk_rows
                            or chunk_rows != abs(chunk_rows) or holes != abs(holes)
                            or span != abs(span)
                            or (expected_next is not None and first_seq != expected_next)
                            or any(s > last_seq or first_seq > s for s in seqs)
                            or any(a >= b for a, b in zip(seqs, seqs[1:]))):
                        raise ValueError("chunk span mismatch")
                except (KeyError, TypeError, ValueError):
                    frozen = True
                    corrupt = True
                    continue
                committed.extend(pending)
                pending = []
                chunk_holes += holes
                chunk_dropped = max(chunk_dropped, dropped)
                saw_complete_chunk = True
                expected_next = last_seq + 1
                if "checkpoint_time_filetime100ns" in fields:
                    try:
                        checkpoint_time = int(fields["checkpoint_time_filetime100ns"])
                    except ValueError:
                        pass
                continue
            if line.startswith("# va-history-end") and "stream_complete=1" in line:
                # The footer never commits pending rows: a clean trailer follows the final
                # committed chunk with nothing pending, is newline-terminated, and parses.
                trailer_ok = not frozen and line.endswith("\n") and not pending
                tfields = {}
                for token in line[1:].split():
                    if "=" in token:
                        key, value = token.split("=", 1)
                        tfields[key] = value
                try:
                    for tkey in ("holes", "dropped_overflow", "events_appended"):
                        if tkey in tfields:
                            int(tfields[tkey])
                except ValueError:
                    trailer_ok = False
                if trailer_ok:
                    stream_complete = True
                    for key, value in tfields.items():
                        meta[key] = value
                else:
                    frozen = True
                    corrupt = True
                continue
            if line.startswith("# va-history-end"):
                # Snapshot trailer: only a newline-terminated trailer with every expected
                # field merges. A torn trailer must not sneak holes/snapshot bounds in
                # through the generic comment path.
                efields = {}
                for token in line[1:].split():
                    if "=" in token:
                        key, value = token.split("=", 1)
                        efields[key] = value
                end_keys = ("rows_emitted", "first_emitted_seq", "last_emitted_seq",
                            "holes", "events_after_snapshot", "newest_seq_at_end")
                end_ok = line.endswith("\n") and all(k in efields for k in end_keys)
                if end_ok:
                    try:
                        for ekey in end_keys:
                            int(efields[ekey])
                    except ValueError:
                        end_ok = False
                if end_ok:
                    for key, value in efields.items():
                        meta[key] = value
                continue
            if line.startswith("#"):
                if not line.endswith("\n"):
                    continue  # torn final comment: merge nothing from it
                for token in line[1:].split():
                    if "=" in token:
                        key, value = token.split("=", 1)
                        meta[key] = value
                continue
            if line.startswith("seq,time_filetime100ns"):
                if header_line is None and not pending and not committed:
                    header_line = line
                else:
                    pending.append(line)
                continue
            pending.append(line)
        is_stream = saw_chunk or stream_complete or corrupt or meta.get("stream") == "1"
        if is_stream:
            meta["stream_tail_dropped"] = str(len(pending))
            incomplete = pending or corrupt or (not stream_complete and not saw_complete_chunk)
            meta["stream_incomplete_tail"] = "1" if incomplete else "0"
            if corrupt:
                meta["stream_corrupt_tail"] = "1"
            meta["chunk_holes_total"] = str(chunk_holes)
            meta["dropped_overflow_total"] = str(chunk_dropped)
            if checkpoint_time is not None:
                meta["checkpoint_time_filetime100ns"] = str(checkpoint_time)
            if not stream_complete:
                meta["holes"] = str(chunk_holes)
            data_lines = committed
        else:
            data_lines = pending
        lines = ([header_line] if header_line is not None else []) + data_lines
    reader = csv.DictReader(lines)
    required = {"seq", "time_filetime100ns", "generation", "base", "size", "category", "action"}
    if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
        raise SystemExit(
            f"error: {path} is not a VA history dump (want columns {sorted(required)}, "
            f"got {reader.fieldnames})")
    for raw in reader:
        if raw.get("seq") in (None, ""):
            continue
        try:
            rows.append({
                "seq": parse_int(raw["seq"]),
                "time": parse_int(raw["time_filetime100ns"]),
                "generation": parse_int(raw["generation"]),
                "base": parse_int(raw["base"]),
                "size": parse_int(raw["size"]),
                "category": (raw.get("category") or "other").strip(),
                "action": (raw.get("action") or "").strip().lower(),
            })
        except (TypeError, ValueError):
            continue  # torn final row from a dump killed mid-write: skip it, keep the rest
    rows.sort(key=lambda ev: ev["seq"])
    return meta, rows


def build_lifetimes(events):
    lifetimes = {}
    for ev in events:
        gen = ev["generation"]
        lt = lifetimes.get(gen)
        if lt is None:
            lifetimes[gen] = Lifetime(gen, ev)
            lt = lifetimes[gen]
        else:
            lt.events.append(ev)
            if ev["action"] == "reserve" and lt.orphan:
                # Reserve retained after all (out-of-order dump): adopt its interval.
                lt.base, lt.size, lt.category = ev["base"], ev["size"], ev["category"]
                lt.start_time, lt.orphan = ev["time"], False
        if ev["action"] == "release" and lt.end_seq is None:
            lt.end_seq, lt.end_time = ev["seq"], ev["time"]
    return list(lifetimes.values())


class Resolver:
    def __init__(self, meta, lifetimes, events):
        self.meta = meta
        self._lifetimes = lifetimes
        self._events = events

        def meta_int(name, default=None):
            if name not in meta:
                return default
            try:
                return int(meta[name])
            except (TypeError, ValueError):
                return default

        appended = meta_int("events_appended", len(events) or 0)
        if appended is None:
            appended = len(events)
        self.appended = appended
        self.ring_overwritten = meta_int("ring_overwritten", 0) or 0
        self.lost_since_previous_dump = meta_int("lost_since_previous_dump", 0) or 0
        self.holes_meta = meta_int("holes", 0) or 0
        self.events_after_snapshot = meta_int("events_after_snapshot", 0) or 0
        dropped = meta_int("dropped_overflow_total")
        if dropped is None:
            dropped = meta_int("dropped_overflow", 0) or 0
        self.dropped_overflow = dropped
        self.stream_incomplete_tail = meta.get("stream_incomplete_tail") == "1"
        self.stream_truncated = meta.get("stream_truncated") == "1"
        # Pre-window loss: events before the retained window may be missing entirely.
        self.truncated = (
            meta.get("truncated", "0") == "1"
            or appended > len(events)
            or self.ring_overwritten > 0
            or self.lost_since_previous_dump > 0
            or self.dropped_overflow != 0
            or self.stream_incomplete_tail
            or self.stream_truncated
        )
        self.oldest_time = events[0]["time"] if events else None
        self.newest_time = events[-1]["time"] if events else None
        # Provable end of this dump: its snapshot instant when recorded, else the newest
        # retained event (conservative fallback for dumps predating snapshot_time).
        snapshot_time = meta_int("snapshot_time_filetime100ns")
        if snapshot_time == 0:
            snapshot_time = None  # 0 records "not caught up" in stream trailers
        self.provably_until = snapshot_time if snapshot_time is not None else self.newest_time
        checkpoint_time = meta_int("checkpoint_time_filetime100ns")
        if checkpoint_time == 0:
            checkpoint_time = None
        if checkpoint_time is not None and not self.stream_incomplete_tail:
            if self.provably_until is None or checkpoint_time > self.provably_until:
                self.provably_until = checkpoint_time
        if self.stream_truncated:
            self.provably_until = self.newest_time
        if self.stream_incomplete_tail:
            self.provably_until = self.newest_time
        # Missing seqs inside the snapshot span [oldest_seq, newest_seq]: seq gaps between
        # retained rows (time bracket [prev_time, next_time]), plus snapshot head/tail seqs
        # that were not retained. Trailer holes beyond the accounted gaps are unaccounted.
        self.gaps = []
        self.head_missing = False
        self.tail_missing = False
        self.unaccounted_holes = False
        if events:
            accounted = 0
            for prev, cur in zip(events, events[1:]):
                if cur["seq"] > prev["seq"] + 1:
                    self.gaps.append((prev["time"], cur["time"]))
                    accounted += cur["seq"] - prev["seq"] - 1
            snap_oldest = meta_int("oldest_seq")
            snap_newest = meta_int("newest_seq")
            if snap_oldest == 0:
                snap_oldest = None
            if snap_newest == 0:
                snap_newest = None
            if snap_oldest is not None and events[0]["seq"] > snap_oldest:
                self.head_missing = True
                accounted += events[0]["seq"] - snap_oldest
            if snap_newest is not None and events[-1]["seq"] < snap_newest:
                self.tail_missing = True
                accounted += snap_newest - events[-1]["seq"]
            self.unaccounted_holes = self.holes_meta > accounted
            if self.head_missing:
                self.truncated = True

    def _missing_at_or_before(self, t):
        """True when a missing seq could carry an event at or before t (unknown time in its bracket)."""
        if self.unaccounted_holes or self.head_missing:
            return True
        for lo_time, _hi_time in self.gaps:
            if lo_time <= t:
                return True
        if self.tail_missing and self.newest_time is not None and self.newest_time <= t:
            return True
        return False

    def resolve(self, addr, t):
        """Return (status, lifetime-or-None, candidates, detail-notes)."""
        notes = []
        if not self._events:
            if (self.truncated or self.appended > 0 or self.holes_meta > 0
                    or self.events_after_snapshot > 0):
                return "UNKNOWN_TRUNCATED", None, [], ["history_no_retained_events_but_loss_recorded"]
            if self.provably_until is not None and t > self.provably_until:
                return "UNKNOWN_TRUNCATED", None, [], ["after_history_snapshot"]
            return "NONE", None, [], notes
        found = [lt for lt in self._lifetimes
                 if lt.base <= addr < lt.base + lt.size and lt.covers_time(t)]
        # After the dump's provable end (snapshot instant / newest retained event): later
        # events -- including any RESERVE/RELEASE for a covering lifetime -- are not in
        # this file, so neither FOUND nor NONE is provable.
        if self.provably_until is not None and t > self.provably_until:
            return "UNKNOWN_TRUNCATED", None, found, ["after_history_snapshot"]
        # Before the oldest retained event with pre-window history missing, nothing
        # retained can prove or disprove ownership.
        if self.truncated and t < self.oldest_time:
            return "UNKNOWN_TRUNCATED", None, found, ["history_truncated_before_query"]
        # A missing seq at or before t could be this address's RESERVE/RELEASE/state.
        if self._missing_at_or_before(t):
            return "UNKNOWN_TRUNCATED", None, found, ["history_gap_before_query"]
        if len(found) > 1:
            return "AMBIGUOUS", found[0], found, notes
        if len(found) == 1:
            lt = found[0]
            if lt.orphan:
                # Reserve lost: the lifetime provably existed from its first retained
                # event, but its interval start is unprovable -- never FOUND offline.
                return "UNKNOWN_TRUNCATED", None, found, ["start_truncated"]
            if self.truncated:
                notes.append("history_wrapped")
            return "FOUND", lt, found, notes
        if self.truncated:
            notes.append("history_wrapped")
        return "NONE", None, found, notes


def candidate_text(lt):
    start = "?" if lt.start_time is None else str(lt.start_time)
    end = "open" if lt.end_time is None else str(lt.end_time)
    return f"{lt.generation}:{lt.category}:0x{lt.base:x}+0x{lt.size:x}@{start}..{end}"


def parse_datetime_filetime(text):
    """Best-effort WPA datetime -> FILETIME100ns, or None if not a datetime."""
    t = text.strip()
    if not any(sep in t for sep in ("/", ":", "T")):
        return None
    parsed = None
    try:
        parsed = datetime.datetime.fromisoformat(t.replace("Z", "+00:00"))
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S",
                    "%m/%d/%Y %H:%M:%S.%f", "%m/%d/%Y %H:%M:%S", "%H:%M:%S.%f"):
            try:
                parsed = datetime.datetime.strptime(t, fmt)
                break
            except ValueError:
                continue
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.timezone.utc)
    unix_seconds = parsed.timestamp()
    return int(unix_seconds * 10000000) + EPOCH_DELTA_100NS


class Timebase:
    """WPA timestamp -> FILETIME100ns conversion, explicit about what it refuses."""

    def __init__(self, unit, meta, trace_start_filetime100ns, offset):
        self.unit = unit
        self.meta = meta
        self.trace_start = trace_start_filetime100ns
        self.offset = offset or 0

    def _qpc_to_filetime(self, ticks):
        try:
            freq = int(self.meta["qpc_freq"])
            boot_qpc = int(self.meta["boot_qpc"])
            boot_ft = int(self.meta["boot_filetime100ns"])
        except (KeyError, ValueError):
            raise ValueError("qpc timestamps need qpc_freq/boot_qpc/boot_filetime100ns "
                             "in the history dump meta line")
        if ticks < boot_qpc:
            return boot_ft - (boot_qpc - ticks) * 10000000 // freq
        delta = ticks - boot_qpc
        return boot_ft + (delta // freq) * 10000000 + (delta % freq) * 10000000 // freq

    def convert(self, text):
        """Return (filetime100ns, error-note-or-None)."""
        def done(value):
            return value + self.offset, None

        t = str(text).strip().replace(",", "")
        if self.unit == "auto":
            when = parse_datetime_filetime(t)
            if when is not None:
                return done(when)
        try:
            is_int = t.lstrip("+-").isdigit()
            number = int(t) if is_int else float(t)
        except ValueError:
            return None, f"unparseable timestamp {text!r}"
        unit = self.unit
        if unit == "auto":
            magnitude = abs(number)
            if is_int and magnitude >= 10**18:
                unit = "unixns"
            elif is_int and magnitude >= 10**16:
                unit = "filetime100ns"
            elif is_int and 10**15 <= magnitude < 10**16:
                unit = "unixus"
            elif not is_int and 10**9 <= magnitude < 10**11:
                unit = "unixs"
            else:
                return None, ("ambiguous auto timestamp magnitude; pass --time-unit "
                              "(qpc, filetime100ns, unixms, or s/ms/us/ns with "
                              "--trace-start-filetime100ns)")
        try:
            if unit == "filetime100ns":
                return done(int(number))
            if unit == "qpc":
                return done(self._qpc_to_filetime(int(number)))
            if unit == "unixns":
                return done(EPOCH_DELTA_100NS + int(number) // 100)
            if unit == "unixus":
                return done(EPOCH_DELTA_100NS + int(number) * 10)
            if unit == "unixms":
                return done(EPOCH_DELTA_100NS + int(number) * 10000)
            if unit == "unixs":
                return done(EPOCH_DELTA_100NS + int(float(number) * 10000000))
            if unit in ("s", "ms", "us", "ns"):
                if self.trace_start is None:
                    return None, (f"relative {unit} timestamps need "
                                  "--trace-start-filetime100ns (WPA trace start)")
                scale = {"s": 10000000, "ms": 10000, "us": 10, "ns": 0}[unit]
                delta = int(number) // 100 if unit == "ns" else int(float(number) * scale) \
                    if not is_int else int(number) * scale
                return done(self.trace_start + delta)
        except ValueError as exc:
            return None, str(exc)
        return None, f"unknown time unit {unit!r}"


def find_header(lines):
    """Index of the first line that looks like a CSV header row, or 0."""
    for i, line in enumerate(lines[:8]):
        cells = [norm_header(c) for c in next(csv.reader([line]))]
        if any(c in ADDRESS_COLUMNS or "virtualaddress" in c for c in cells):
            return i
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Resolve WPA Hard Fault addresses against a sludgemu VA history dump.")
    ap.add_argument("history", help="VA ownership history CSV (SLUDGE_VA_HISTORY_DUMP output)")
    ap.add_argument("wpa", help="WPA CSV export with a virtual-address and a timestamp column")
    ap.add_argument("--address-col", help="force the address column name")
    ap.add_argument("--time-col", help="force the timestamp column name")
    ap.add_argument("--time-unit", default="auto",
                    choices=["auto", "filetime100ns", "qpc", "unixns", "unixus", "unixms",
                             "unixs", "s", "ms", "us", "ns"],
                    help="WPA timestamp unit (default: auto-detect by magnitude/format)")
    ap.add_argument("--trace-start-filetime100ns", type=int, default=None,
                    help="trace-start FILETIME100ns, required for relative s/ms/us/ns exports")
    ap.add_argument("--time-offset-filetime100ns", type=int, default=0,
                    help="extra FILETIME100ns shift added to every converted timestamp")
    ap.add_argument("--out", help="output CSV path (default: stdout)")
    args = ap.parse_args(argv)

    meta, events = read_history(args.history)
    lifetimes = build_lifetimes(events)
    resolver = Resolver(meta, lifetimes, events)
    timebase = Timebase(args.time_unit, meta, args.trace_start_filetime100ns,
                        args.time_offset_filetime100ns)

    with open(args.wpa, newline="", encoding="utf-8-sig", errors="replace") as fh:
        lines = fh.readlines()
    start = find_header(lines)
    reader = csv.DictReader(lines[start:])
    if not reader.fieldnames:
        raise SystemExit("error: WPA CSV has no header row")
    addr_col = args.address_col or pick_column(reader.fieldnames, ADDRESS_COLUMNS,
                                               ["virtualaddress", "address"])
    time_col = args.time_col or pick_column(reader.fieldnames, TIME_COLUMNS,
                                            ["timestamp", "time"])
    if addr_col is None or time_col is None:
        raise SystemExit(f"error: could not find address/time columns in {reader.fieldnames} "
                         "(pass --address-col/--time-col)")

    extra = ["va_owner_status", "va_category", "va_generation", "va_base", "va_size",
             "va_state", "va_start_time_filetime100ns", "va_last_time_filetime100ns",
             "va_candidates", "va_detail"]
    counts = {}

    def bump(status):
        counts[status] = counts.get(status, 0) + 1

    out_fh = open(args.out, "w", newline="", encoding="utf-8") if args.out else sys.stdout
    try:
        writer = csv.DictWriter(out_fh, fieldnames=list(reader.fieldnames) + extra,
                                extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for raw in reader:
            if raw is None or all(v in (None, "") for v in raw.values()):
                continue
            row = {k: v for k, v in raw.items() if k is not None}
            for col in extra:
                row[col] = ""
            try:
                addr = parse_int(raw.get(addr_col, ""))
            except (ValueError, TypeError):
                row["va_owner_status"] = "UNKNOWN_TIMEBASE"
                row["va_detail"] = f"unparseable address {raw.get(addr_col)!r}"
                bump(row["va_owner_status"])
                writer.writerow(row)
                continue
            when, error = timebase.convert(raw.get(time_col, ""))
            if error is not None:
                row["va_owner_status"] = "UNKNOWN_TIMEBASE"
                row["va_detail"] = error
                bump(row["va_owner_status"])
                writer.writerow(row)
                continue
            status, lt, candidates, notes = resolver.resolve(addr, when)
            row["va_owner_status"] = status
            bump(status)
            if status == "AMBIGUOUS":
                row["va_candidates"] = ";".join(candidate_text(c) for c in candidates)
            if lt is not None:
                row["va_category"] = lt.category
                row["va_generation"] = lt.generation
                row["va_base"] = f"0x{lt.base:x}"
                row["va_size"] = f"0x{lt.size:x}"
                row["va_start_time_filetime100ns"] = "" if lt.start_time is None else lt.start_time
                state = lt.state_at(when, addr)
                if state is not None:
                    row["va_state"] = state["action"]
                    row["va_last_time_filetime100ns"] = state["time"]
                else:
                    row["va_state"] = "reserve"
                    row["va_last_time_filetime100ns"] = "" if lt.start_time is None else lt.start_time
            row["va_detail"] = ";".join(notes)
            writer.writerow(row)
    finally:
        if args.out:
            out_fh.close()
    summary = " ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "rows=0"
    print(f"va-history correlation: {summary} (lifetimes={len(lifetimes)}, "
          f"events={len(events)}, truncated={resolver.truncated})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
