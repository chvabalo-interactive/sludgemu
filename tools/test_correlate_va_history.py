#!/usr/bin/env python3
"""Synthetic tests for correlate_va_history resolver semantics.

Run with:  py tools/test_correlate_va_history.py
(No recording, emulator, or real dump involved: meta/events are built inline.)

The contract under test: FOUND/NONE only inside provably retained intervals.
Pre-window loss (ring_overwritten / lost_since_previous_dump / truncated),
seq holes, orphan lifetimes (reserve not retained), and queries after the
dump's provable end (snapshot_time_filetime100ns, else newest retained
event) must resolve UNKNOWN_TRUNCATED, never a guessed FOUND/NONE.
"""

import importlib.util
import pathlib
import tempfile
import unittest

_spec = importlib.util.spec_from_file_location(
    "correlate_va_history", pathlib.Path(__file__).with_name("correlate_va_history.py"))
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

BASE = 0x100000
SIZE = 0x20000
ADDR = BASE + 0x1000


def ev(seq, time, gen=1, base=BASE, action="reserve", size=SIZE):
    return {"seq": seq, "time": time, "generation": gen, "base": base,
            "size": size, "category": "virtual", "action": action}


def resolver(meta, events):
    events = sorted(events, key=lambda e: e["seq"])
    return mod.Resolver(meta, mod.build_lifetimes(events), events)


def status(r, addr, t):
    return r.resolve(addr, t)[0]


class CompleteDumpTest(unittest.TestCase):
    def setUp(self):
        self.meta = {"events_appended": "2", "truncated": "0", "oldest_seq": "1",
                     "newest_seq": "2", "snapshot_time_filetime100ns": "500"}
        self.events = [ev(1, 100), ev(2, 200, action="release")]

    def test_found_inside_and_none_after_release(self):
        r = resolver(self.meta, self.events)
        self.assertEqual(status(r, ADDR, 150), "FOUND")
        self.assertEqual(status(r, ADDR, 250), "NONE")
        self.assertEqual(status(r, ADDR, 50), "NONE")  # complete history: before first event

    def test_open_lifetime_resolves_until_snapshot_time_only(self):
        meta = {"events_appended": "1", "truncated": "0", "oldest_seq": "1",
                "newest_seq": "1", "snapshot_time_filetime100ns": "500"}
        r = resolver(meta, [ev(1, 100)])  # no release retained
        self.assertEqual(status(r, ADDR, 400), "FOUND")  # after newest event, <= snapshot
        self.assertEqual(status(r, ADDR, 600), "UNKNOWN_TRUNCATED")  # after snapshot

    def test_no_snapshot_time_falls_back_to_newest_event(self):
        meta = {"events_appended": "1", "truncated": "0"}
        r = resolver(meta, [ev(1, 100)])
        self.assertEqual(status(r, ADDR, 100), "FOUND")
        self.assertEqual(status(r, ADDR, 150), "UNKNOWN_TRUNCATED")


class PreWindowLossTest(unittest.TestCase):
    def test_ring_overwritten_and_lost_count(self):
        # Retained window starts at seq 50 / t=100; 49 events overwritten before it and
        # 7 more lost between dumps. Inside the retained window answers stay provable.
        meta = {"events_appended": "51", "truncated": "1", "ring_overwritten": "49",
                "lost_since_previous_dump": "7", "oldest_seq": "50", "newest_seq": "51",
                "snapshot_time_filetime100ns": "500"}
        r = resolver(meta, [ev(50, 100), ev(51, 200, action="release")])
        self.assertEqual(status(r, ADDR, 50), "UNKNOWN_TRUNCATED")  # before window: was NONE
        self.assertEqual(status(r, ADDR, 150), "FOUND")
        self.assertEqual(status(r, ADDR, 250), "NONE")  # in-window, complete seqs

    def test_orphan_never_found(self):
        # Reserve overwritten; first retained event is a commit at t=100.
        meta = {"events_appended": "51", "truncated": "1", "ring_overwritten": "49",
                "oldest_seq": "50", "newest_seq": "51", "snapshot_time_filetime100ns": "500"}
        r = resolver(meta, [ev(50, 100, action="commit"), ev(51, 200, action="release")])
        self.assertEqual(status(r, ADDR, 150), "UNKNOWN_TRUNCATED")


class HoleTest(unittest.TestCase):
    def test_gap_after_query_does_not_affect_but_gap_before_does(self):
        # seq 3 missing between release@200 (gen1) and reserve@300 (gen2, other base).
        meta = {"events_appended": "4", "truncated": "0", "holes": "1",
                "oldest_seq": "1", "newest_seq": "4", "snapshot_time_filetime100ns": "500"}
        events = [ev(1, 100), ev(2, 200, action="release"),
                  ev(4, 300, gen=2, base=0x900000, action="reserve")]
        r = resolver(meta, events)
        # t=150: missing seq3 is bracketed after t, cannot affect gen1's state then.
        self.assertEqual(status(r, ADDR, 150), "FOUND")
        # t=250: missing event could be a reserve for ADDR -- NONE would be a guess.
        self.assertEqual(status(r, ADDR, 250), "UNKNOWN_TRUNCATED")
        # t=350 on gen2: an overlapping lost lifetime cannot be excluded.
        self.assertEqual(status(r, 0x900000, 350), "UNKNOWN_TRUNCATED")

    def test_snapshot_head_tail_missing(self):
        # Snapshot span seq 1..3 but only seq 2 retained (meta holes=2).
        meta = {"events_appended": "3", "truncated": "0", "holes": "2",
                "oldest_seq": "1", "newest_seq": "3", "snapshot_time_filetime100ns": "500"}
        r = resolver(meta, [ev(2, 100, action="commit")])
        self.assertEqual(status(r, ADDR, 150), "UNKNOWN_TRUNCATED")

    def test_unaccounted_trailer_holes(self):
        # Trailer claims holes the retained seqs cannot account for: always unknown.
        meta = {"events_appended": "2", "truncated": "0", "holes": "5",
                "oldest_seq": "1", "newest_seq": "2", "snapshot_time_filetime100ns": "500"}
        r = resolver(meta, [ev(1, 100), ev(2, 200, action="release")])
        self.assertEqual(status(r, ADDR, 150), "UNKNOWN_TRUNCATED")


class AfterSnapshotTest(unittest.TestCase):
    def test_events_after_snapshot_bounds_resolution(self):
        meta = {"events_appended": "2", "truncated": "0", "events_after_snapshot": "7",
                "oldest_seq": "1", "newest_seq": "2", "snapshot_time_filetime100ns": "500"}
        r = resolver(meta, [ev(1, 100), ev(2, 200, action="release")])
        self.assertEqual(status(r, ADDR, 150), "FOUND")
        # After the snapshot a release/reserve for ADDR may exist in the 7 lost events.
        self.assertEqual(status(r, ADDR, 600), "UNKNOWN_TRUNCATED")


class EmptyHistoryTest(unittest.TestCase):
    def test_truly_empty_is_none(self):
        r = resolver({"events_appended": "0", "truncated": "0"}, [])
        self.assertEqual(status(r, ADDR, 150), "NONE")

    def test_loss_recorded_but_nothing_retained_is_unknown(self):
        r = resolver({"events_appended": "10", "lost_since_previous_dump": "5"}, [])
        self.assertEqual(status(r, ADDR, 150), "UNKNOWN_TRUNCATED")


class ReadHistoryIntegrationTest(unittest.TestCase):
    def test_trailer_and_snapshot_meta_parsed(self):
        text = (
            "# va-history format=1 capacity=16384 events_appended=2 oldest_seq=1 newest_seq=2 "
            "truncated=0 ring_overwritten=0 lost_since_previous_dump=0 "
            "snapshot_time_filetime100ns=500 time_unit=filetime100ns qpc_freq=10000000 "
            "boot_qpc=0 boot_filetime100ns=0\n"
            "seq,time_filetime100ns,generation,base,size,category,action,flags\n"
            "1,100,1,0x100000,0x20000,virtual,reserve,0x0\n"
            "2,200,1,0x100000,0x20000,virtual,release,0x0\n"
            "# va-history-end rows_emitted=2 first_emitted_seq=1 last_emitted_seq=2 holes=0 "
            "events_after_snapshot=3 newest_seq_at_end=5\n"
        )
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "hist.csv"
            path.write_text(text, encoding="utf-8")
            meta, events = mod.read_history(str(path))
        self.assertEqual(meta.get("snapshot_time_filetime100ns"), "500")
        self.assertEqual(meta.get("events_after_snapshot"), "3")
        r = mod.Resolver(meta, mod.build_lifetimes(events), events)
        self.assertEqual(status(r, ADDR, 150), "FOUND")
        self.assertEqual(status(r, ADDR, 600), "UNKNOWN_TRUNCATED")


class StreamHistoryTest(unittest.TestCase):
    def _read(self, text):
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "hist.csv"
            path.write_text(text, encoding="utf-8")
            return mod.read_history(str(path))

    def test_incomplete_tail_rows_dropped_and_flagged(self):
        text = (
            "# va-history format=1 stream=1 capacity=65536 ring_overwritten=0\n"
            "# time_unit=filetime100ns qpc_freq=10000000 boot_qpc=1000 "
            "boot_filetime100ns=100000000000000000 stream_started_filetime100ns=100000000000010000\n"
            "seq,time_filetime100ns,generation,base,size,category,action,flags\n"
            "1,100000000000010000,1,0x100000,0x20000,virtual,reserve,0x0\n"
            "2,100000000000020000,1,0x100000,0x20000,virtual,commit,0x0\n"
            "# va-history-chunk first_seq=1 last_seq=2 rows=2 holes=0 dropped_overflow=0 complete=1\n"
            "3,100000000000030000,1,0x100000,0x20000,virtual,release,0x0\n"
            "4,100000000000040000,2,0x900000,0x20000,virtual,reserve,0x0\n"
        )
        meta, events = self._read(text)
        self.assertEqual([e["seq"] for e in events], [1, 2])
        self.assertEqual(meta.get("stream_incomplete_tail"), "1")
        self.assertEqual(meta.get("stream_tail_dropped"), "2")
        r = mod.Resolver(meta, mod.build_lifetimes(events), events)
        self.assertEqual(status(r, ADDR, events[0]["time"] + 1), "FOUND")
        # The dropped release must not be used: past the last committed event the dump
        # proves nothing while the tail is incomplete.
        self.assertEqual(status(r, ADDR, events[1]["time"] + 10000), "UNKNOWN_TRUNCATED")

    def test_complete_stream_with_trailer_parsed(self):
        text = (
            "# va-history format=1 stream=1 capacity=65536 ring_overwritten=0\n"
            "# time_unit=filetime100ns qpc_freq=10000000 boot_qpc=1000 "
            "boot_filetime100ns=100000000000000000 stream_started_filetime100ns=100000000000010000\n"
            "seq,time_filetime100ns,generation,base,size,category,action,flags\n"
            "1,100000000000010000,1,0x100000,0x20000,virtual,reserve,0x0\n"
            "2,100000000000020000,1,0x100000,0x20000,virtual,release,0x0\n"
            "# va-history-chunk first_seq=1 last_seq=2 rows=2 holes=0 dropped_overflow=0 complete=1\n"
            "# va-history-end stream_complete=1 rows_emitted=2 holes=0 dropped_overflow=0 "
            "events_appended=2 newest_seq_at_end=2\n"
        )
        meta, events = self._read(text)
        self.assertEqual([e["seq"] for e in events], [1, 2])
        self.assertEqual(meta.get("stream_incomplete_tail"), "0")
        self.assertEqual(meta.get("dropped_overflow_total"), "0")
        r = mod.Resolver(meta, mod.build_lifetimes(events), events)
        self.assertEqual(status(r, ADDR, events[0]["time"] + 1), "FOUND")

    def test_dropped_overflow_marks_truncated_prewindow(self):
        text = (
            "# va-history format=1 stream=1 capacity=65536 ring_overwritten=9\n"
            "# time_unit=filetime100ns qpc_freq=10000000 boot_qpc=0 boot_filetime100ns=0\n"
            "seq,time_filetime100ns,generation,base,size,category,action,flags\n"
            "10,100,1,0x100000,0x20000,virtual,reserve,0x0\n"
            "11,200,1,0x100000,0x20000,virtual,release,0x0\n"
            "# va-history-chunk first_seq=10 last_seq=11 rows=2 holes=0 dropped_overflow=3 complete=1\n"
        )
        meta, events = self._read(text)
        self.assertEqual(meta.get("dropped_overflow_total"), "3")
        r = mod.Resolver(meta, mod.build_lifetimes(events), events)
        self.assertEqual(status(r, ADDR, 50), "UNKNOWN_TRUNCATED")
        self.assertEqual(status(r, ADDR, 150), "FOUND")

    def test_unaccounted_chunk_holes_unknown(self):
        text = (
            "# va-history format=1 stream=1 capacity=65536 ring_overwritten=0\n"
            "# time_unit=filetime100ns qpc_freq=10000000 boot_qpc=0 boot_filetime100ns=0\n"
            "seq,time_filetime100ns,generation,base,size,category,action,flags\n"
            "1,100,1,0x100000,0x20000,virtual,reserve,0x0\n"
            "3,300,1,0x100000,0x20000,virtual,commit,0x0\n"
            "# va-history-chunk first_seq=1 last_seq=3 rows=2 holes=5 dropped_overflow=0 complete=1\n"
        )
        meta, events = self._read(text)
        # Span 3 != rows 2 + holes 5: the chunk is corrupt and none of its rows commit.
        self.assertEqual(events, [])
        self.assertEqual(meta.get("stream_corrupt_tail"), "1")
        self.assertEqual(meta.get("holes"), "0")
        r = mod.Resolver(meta, mod.build_lifetimes(events), events)
        self.assertEqual(status(r, ADDR, 150), "UNKNOWN_TRUNCATED")


class QpcAnchorTest(unittest.TestCase):
    def test_qpc_conversion_uses_boot_anchors(self):
        meta = {"qpc_freq": "10000000", "boot_qpc": "5000000",
                "boot_filetime100ns": "134000000000000000"}
        tb = mod.Timebase("qpc", meta, None, 0)
        when, err = tb.convert("15000000")  # boot + 1 s at 10 MHz
        self.assertIsNone(err)
        self.assertEqual(when, 134000000000000000 + 10000000)
        when, err = tb.convert("0")  # boot - 0.5 s
        self.assertIsNone(err)
        self.assertEqual(when, 134000000000000000 - 5000000)

    def test_qpc_without_anchors_refused(self):
        tb = mod.Timebase("qpc", {}, None, 0)
        when, err = tb.convert("12345")
        self.assertIsNone(when)
        self.assertTrue(err)
class StreamBlockerTest(unittest.TestCase):
    def _read(self, text):
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "hist.csv"
            path.write_text(text, encoding="utf-8")
            return mod.read_history(str(path))

    HDR = (
        "# va-history format=1 stream=1 capacity=65536 ring_overwritten=0\n"
        "# time_unit=filetime100ns qpc_freq=10000000 boot_qpc=0 boot_filetime100ns=0\n"
        "seq,time_filetime100ns,generation,base,size,category,action,flags\n"
    )

    def test_crash_before_first_chunk_trusts_nothing(self):
        text = self.HDR + (
            "1,100,1,0x100000,0x20000,virtual,reserve,0x0\n"
            "2,200,1,0x100000,0x20000,virtual,release,0x0\n"
        )
        meta, events = self._read(text)
        self.assertEqual(events, [])
        self.assertEqual(meta.get("stream_incomplete_tail"), "1")
        self.assertEqual(meta.get("stream_tail_dropped"), "2")
        r = mod.Resolver(meta, mod.build_lifetimes(events), events)
        self.assertEqual(status(r, ADDR, 150), "UNKNOWN_TRUNCATED")

    def test_clean_empty_stream_keeps_header_and_resolves_none_inside_bound(self):
        text = self.HDR + (
            "# va-history-end stream_complete=1 rows_emitted=0 holes=0 dropped_overflow=0 "
            "events_appended=0 newest_seq_at_end=0 snapshot_time_filetime100ns=500 "
            "stream_truncated=0 stream_budget_end=2000000\n"
        )
        meta, events = self._read(text)
        self.assertEqual(events, [])
        r = mod.Resolver(meta, mod.build_lifetimes(events), events)
        self.assertEqual(status(r, ADDR, 150), "NONE")
        self.assertEqual(status(r, ADDR, 600), "UNKNOWN_TRUNCATED")

    def test_cumulative_dropped_overflow_never_summed(self):
        text = self.HDR + (
            "1,100,1,0x100000,0x20000,virtual,reserve,0x0\n"
            "# va-history-chunk first_seq=1 last_seq=1 rows=1 holes=0 dropped_overflow=2 complete=1\n"
            "2,200,1,0x100000,0x20000,virtual,release,0x0\n"
            "# va-history-chunk first_seq=2 last_seq=2 rows=1 holes=0 dropped_overflow=5 complete=1\n"
        )
        meta, events = self._read(text)
        self.assertEqual([e["seq"] for e in events], [1, 2])
        self.assertEqual(meta.get("dropped_overflow_total"), "5")

    def test_chunk_row_count_mismatch_commits_nothing(self):
        text = self.HDR + (
            "1,100,1,0x100000,0x20000,virtual,reserve,0x0\n"
            "2,200,1,0x100000,0x20000,virtual,commit,0x0\n"
            "# va-history-chunk first_seq=1 last_seq=2 rows=5 holes=0 dropped_overflow=0 complete=1\n"
        )
        meta, events = self._read(text)
        self.assertEqual(events, [])
        self.assertEqual(meta.get("stream_corrupt_tail"), "1")

    def test_footer_never_commits_pending_rows(self):
        text = self.HDR + (
            "1,100,1,0x100000,0x20000,virtual,reserve,0x0\n"
            "# va-history-chunk first_seq=1 last_seq=1 rows=1 holes=0 dropped_overflow=0 complete=1\n"
            "2,200,1,0x100000,0x20000,virtual,release,0x0\n"
            "# va-history-end stream_complete=1 rows_emitted=2 holes=0 dropped_overflow=0 "
            "events_appended=2 newest_seq_at_end=2\n"
        )
        meta, events = self._read(text)
        self.assertEqual([e["seq"] for e in events], [1])
        self.assertEqual(meta.get("stream_incomplete_tail"), "1")

    def test_interrupted_trailer_without_newline_ignored(self):
        text = self.HDR + (
            "1,100,1,0x100000,0x20000,virtual,reserve,0x0\n"
            "# va-history-chunk first_seq=1 last_seq=1 rows=1 holes=0 dropped_overflow=0 complete=1\n"
            "# va-history-end stream_complete=1 rows_emitted=1 holes=0 dropped_overflow=0"
        )
        meta, events = self._read(text)
        self.assertEqual([e["seq"] for e in events], [1])
        self.assertEqual(meta.get("stream_incomplete_tail"), "1")

    def test_checkpoint_extends_provably_until(self):
        text = self.HDR + (
            "1,100,1,0x100000,0x20000,virtual,reserve,0x0\n"
            "# va-history-chunk first_seq=1 last_seq=1 rows=1 holes=0 dropped_overflow=0 complete=1\n"
            "# va-history-chunk first_seq=2 last_seq=1 rows=0 holes=0 dropped_overflow=0 "
            "checkpoint_time_filetime100ns=500 complete=1\n"
        )
        meta, events = self._read(text)
        self.assertEqual([e["seq"] for e in events], [1])
        self.assertEqual(meta.get("checkpoint_time_filetime100ns"), "500")
        r = mod.Resolver(meta, mod.build_lifetimes(events), events)
        self.assertEqual(status(r, ADDR, 400), "FOUND")
        self.assertEqual(status(r, ADDR, 600), "UNKNOWN_TRUNCATED")

    def test_stream_truncated_flag_marks_prewindow_unknown(self):
        meta = {"events_appended": "2", "truncated": "0", "stream_truncated": "1",
                "oldest_seq": "1", "newest_seq": "2"}
        r = resolver(meta, [ev(1, 100), ev(2, 200, action="release")])
        self.assertEqual(status(r, ADDR, 50), "UNKNOWN_TRUNCATED")
        self.assertEqual(status(r, ADDR, 150), "FOUND")
class FinalBlockerTest(unittest.TestCase):
    def _read(self, text):
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "hist.csv"
            path.write_text(text, encoding="utf-8")
            return mod.read_history(str(path))

    HDR = (
        "# va-history format=1 stream=1 capacity=65536 ring_overwritten=0\n"
        "# time_unit=filetime100ns qpc_freq=10000000 boot_qpc=0 boot_filetime100ns=0\n"
        "seq,time_filetime100ns,generation,base,size,category,action,flags\n"
    )

    def test_header_only_crashed_stream_unknown_not_none(self):
        meta, events = self._read(self.HDR)
        self.assertEqual(events, [])
        self.assertEqual(meta.get("stream_incomplete_tail"), "1")
        r = mod.Resolver(meta, mod.build_lifetimes(events), events)
        self.assertEqual(status(r, ADDR, 150), "UNKNOWN_TRUNCATED")

    def test_chunk_continuity_gap_is_corrupt(self):
        text = self.HDR + (
            "1,100,1,0x100000,0x20000,virtual,reserve,0x0\n"
            "# va-history-chunk first_seq=1 last_seq=1 rows=1 holes=0 dropped_overflow=0 complete=1\n"
            "3,300,1,0x100000,0x20000,virtual,commit,0x0\n"
            "# va-history-chunk first_seq=3 last_seq=3 rows=1 holes=0 dropped_overflow=0 complete=1\n"
        )
        meta, events = self._read(text)
        self.assertEqual([e["seq"] for e in events], [1])
        self.assertEqual(meta.get("stream_corrupt_tail"), "1")

    def test_first_chunk_must_match_ring_overwritten(self):
        text = (
            "# va-history format=1 stream=1 capacity=65536 ring_overwritten=5\n"
            "# time_unit=filetime100ns qpc_freq=10000000 boot_qpc=0 boot_filetime100ns=0\n"
            "seq,time_filetime100ns,generation,base,size,category,action,flags\n"
            "1,100,1,0x100000,0x20000,virtual,reserve,0x0\n"
            "# va-history-chunk first_seq=1 last_seq=1 rows=1 holes=0 dropped_overflow=0 complete=1\n"
        )
        meta, events = self._read(text)
        self.assertEqual(events, [])
        self.assertEqual(meta.get("stream_corrupt_tail"), "1")

    def test_torn_snapshot_trailer_sneaks_no_bound(self):
        text = (
            "# va-history format=1 capacity=65536 events_appended=2 oldest_seq=1 newest_seq=2 "
            "truncated=0 ring_overwritten=0 lost_since_previous_dump=0 "
            "time_unit=filetime100ns qpc_freq=10000000 boot_qpc=0 boot_filetime100ns=0\n"
            "seq,time_filetime100ns,generation,base,size,category,action,flags\n"
            "1,100,1,0x100000,0x20000,virtual,reserve,0x0\n"
            "2,200,1,0x100000,0x20000,virtual,release,0x0\n"
            "# va-history-end rows_emitted=2 first_emitted_seq=1 last_emitted_seq=2 holes=99 "
            "events_after_snapshot=0 newest_seq_at_end=2 snapshot_time_filetime100ns=999999"
        )
        meta, events = self._read(text)
        self.assertEqual([e["seq"] for e in events], [1, 2])
        self.assertIsNone(meta.get("snapshot_time_filetime100ns"))
        self.assertIsNone(meta.get("holes"))
        r = mod.Resolver(meta, mod.build_lifetimes(events), events)
        self.assertEqual(status(r, ADDR, 150), "FOUND")
        self.assertEqual(status(r, ADDR, 500), "UNKNOWN_TRUNCATED")

    def test_snapshot_interval_after_cap_not_extended(self):
        text = self.HDR + (
            "1,100,1,0x100000,0x20000,virtual,reserve,0x0\n"
            "2,200,1,0x100000,0x20000,virtual,release,0x0\n"
            "# va-history-chunk first_seq=1 last_seq=2 rows=2 holes=0 dropped_overflow=0 complete=1\n"
            "# va-history-end stream_complete=1 rows_emitted=2 holes=0 dropped_overflow=0 "
            "events_appended=900 snapshot_time_filetime100ns=500 stream_truncated=1 "
            "stream_budget_end=2\n"
        )
        meta, events = self._read(text)
        self.assertEqual([e["seq"] for e in events], [1, 2])
        r = mod.Resolver(meta, mod.build_lifetimes(events), events)
        self.assertEqual(status(r, ADDR, 50), "UNKNOWN_TRUNCATED")
        self.assertEqual(status(r, ADDR, 150), "FOUND")
        self.assertEqual(status(r, ADDR, 250), "UNKNOWN_TRUNCATED")
if __name__ == "__main__":
    unittest.main(verbosity=2)
