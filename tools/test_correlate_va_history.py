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


if __name__ == "__main__":
    unittest.main(verbosity=2)
