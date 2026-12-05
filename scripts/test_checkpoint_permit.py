#!/usr/bin/env python3
"""Deterministic regression for releasing a broker permit before a reply."""
import contextlib
import io
import threading
import unittest

from checkpoint_launcher import execute_job


class Fixture:
    def __init__(self):
        self.jobs = threading.BoundedSemaphore(1)
        self.fault = threading.Event()
        self.fail = False
        self.calls = 0

    def execute(self, *_args):
        if self.jobs.acquire(blocking=False):
            self.jobs.release()
            raise AssertionError("job did not own worker permit")
        self.calls += 1
        if self.fail:
            raise RuntimeError("synthetic infrastructure fault")
        return {"id": "fixture"}


class PermitHandoff(unittest.TestCase):
    def test_reply_handoff_and_real_busy(self):
        launch = Fixture()
        for _ in range(1000):
            self.assertEqual(execute_job(launch, b"pass", b"", 1000),
                             ("ok", {"id": "fixture"}))
            self.assertTrue(launch.jobs.acquire(blocking=False))
            try:
                self.assertEqual(execute_job(launch, b"pass", b"", 1000), ("busy", None))
            finally:
                launch.jobs.release()
        self.assertEqual(launch.calls, 1000)

    def test_fault_latch_and_release(self):
        launch = Fixture()
        launch.fail = True
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(execute_job(launch, b"pass", b"", 1000),
                             ("unavailable", None))
        self.assertTrue(launch.fault.is_set())
        self.assertTrue(launch.jobs.acquire(blocking=False))
        launch.jobs.release()
        self.assertEqual(execute_job(launch, b"pass", b"", 1000), ("unavailable", None))
        self.assertEqual(launch.calls, 1)


if __name__ == "__main__":
    unittest.main()
