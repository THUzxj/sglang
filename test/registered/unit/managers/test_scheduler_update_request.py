import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.managers.io_struct import UpdateRequestReqInput
from sglang.srt.managers.scheduler import Scheduler

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestSchedulerUpdateRequest(unittest.TestCase):
    def _new_scheduler(self, *, enabled, running):
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.server_args = SimpleNamespace(enable_pair_scheduler=enabled)
        scheduler.ps = SimpleNamespace(pp_size=1)
        scheduler.disaggregation_mode = DisaggregationMode.NULL
        scheduler.chunked_req = None
        scheduler.paused_compact_queue = []
        scheduler.last_batch = None
        scheduler.policy = MagicMock()
        scheduler._order_context_engineering_waiting_queue = MagicMock()
        req = SimpleNamespace(
            rid="compact-1",
            priority=10,
            context_engineering_kind="compact",
            context_engineering_pair_key="agent-1",
            custom_labels={"request_class": "compact"},
            allow_compact_drain=False,
            _derive_allow_compact_drain=lambda: False,
        )
        scheduler.waiting_queue = [] if running else [req]
        scheduler.running_batch = SimpleNamespace(reqs=[req] if running else [])
        return scheduler, req

    def test_updates_only_with_pair_scheduler(self):
        for enabled in (False, True):
            for running in (False, True):
                with self.subTest(enabled=enabled, running=running):
                    scheduler, req = self._new_scheduler(
                        enabled=enabled, running=running
                    )
                    update = UpdateRequestReqInput(
                        rid=req.rid,
                        priority=1,
                        context_engineering_kind="main",
                        context_engineering_pair_key="agent-2",
                        metadata={"call_kind": "agent_run"},
                        custom_labels={"request_class": "main"},
                        allow_running_kind_update=True,
                    )
                    output = scheduler.update_request(update)

                    self.assertTrue(output.success)
                    self.assertTrue(output.matched)
                    self.assertEqual(req.priority, 1 if enabled else 10)
                    self.assertEqual(
                        req.context_engineering_kind, "main" if enabled else "compact"
                    )
                    self.assertEqual(
                        req.context_engineering_pair_key,
                        "agent-2" if enabled else "agent-1",
                    )
                    if enabled:
                        self.assertIn("priority", output.updated_fields)
                        self.assertIn("context_engineering_kind", output.updated_fields)
                        self.assertEqual(req.custom_labels["call_kind"], "agent_run")
                    else:
                        self.assertEqual(output.updated_fields, [])
                        self.assertIn("pair scheduler is disabled", output.message)
                        self.assertEqual(req.custom_labels, {"request_class": "compact"})
                        scheduler.policy.calc_priority.assert_not_called()
                        scheduler._order_context_engineering_waiting_queue.assert_not_called()

    def test_missing_request_is_still_reported(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                scheduler, _ = self._new_scheduler(enabled=enabled, running=False)
                output = scheduler.update_request(UpdateRequestReqInput(rid="missing"))
                self.assertFalse(output.success)
                self.assertFalse(output.matched)


if __name__ == "__main__":
    unittest.main()
