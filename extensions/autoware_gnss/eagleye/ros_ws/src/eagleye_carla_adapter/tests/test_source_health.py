import unittest
from eagleye_carla_adapter.source_health import selected_source_health


class SourceHealthTest(unittest.TestCase):
    def setUp(self):
        self.d = {'localization: ekf_localizer': dict(stamp_s=100, level=0, values={}),
                  'ndt_scan_matcher: scan_matching_status': dict(
                      stamp_s=100, level=0, values={'is_activated': 'True'})}

    def test_warmup_requires_native_ndt(self):
        self.assertEqual(selected_source_health(100, 'waiting_for_eagleye', self.d)['level'], 0)
        self.d['ndt_scan_matcher: scan_matching_status']['level'] = 1
        self.assertEqual(selected_source_health(100, 'waiting_for_eagleye', self.d)['level'], 1)

    def test_inactive_ndt_cannot_pass_warmup(self):
        self.d['ndt_scan_matcher: scan_matching_status']['values']['is_activated'] = 'False'
        self.assertEqual(selected_source_health(100, 'request_pending', self.d)['level'], 2)

    def test_after_handoff_requires_fresh_valid_eagleye(self):
        self.d['ndt_scan_matcher: scan_matching_status']['level'] = 1
        self.assertEqual(selected_source_health(100, 'ndt_deactivated', self.d, 99.9, True)['level'], 0)
        for stamp, valid in [(97, True), (101, True), (99.9, False), (None, True)]:
            self.assertEqual(selected_source_health(100, 'ndt_deactivated', self.d, stamp, valid)['level'], 2)

    def test_native_ekf_warning_or_error_preserved(self):
        for level in (1, 2):
            self.d['localization: ekf_localizer']['level'] = level
            self.assertEqual(selected_source_health(100, 'ndt_deactivated', self.d, 100, True)['level'], level)

    def test_stale_ekf_fails_even_with_new_pose(self):
        self.assertEqual(selected_source_health(103, 'ndt_deactivated', self.d, 103, True)['level'], 2)

    def test_missing_clock_and_controller_failure_fail(self):
        self.assertEqual(selected_source_health(None, 'waiting_for_eagleye', self.d)['level'], 2)
        self.assertEqual(selected_source_health(100, 'failed', self.d, 100, True)['level'], 2)
