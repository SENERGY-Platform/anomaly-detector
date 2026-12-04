"""
   Copyright 2026 InfAI (CC SES)

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""

import datetime
import unittest
from unittest import mock

from operator_lib.util import Correction

import main
from main import CustomConfig, Operator

UTC = datetime.timezone.utc
T = datetime.datetime(2026, 3, 10, 12, 0, tzinfo=UTC)


class TestCorrection(unittest.TestCase):
    def setUp(self):
        self.operator = Operator()
        self.operator.config = CustomConfig({})
        self.operator.produce = mock.Mock()

    def test_a_correction_changes_no_state_and_sends_nothing(self):
        for data, deletion in (({"value": 5.0, "original_input_ids": "dev"}, False), (None, True)):
            with self.subTest(deletion=deletion):
                ret = self.operator.correct(data, "s", "dev", T, Correction(
                    previous={"value": 1.0}, source="meter-extractor/jobs/1", deletion=deletion))
                self.assertIsNone(ret)
        self.assertEqual({}, self.operator._devices, "a correction is not an arrival")
        self.assertFalse(self.operator._paused)
        self.operator.produce.assert_not_called()

    def test_the_ignored_correction_is_logged_with_its_source(self):
        with mock.patch.object(main.logger, "info") as info:
            self.operator.correct({"value": 5.0}, "s", "dev", T, Correction(source="meter-extractor/jobs/7"))
        info.assert_called_once()
        self.assertIn("meter-extractor/jobs/7", info.call_args.args[0])

    def test_a_normal_message_is_still_inferred_after_a_correction(self):
        self.operator.correct({"value": 5.0}, "s", "dev", T, Correction())
        dt, results, new_model = self.operator.infer(None, {"value": 5.0}, "s", "dev", T)
        self.assertEqual(T, dt)
        self.assertIn("dev", self.operator._devices)


if __name__ == '__main__':
    unittest.main()
