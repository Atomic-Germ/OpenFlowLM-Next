"""
Unit tests for DecisionTask — probability/choice parsing and verdicts.
All network/server calls are mocked so no OFLM server is required.

Run with:
    python3 -m pytest tests/test_decision_checks.py -v
or:
    python3 tests/test_decision_checks.py
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from oflm_test.tasks import DecisionTask


def _make_task():
    with patch.object(DecisionTask, "_get_oflm_version", return_value="0.9.99"), \
         patch.object(DecisionTask, "_fetch_all_models", return_value=[]), \
         patch("os.makedirs"):
        return DecisionTask(base_url="http://127.0.0.1:52625/v1", backend_os="linux")


class TestParseProbability(unittest.TestCase):
    def setUp(self):
        self.task = _make_task()

    def test_bare_number(self):
        self.assertEqual(self.task._parse_probability("0.85"), 0.85)

    def test_percent(self):
        self.assertEqual(self.task._parse_probability("85%"), 0.85)

    def test_prose_wrapped(self):
        self.assertEqual(self.task._parse_probability("The score is 0.2."), 0.2)

    def test_think_block_ignored(self):
        self.assertEqual(
            self.task._parse_probability("<think>maybe 0.9</think>0.4"), 0.4)

    def test_no_number(self):
        self.assertIsNone(self.task._parse_probability("yes"))

    def test_bare_number_above_one_is_not_a_probability(self):
        self.assertIsNone(self.task._parse_probability("42"))


class TestParseChoice(unittest.TestCase):
    OPTIONS = ["billing", "shipping", "tech"]

    def setUp(self):
        self.task = _make_task()

    def test_exact_label(self):
        self.assertEqual(self.task._parse_choice("billing", self.OPTIONS), "billing")

    def test_label_with_punctuation_and_case(self):
        self.assertEqual(self.task._parse_choice("Billing.", self.OPTIONS), "billing")

    def test_label_embedded_in_prose(self):
        self.assertEqual(
            self.task._parse_choice("This should go to billing.", self.OPTIONS), "billing")

    def test_two_options_named_is_ambiguous(self):
        self.assertIsNone(
            self.task._parse_choice("billing or shipping", self.OPTIONS))

    def test_no_option_named(self):
        self.assertIsNone(self.task._parse_choice("someone will handle it", self.OPTIONS))


class TestFormatExact(unittest.TestCase):
    def setUp(self):
        self.task = _make_task()

    def test_bare_probability(self):
        self.assertTrue(self.task._format_exact("0.85", "probability"))
        self.assertTrue(self.task._format_exact("85%", "probability"))

    def test_probability_with_prose_is_not_exact(self):
        self.assertFalse(self.task._format_exact("The score is 0.85", "probability"))

    def test_bare_choice(self):
        self.assertTrue(self.task._format_exact("billing", "choice", ["billing", "tech"]))
        self.assertFalse(
            self.task._format_exact("goes to billing", "choice", ["billing", "tech"]))


class TestJudgements(unittest.TestCase):
    def setUp(self):
        self.task = _make_task()

    def test_strong_correct_passes(self):
        self.assertEqual(self.task._judge_probability(0.9, True)[0], "PASS")
        self.assertEqual(self.task._judge_probability(0.05, False)[0], "PASS")

    def test_weak_correct_soft_fails(self):
        self.assertEqual(self.task._judge_probability(0.6, True)[0], "SOFT-FAIL")
        self.assertEqual(self.task._judge_probability(0.45, False)[0], "SOFT-FAIL")

    def test_wrong_side_fails(self):
        self.assertEqual(self.task._judge_probability(0.2, True)[0], "FAIL")
        self.assertEqual(self.task._judge_probability(0.8, False)[0], "FAIL")

    def test_unparseable_fails(self):
        self.assertEqual(self.task._judge_probability(None, True)[0], "FAIL")

    def test_choice_verdicts(self):
        self.assertEqual(self.task._judge_choice("billing", "billing")[0], "PASS")
        self.assertEqual(self.task._judge_choice("tech", "billing")[0], "FAIL")
        self.assertEqual(self.task._judge_choice(None, "billing")[0], "FAIL")

    def test_complementarity(self):
        self.assertEqual(self.task._judge_complementarity(0.9, 0.1)[0], "PASS")
        self.assertEqual(self.task._judge_complementarity(0.9, 0.85)[0], "SOFT-FAIL")
        self.assertEqual(self.task._judge_complementarity(None, 0.1)[0], "SKIP")


class TestDecideCall(unittest.TestCase):
    """Decision calls are greedy with thinking explicitly disabled."""

    def _capturing_task(self):
        from types import SimpleNamespace
        task = _make_task()
        captured = {}

        def fake_create(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content="0.9"))])

        task.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=fake_create)))
        return task, captured

    def test_thinking_disabled_and_greedy(self):
        task, captured = self._capturing_task()
        self.assertEqual(task._decide("m", "hello"), "0.9")
        self.assertEqual(captured["temperature"], 0.0)
        self.assertEqual(captured["extra_body"]["reasoning_effort"], "none")
        self.assertIs(captured["extra_body"]["think"], False)


class TestSuiteResolution(unittest.TestCase):
    def test_decision_is_a_chat_suite_excluded_from_all(self):
        from types import SimpleNamespace
        from oflm_test import resolve_suites

        args = SimpleNamespace(
            llm=False, embedding=False, audio=False, vision=False,
            tools=False, api=False, decision=False, all=False)
        suites, _ = resolve_suites(args)
        self.assertNotIn("decision", [n for n, on in suites.items() if on])

        args.all = True
        suites, _ = resolve_suites(args)
        self.assertFalse(suites["decision"])
        self.assertFalse(suites["embedding"])
        self.assertTrue(suites["llm"])

        args.all = False
        args.decision = True
        suites, _ = resolve_suites(args)
        self.assertTrue(suites["decision"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
