import logging
import unittest
from typing import TypedDict
from unittest.mock import AsyncMock, MagicMock, patch

from finance_agent.key_rotator import KeyRotator
from finance_agent.prompt import SYSTEM_PROMPT
from finance_agent.tools import EDGARSearch, PriceHistory, TavilyWebSearch


class SearchArguments(TypedDict, total=False):
    start_date: str
    end_date: str | None


class UnrestrictedDateConfigurationTests(unittest.TestCase):
    def test_prompt_and_tool_schemas_have_no_fixed_cutoff(self):
        self.assertNotIn("Today's date", SYSTEM_PROMPT)
        for date in ("May 31, 2025", "March 1, 2026", "2025-05-31", "2026-03-01"):
            self.assertNotIn(date, SYSTEM_PROMPT)
        for tool_class in (TavilyWebSearch, EDGARSearch, PriceHistory):
            with self.subTest(tool=tool_class.name):
                self.assertNotIn("default", tool_class.parameters["end_date"])
                self.assertNotIn(
                    "2025-05-31", tool_class.parameters["end_date"]["description"]
                )


class SearchDateTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.web_client = MagicMock()
        self.web_client.search = AsyncMock(return_value={"results": []})
        self.web = TavilyWebSearch(
            key_rotator=KeyRotator(["offline-test-key"]),
            client_factory=lambda key: self.web_client,
        )
        self.edgar = EDGARSearch(key_rotator=KeyRotator(["offline-test-key"]))

        response = MagicMock()
        response.__aenter__.return_value = response
        response.json = AsyncMock(return_value={"filings": []})
        self.session = MagicMock()
        self.session.__aenter__.return_value = self.session
        self.session.post.return_value = response
        session_patch = patch(
            "finance_agent.tools.aiohttp.ClientSession", return_value=self.session
        )
        session_patch.start()
        self.addCleanup(session_patch.stop)

    async def test_missing_end_dates_do_not_send_a_cutoff(self):
        cases: tuple[SearchArguments, ...] = (
            {},
            {"end_date": None},
            {"start_date": "2026-06-01"},
            {"start_date": "2026-06-01", "end_date": None},
        )
        for arguments in cases:
            for tool in (self.web, self.edgar):
                with self.subTest(tool=tool.name, arguments=arguments):
                    await tool._execute_search("test query", **arguments)
                    if tool is self.web:
                        payload = self.web_client.search.call_args.kwargs
                        self.assertNotIn("end_date", payload)
                        if "start_date" in arguments:
                            self.assertEqual(payload["start_date"], arguments["start_date"])
                    else:
                        payload = self.session.post.call_args.kwargs["json"]
                        self.assertEqual(
                            payload["startDate"], arguments.get("start_date", "1900-01-01")
                        )
                        self.assertNotIn("endDate", payload)

    async def test_date_ranges_are_sent_without_clipping(self):
        cases = (
            ("2025-01-01", "2026-06-30"),
            ("2026-06-01", "2026-06-30"),
            ("2024-01-01", "2024-12-31"),
            ("2025-05-31", "2025-05-31"),
        )
        for start, end in cases:
            for tool in (self.web, self.edgar):
                with self.subTest(tool=tool.name, start=start, end=end):
                    await tool._execute_search(
                        "test query", start_date=start, end_date=end
                    )
                    if tool is self.web:
                        payload = self.web_client.search.call_args.kwargs
                        self.assertEqual(payload["start_date"], start)
                        self.assertEqual(payload["end_date"], end)
                    else:
                        payload = self.session.post.call_args.kwargs["json"]
                        self.assertEqual(payload["startDate"], start)
                        self.assertEqual(payload["endDate"], end)

    async def test_invalid_dates_are_rejected_before_searching(self):
        cases: tuple[tuple[SearchArguments, str], ...] = (
            (SearchArguments(start_date="2025/01/01"), "start_date"),
            (SearchArguments(end_date="not-a-date"), "end_date"),
            (
                SearchArguments(start_date="2025-05-02", end_date="2025-05-01"),
                "later than end_date",
            ),
            (
                SearchArguments(start_date="2026-06-30", end_date="2026-06-01"),
                "later than end_date",
            ),
        )
        for arguments, message in cases:
            for tool in (self.web, self.edgar):
                with self.subTest(tool=tool.name, arguments=arguments):
                    with self.assertRaisesRegex(ValueError, message):
                        await tool._execute_search("test query", **arguments)
        self.web_client.search.assert_not_awaited()
        self.session.post.assert_not_called()


class PriceDateTests(unittest.IsolatedAsyncioTestCase):
    async def test_date_ranges_are_fetched_without_clipping(self):
        tool = PriceHistory(api_key="offline-test-key")
        cases = (
            ("2025-01-01", "2026-06-30"),
            ("2026-06-01", "2026-06-30"),
            ("2024-01-01", "2024-12-31"),
            ("2025-05-31", "2025-05-31"),
        )
        for start, end in cases:
            with self.subTest(start=start, end=end):
                with patch.object(tool, "_fetch", new=AsyncMock(return_value=[])) as fetch:
                    result = await tool.execute(
                        {
                            "ticker": "AAPL",
                            "asset_class": "equity",
                            "start_date": start,
                            "end_date": end,
                        },
                        {},
                        logging.getLogger(__name__),
                    )
                self.assertIsNone(result.error)
                fetch.assert_awaited_once_with("equity", "AAPL", start, end)

    async def test_invalid_dates_are_rejected_before_fetching_prices(self):
        tool = PriceHistory(api_key="offline-test-key")
        cases = (
            ("2025/01/01", "2025-05-01", "start_date"),
            ("2025-01-01", "not-a-date", "end_date"),
            ("2025-05-02", "2025-05-01", "later than end_date"),
            ("2026-06-30", "2026-06-01", "later than end_date"),
        )
        for start, end, message in cases:
            with self.subTest(start=start, end=end):
                with patch.object(tool, "_fetch", new=AsyncMock()) as fetch:
                    result = await tool.execute(
                        {
                            "ticker": "AAPL",
                            "asset_class": "equity",
                            "start_date": start,
                            "end_date": end,
                        },
                        {},
                        logging.getLogger(__name__),
                    )
                self.assertIsNotNone(result.error)
                self.assertIn(message, result.error or "")
                fetch.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
