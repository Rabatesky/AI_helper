import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

os.environ.update(
    TZ="Europe/Moscow", BOT_TOKEN="123:test", ALLOWED_USER_IDS="1", GROQ_API_KEY="test"
)

from app.config import TIMEZONE
from app.db import connect
from app.recurrence import Recurrence, RecurrenceError
from app.reminders import ReminderScheduler, ReminderStore
from app.tools import ToolBox, ToolContext


def local(value):
    return datetime.fromisoformat(value).replace(tzinfo=TIMEZONE)


NOW = local("2026-12-21T15:00")


class Calendar(unittest.TestCase):
    def series(self, kind, expected, now=NOW, **opts):
        rule = Recurrence.build(kind, at="18:00", now=now, **opts)
        for day in expected:
            rule = Recurrence.from_json(rule.to_json())
            now = rule.next_after(now)
            self.assertEqual(now, local(day + "T18:00"))

    def test_alternate(self):
        self.series("daily", ["2026-12-23", "2026-12-25"], every=2)

    def test_start(self):
        self.series("daily", ["2026-12-21", "2026-12-23"], every=2, start_date="2026-12-21")

    def test_days_vs_months(self):
        self.series("daily", ["2027-02-19"], every=60)
        self.series("monthly", ["2027-02-21"], every=2)

    def test_month_end(self):
        self.series(
            "monthly", ["2027-02-28", "2027-03-31"], now=local("2027-01-31T19:00"), day_of_month=31
        )
        self.series(
            "monthly",
            ["2027-02-28", "2027-04-30", "2027-06-30", "2027-08-31"],
            now=local("2026-12-31"),
            every=2,
        )

    def test_year(self):
        self.series("yearly", ["2026-12-25", "2027-12-25"], month=12, day_of_month=25)
        self.series("yearly", ["2027-12-21", "2028-12-21"])
        self.series("yearly", ["2028-12-21"], every=2)

    def test_leap(self):
        self.series("yearly", ["2027-02-28", "2028-02-29", "2029-02-28"], month=2, day_of_month=29)

    def test_week(self):
        self.series("weekly", ["2027-01-11", "2027-01-13", "2027-02-01"], every=3, weekdays=[1, 3])

    def test_legacy(self):
        for kind, expected in [
            ("daily", "2026-12-22"),
            ("weekly", "2026-12-28"),
            ("monthly", "2027-01-01"),
        ]:
            rule = Recurrence.from_json('{"kind":"' + kind + '","weekdays":[0],"hour":9}')
            self.assertEqual(rule.next_after(NOW), local(expected + "T09:00"))

    def test_limit(self):
        r = Recurrence.build("daily", "18:00", every=2, until="2026-12-23", now=NOW)
        self.assertIsNone(r.next_after(r.next_after(NOW)))
        r = Recurrence.build("daily", "18:00", duration_months=1, now=NOW)
        self.assertEqual(str(r.until), "2027-01-20")

    def test_invalid(self):
        for params in [
            dict(at=""),
            dict(every=0),
            dict(every=-1),
            dict(count=0),
            dict(start_date="2027-02-29"),
        ]:
            with self.assertRaises(RecurrenceError):
                Recurrence.build("daily", **{"at": "18:00", **params})

    def test_dst(self):
        zone = ZoneInfo("Europe/Amsterdam")
        with patch("app.recurrence.TIMEZONE", zone):
            start = datetime(2027, 3, 27, 9, tzinfo=zone)
            r = Recurrence.build("daily", "09:00", every=2, now=start)
            self.assertEqual(
                r.next_after(start).astimezone(zone), datetime(2027, 3, 29, 9, tzinfo=zone)
            )


class Integration(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.db"
        self.open_db()
        for module in ("app.tools", "app.reminders"):
            clock = patch(module + ".datetime", wraps=datetime)
            mock = clock.start()
            self.addCleanup(clock.stop)
            mock.now.side_effect = lambda tz: self.now.astimezone(tz)
        self.now = NOW

    def open_db(self):
        conn = connect(self.path)
        self.addCleanup(conn.close)
        self.store = ReminderStore(conn)
        self.box = ToolBox(self.store, None)
        self.bot = AsyncMock()
        self.scheduler = ReminderScheduler(self.store, self.bot)

    async def create(self, **args):
        return await self.box.execute(
            "create_recurring_reminder", dict(what="Фильтр", **args), ToolContext(1, 2)
        )

    async def edit(self, user=1, **args):
        return await self.box.execute(
            "edit_reminder", dict(reminder_id=1, **args), ToolContext(user, 2)
        )

    def current(self):
        return self.store.active(1, 1)

    async def tick(self, value):
        self.now = local(value)
        await self.scheduler._tick()

    async def test_missing_time(self):
        self.assertIn("уточни", await self.create(kind="daily", every=2))
        self.assertIsNone(self.current())

    async def test_restart(self):
        await self.create(kind="daily", every=2, at="18:00", count=2)
        await self.tick("2026-12-24T11:00")
        self.store._conn.close()
        self.open_db()
        self.assertEqual(self.current().repeat.remaining, 1)
        self.assertEqual(self.current().fire_at, local("2026-12-25T18:00"))
        await self.tick("2026-12-25T18:00")
        self.assertIsNone(self.current())
        self.bot.send_message.assert_awaited_once()

    async def test_edit(self):
        await self.create(kind="daily", at="18:00", count=5)
        await self.edit(every=2)
        await self.tick("2026-12-23T18:00")
        await self.edit(at="19:00", what="Новый текст")
        self.assertEqual(self.current().fire_at, local("2026-12-25T19:00"))
        self.assertEqual(self.current().text, "Новый текст")
        self.assertEqual(self.current().repeat.remaining, 4)
        await self.edit(kind="monthly", every=2, clear_count=True)
        self.assertEqual(self.current().fire_at, local("2027-02-23T19:00"))
        self.assertIsNone(self.current().repeat.remaining)

    async def test_invalid_edit(self):
        await self.create(kind="daily", at="18:00")
        old = self.current()
        await self.edit(user=2, what="Нельзя")
        await self.edit(until="2026-12-20")
        await self.edit(every=0)
        self.assertEqual(old, self.current())

    async def test_interval(self):
        await self.create(kind="interval", every_minutes=30, count=2)
        await self.tick("2026-12-21T15:31")
        self.assertEqual(self.current().fire_at, local("2026-12-21T16:00"))

    async def test_end(self):
        await self.create(kind="daily", every=2, at="18:00", until="2026-12-23")
        await self.tick("2026-12-23T18:00")
        self.bot.send_message.assert_awaited_once()
        self.assertIsNone(self.current())

    async def test_expired(self):
        await self.create(kind="daily", at="18:00", duration_days=2)
        await self.tick("2026-12-23T10:00")
        self.bot.send_message.assert_not_awaited()
        self.assertIsNone(self.current())

    async def test_once(self):
        await self.box.execute(
            "create_reminder", dict(what="Разовое", when="2026-12-22T11:00"), ToolContext(1, 2)
        )
        await self.edit(at="12:00")
        self.assertEqual(self.current().fire_at, local("2026-12-22T12:00"))
        await self.tick("2026-12-22T12:00")
        self.assertIsNone(self.current())

    async def test_failed_delivery(self):
        await self.create(kind="daily", at="18:00", count=1)
        self.bot.send_message.side_effect = RuntimeError("offline")
        with self.assertLogs("app.reminders", level="ERROR"):
            await self.tick("2026-12-21T18:00")
        self.assertEqual(self.current().repeat.remaining, 1)
        self.bot.send_message.side_effect = None
        await self.tick("2026-12-22T18:00")
        self.assertIsNone(self.current())

    async def test_long_downtime(self):
        await self.create(kind="daily", every=2, at="18:00", count=2)
        await self.tick("2027-01-03T11:00")
        self.bot.send_message.assert_not_awaited()
        self.assertEqual(self.current().fire_at, local("2027-01-04T18:00"))
        self.assertEqual(self.current().repeat.remaining, 2)

    async def test_cancel(self):
        await self.create(kind="yearly", month=12, day_of_month=25, at="18:00")
        await self.box.execute("cancel_reminder", dict(reminder_id=1), ToolContext(1, 2))
        await self.tick("2026-12-25T18:00")
        self.assertIsNone(self.current())
        self.bot.send_message.assert_not_awaited()

    async def test_edit_leap(self):
        await self.create(kind="yearly", month=2, day_of_month=29, at="18:00")
        await self.edit(at="20:00")
        await self.tick("2027-02-28T20:00")
        self.assertEqual(self.current().fire_at, local("2028-02-29T20:00"))

    async def test_edit_duration(self):
        await self.create(kind="daily", every=2, at="18:00")
        await self.edit(duration_days=4)
        self.assertEqual(str(self.current().repeat.until), "2026-12-24")
        await self.edit(clear_until=True)
        self.assertIsNone(self.current().repeat.until)
