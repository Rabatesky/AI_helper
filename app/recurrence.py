"""Календарные серии привязаны к местной дате, короткие интервалы к UTC."""

import calendar
import json
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta, timezone

from app.config import TIMEZONE
from app.prompts import MONTHS

DAILY, WEEKLY, MONTHLY, YEARLY, INTERVAL = "daily", "weekly", "monthly", "yearly", "interval"
WEEKDAYS = (
    "понедельникам",
    "вторникам",
    "средам",
    "четвергам",
    "пятницам",
    "субботам",
    "воскресеньям",
)


class RecurrenceError(ValueError):
    """Некорректное расписание."""


def number(value, name, maximum=None):
    if type(value) is not int or value < 1 or (maximum and value > maximum):
        limit = f" до {maximum}" if maximum else ""
        raise RecurrenceError(f"{name} должно быть целым числом от 1{limit}")
    return value


def parse_date(value):
    try:
        result = date.fromisoformat(value)
        if result.isoformat() == value:
            return result
    except (ValueError, TypeError):
        pass
    raise RecurrenceError("нужна существующая дата в формате ГГГГ-ММ-ДД")


def parse_time(value):
    try:
        result = time.fromisoformat(value)
        if result.strftime("%H:%M") == value:
            return result
    except (ValueError, TypeError):
        pass
    raise RecurrenceError("уточни у пользователя время в формате ЧЧ:ММ")


def shift_month(day, delta, preferred=None):
    year, m = divmod(day.year * 12 + day.month - 1 + delta, 12)
    if not 1 <= year <= 9999:
        raise RecurrenceError("дата вне календарного диапазона")
    return date(year, m + 1, min(preferred or day.day, calendar.monthrange(year, m + 1)[1]))


def series_end(base, until=None, duration_months=None, duration_days=None):
    end = parse_date(until) if until is not None else None
    if duration_months is not None or duration_days is not None:
        if end or (duration_months is not None and duration_days is not None):
            raise RecurrenceError("задай один срок серии")
        if duration_months is not None:
            end = shift_month(base, number(duration_months, "Число месяцев")) - timedelta(days=1)
        else:
            end = base + timedelta(days=number(duration_days, "Число дней") - 1)
    return end


def period(n, forms):
    index = 2 if 11 <= n % 100 <= 14 else 0 if n % 10 == 1 else 1 if 2 <= n % 10 <= 4 else 2
    return f"раз в {n} {forms[index]}"


@dataclass(frozen=True)
class Recurrence:
    kind: str
    hour: int = 0
    minute: int = 0
    weekdays: frozenset[int] = frozenset()
    day_of_month: int = 1
    every_minutes: int = 0
    every: int = 1
    anchor: date | None = None
    until: date | None = None
    remaining: int | None = None

    @classmethod
    def build(
        cls,
        kind,
        at=None,
        weekdays=None,
        day_of_month=None,
        every_minutes=None,
        *,
        every=1,
        start_date=None,
        month=None,
        until=None,
        count=None,
        duration_months=None,
        duration_days=None,
        now=None,
    ):
        today = (now or datetime.now(timezone.utc)).astimezone(TIMEZONE).date()
        start = parse_date(start_date) if start_date is not None else None
        end = series_end(start or today, until, duration_months, duration_days)
        if count is not None:
            number(count, "Количество повторов")
        number(every, "Значение every")
        if kind == INTERVAL:
            if (
                every != 1
                or any(x is not None for x in (start, weekdays, month, day_of_month))
                or at
            ):
                raise RecurrenceError(
                    "для интервалов укажи только every_minutes и ограничения серии"
                )
            if number(every_minutes, "Число минут", 1440) < 5:
                raise RecurrenceError("минимальный интервал 5 минут")
            return cls(kind, every_minutes=every_minutes, until=end, remaining=count)

        if kind not in (DAILY, WEEKLY, MONTHLY, YEARLY) or every_minutes is not None:
            raise RecurrenceError("проверь тип календарного повтора")
        clock = parse_time(at)
        if weekdays is not None and kind != WEEKLY:
            raise RecurrenceError("дни недели задаются только для weekly")
        if month is not None and kind != YEARLY:
            raise RecurrenceError("месяц задаётся только для yearly")
        if day_of_month is not None and kind not in (MONTHLY, YEARLY):
            raise RecurrenceError("число месяца задаётся только для monthly или yearly")
        anchor = start or today
        days = frozenset()
        day = 1
        if kind == DAILY:
            if not start and every > 1:
                anchor += timedelta(days=every)
        elif kind == WEEKLY:
            if weekdays is None and (start or every > 1):
                weekdays = [anchor.isoweekday()]
            if not isinstance(weekdays, list) or not weekdays:
                raise RecurrenceError("укажи дни недели от 1 до 7")
            days = frozenset(number(d, "Значение дня недели", 7) - 1 for d in weekdays)
            if not start and every > 1:
                anchor += timedelta(weeks=every, days=min((d - anchor.weekday()) % 7 for d in days))
        else:
            if month is not None:
                number(month, "Значение месяца", 12)
                if start and start.month != month:
                    raise RecurrenceError("месяц не совпадает с началом серии")
                if day_of_month is None and not start:
                    raise RecurrenceError("уточни число месяца")
            day = number(
                day_of_month if day_of_month is not None else anchor.day, "Число месяца", 31
            )
            if kind == YEARLY and day > calendar.monthrange(2000, month or anchor.month)[1]:
                raise RecurrenceError("такой даты не бывает")
            if not start:
                if kind == YEARLY and month is not None:
                    anchor = shift_month(date(today.year, month, 1), 12 * every if every > 1 else 0)
                elif every > 1 or day_of_month is None:
                    anchor = shift_month(today, every * (12 if kind == YEARLY else 1), 1)
        return cls(
            kind,
            clock.hour,
            clock.minute,
            days,
            day,
            every=every,
            anchor=anchor,
            until=end,
            remaining=count,
        )

    def next_after(self, moment: datetime, previous=None) -> datetime | None:
        """Первый будущий срок. Пропущенные периоды перескакиваем арифметически."""
        now = moment.astimezone(timezone.utc)
        try:
            if self.kind == INTERVAL:
                step = timedelta(minutes=self.every_minutes)
                base = previous or now
                result = base + ((now - base) // step + 1) * step
            else:
                result = self._calendar_next(now)
        except (OverflowError, RecurrenceError):
            return None
        if self.until and result.astimezone(TIMEZONE).date() > self.until:
            return None
        return result

    def _calendar_next(self, now):
        today = now.astimezone(TIMEZONE).date()
        # У старых правил нет anchor, а шаг всегда равен единице.
        first = self.anchor or (today.replace(day=1) if self.kind == MONTHLY else today)
        target = max(first, today)
        clock = time(self.hour, self.minute)

        def at(day):
            return datetime.combine(day, clock, TIMEZONE).astimezone(timezone.utc)

        if self.kind == DAILY:
            day = target + timedelta(days=(first - target).days % self.every)
            return at(day) if at(day) > now else at(day + timedelta(days=self.every))
        if self.kind == WEEKLY:
            monday = first - timedelta(days=first.weekday())
            weeks = (target - monday).days // 7
            week = monday + timedelta(weeks=weeks - weeks % self.every)
            for _ in range(2):
                for weekday in sorted(self.weekdays):
                    day = week + timedelta(days=weekday)
                    if day >= target and at(day) > now:
                        return at(day)
                week += timedelta(weeks=self.every)
            raise RecurrenceError("нет подходящих дней недели")

        stride = self.every * (12 if self.kind == YEARLY else 1)
        months = (target.year - first.year) * 12 + target.month - first.month
        offset = months - months % stride
        day = shift_month(first, offset, self.day_of_month)
        if day < first or at(day) <= now:
            day = shift_month(first, offset + stride, self.day_of_month)
        return at(day)

    def describe(self):
        n = self.every
        if self.kind == INTERVAL:
            m = self.every_minutes
            label = (
                period(m // 60, ("час", "часа", "часов"))
                if m % 60 == 0
                else period(m, ("минуту", "минуты", "минут"))
            )
        elif self.kind == DAILY:
            label = "каждый день" if n == 1 else period(n, ("день", "дня", "дней"))
        elif self.kind == WEEKLY:
            names = ", ".join(WEEKDAYS[d] for d in sorted(self.weekdays))
            label = (
                ("по " + names)
                if n == 1
                else period(n, ("неделю", "недели", "недель")) + " по " + names
            )
        elif self.kind == MONTHLY:
            label = (
                "ежемесячно" if n == 1 else period(n, ("месяц", "месяца", "месяцев"))
            ) + f" {self.day_of_month}-го числа"
        else:
            label = (
                "ежегодно" if n == 1 else period(n, ("год", "года", "лет"))
            ) + f" {self.day_of_month} {MONTHS[self.anchor.month - 1]}"
        if self.kind != INTERVAL:
            label += f" в {self.hour:02d}:{self.minute:02d}"
        if self.until:
            label += f", по {self.until:%d.%m.%Y} включительно"
        if self.remaining is not None:
            label += f", осталось отправить {self.remaining}"
        return label

    def to_json(self):
        data = asdict(self)
        data["weekdays"] = sorted(self.weekdays)
        return json.dumps(data, default=date.isoformat)

    @classmethod
    def from_json(cls, raw):
        if not raw:
            return None
        data = json.loads(raw)
        data["weekdays"] = frozenset(data.get("weekdays", []))
        for key in ("anchor", "until"):
            if data.get(key):
                data[key] = parse_date(data[key])
        return cls(**data)
