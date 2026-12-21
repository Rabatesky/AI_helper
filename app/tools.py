"""Инструменты, которые модель может попросить выполнить.

Здесь две связанные вещи: описания функций для модели (TOOL_SPECS) и их
исполнение (ToolBox). Описание — это тоже промпт: от его точности напрямую
зависит, поймёт ли модель, когда функцию звать, а когда нет. Формулировки
здесь выстраданы на тестах, менять их стоит осознанно.

Результат выполнения возвращается модели обычным текстом — в том числе текст
ошибки. Это штатный путь: получив «время в прошлом», модель переспросит или
исправится сама, без нашего участия.
"""

import logging
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone

from app.config import TIMEZONE
from app.prompts import format_now
from app.recurrence import (
    INTERVAL,
    MONTHLY,
    WEEKLY,
    YEARLY,
    Recurrence,
    RecurrenceError,
    parse_date,
    parse_time,
    series_end,
)
from app.reminders import ReminderStore
from app.websearch import SearchError, WebSearch

logger = logging.getLogger(__name__)

# Ограничение на длину текста напоминания: модель иногда норовит записать
# в него целый абзац вместо сути.
MAX_REMINDER_TEXT = 300


@dataclass(frozen=True)
class ToolContext:
    """Кто именно попросил. Модель этих значений не видит и подделать не может."""

    user_id: int
    chat_id: int


RULE_FIELDS = {
    "kind": {
        "type": "string",
        "enum": ["daily", "weekly", "monthly", "yearly", "interval"],
        "description": "Единица шага: дни, недели, месяцы, годы или минуты.",
    },
    "every": {
        "type": "integer",
        "minimum": 1,
        "description": "Шаг в единицах kind. Через день = daily 2, раз в полгода = monthly 6.",
    },
    "at": {
        "type": "string",
        "description": "ЧЧ:ММ местного времени. Обязательно кроме interval. Если неизвестно, спроси.",
    },
    "start_date": {
        "type": "string",
        "description": "ГГГГ-ММ-ДД только при явно указанном начале календарной серии. Иначе пропусти.",
    },
    "weekdays": {
        "type": "array",
        "items": {"type": "integer", "minimum": 1, "maximum": 7},
        "description": "Только weekly. Пн=1, Вс=7. Будни [1,2,3,4,5].",
    },
    "day_of_month": {
        "type": "integer",
        "minimum": 1,
        "maximum": 31,
        "description": "Число для monthly или yearly, если названо.",
    },
    "month": {
        "type": "integer",
        "minimum": 1,
        "maximum": 12,
        "description": "Месяц только для yearly при заданной дате.",
    },
    "every_minutes": {
        "type": "integer",
        "minimum": 5,
        "maximum": 1440,
        "description": "Только interval. Каждые полчаса = 30.",
    },
    "duration_months": {
        "type": "integer",
        "minimum": 1,
        "description": "Срок в календарных месяцах от start_date или сегодня, вместо until.",
    },
    "duration_days": {
        "type": "integer",
        "minimum": 1,
        "description": "Срок в днях от start_date или сегодня, вместо until.",
    },
    "until": {
        "type": "string",
        "description": "Последняя разрешённая дата ГГГГ-ММ-ДД включительно.",
    },
    "count": {
        "type": "integer",
        "minimum": 1,
        "description": "Сколько всего отправить с этого момента, включая первую отправку.",
    },
}
TEXT_FIELD = {"type": "string", "description": "О чём напомнить, от лица пользователя"}


TOOL_SPECS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "create_reminder",
            "description": (
                "Поставить одноразовое напоминание на конкретный момент времени. "
                "Использовать, когда пользователь просит напомнить о будущем деле "
                "или говорит, что боится его забыть. "
                "НЕ использовать, если пользователь задаёт вопрос, просит что-то "
                "объяснить, рассказать или показать — это обычный разговор. "
                "НИКОГДА не вызывай этот инструмент несколько раз подряд, чтобы "
                "изобразить повторяющееся напоминание: для повторов есть "
                "create_recurring_reminder."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "when": {
                        "type": "string",
                        "description": (
                            "Момент срабатывания в формате ISO 8601 со смещением "
                            "часового пояса, например 2026-07-28T09:00:00+03:00. "
                            "Вычисляется от текущего времени из системного сообщения."
                        ),
                    },
                    "what": {
                        "type": "string",
                        "description": (
                            "О чём напомнить — коротко, от лица пользователя. "
                            "Например: «позвонить маме»."
                        ),
                    },
                },
                "required": ["when", "what"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_recurring_reminder",
            "description": "Создать одну серию регулярных напоминаний с любым календарным шагом или интервалом в минутах.",
            "parameters": {
                "type": "object",
                "properties": {**RULE_FIELDS, "what": TEXT_FIELD},
                "required": ["kind", "what"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_reminder",
            "description": "Изменить напоминание по номеру. Передавай только изменяемые поля. Для всей серии меняй at, для разового дату и время when. Сохраняет номер.",
            "parameters": {
                "type": "object",
                "properties": {
                    **RULE_FIELDS,
                    "what": TEXT_FIELD,
                    "reminder_id": {"type": "integer"},
                    "when": {
                        "type": "string",
                        "description": "Новая дата и время разового в ISO 8601.",
                    },
                    "clear_until": {"type": "boolean", "description": "Убрать конечную дату."},
                    "clear_count": {"type": "boolean", "description": "Убрать лимит отправок."},
                },
                "required": ["reminder_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            # Имя намеренно не «search» и не «search_web»: модели gpt-oss
            # обучены со встроенным браузером, где поиск идёт в два шага
            # (search, затем open с полями id и cursor). Похожее имя будило
            # этот заученный сценарий, и модель слала аргументы от чужого
            # инструмента вместо нашего query.
            "name": "lookup_current_info",
            "description": (
                "Найти актуальную информацию в интернете. Использовать всегда, "
                "когда ответ зависит от сегодняшнего дня или от данных, которых "
                "нет в твоих знаниях: погода, курсы валют, новости, цены, часы "
                "работы заведений, результаты событий. "
                "НЕ использовать для общих знаний, которые ты и так знаешь, — "
                "определения, объяснения, история, программирование. "
                "Инструмент сразу возвращает готовые выдержки из найденных "
                "страниц: открывать страницы отдельным вызовом не нужно и нельзя. "
                "Единственный аргумент — query. "
                "Если в выдержках нет нужного, НЕ повторяй похожий запрос по "
                "нескольку раз: либо задай принципиально другой запрос, либо "
                "ответь по тому, что нашлось, честно оговорив неполноту."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Поисковый запрос — так, как его набрал бы человек "
                            "в поисковике. Например: «погода Казань сегодня». "
                            "Не пиши вопрос целиком фразой из диалога."
                        ),
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_reminders",
            "description": (
                "Показать активные напоминания пользователя. Использовать, когда "
                "он спрашивает, что у него запланировано или о чём ему напомнят."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_reminder",
            "description": (
                "Отменить ранее созданное напоминание по его номеру. Для "
                "повторяющегося напоминания отменяет всю серию. Если номер "
                "неизвестен, сначала вызови list_reminders и уточни у пользователя, "
                "какое именно напоминание отменить."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reminder_id": {
                        "type": "integer",
                        "description": "Номер напоминания из списка",
                    },
                },
                "required": ["reminder_id"],
            },
        },
    },
]


class ToolBox:
    """Исполняет инструменты, о которых просит модель.

    Метод execute асинхронный, хотя работа с базой синхронная: сетевые навыки
    (поиск, а в будущем обращения к внешним API) обязаны быть асинхронными,
    иначе на время запроса встанет обработка всех остальных сообщений.
    """

    def __init__(self, store: ReminderStore, search: WebSearch) -> None:
        self._store = store
        self._search = search

    async def execute(self, name: str, arguments: dict, ctx: ToolContext) -> str:
        """Выполняет инструмент и возвращает текстовый результат для модели."""
        handler = {
            "create_reminder": self._create_reminder,
            "create_recurring_reminder": self._create_recurring_reminder,
            "lookup_current_info": self._search_web,
            "list_reminders": self._list_reminders,
            "edit_reminder": self._edit_reminder,
            "cancel_reminder": self._cancel_reminder,
        }.get(name)

        if handler is None:
            # Модель выдумала функцию, которой нет. Сообщаем ей об этом —
            # обычно после такого ответа она выкручивается сама.
            logger.warning("Модель запросила неизвестный инструмент: %s", name)
            return f"Ошибка: инструмента {name} не существует."

        try:
            return await handler(arguments, ctx)
        except Exception:
            logger.exception("Ошибка при выполнении инструмента %s", name)
            return "Ошибка: не удалось выполнить действие."

    # --- Отдельные инструменты ------------------------------------------------

    async def _search_web(self, args: dict, ctx: ToolContext) -> str:
        query = str(args.get("query", "")).strip()
        if not query:
            return "Ошибка: не указан поисковый запрос."

        try:
            results = await self._search.search(query)
        except SearchError as exc:
            return f"Ошибка: {exc}"

        if not results:
            return f"По запросу «{query}» ничего не нашлось. Попробуй переформулировать."

        # Отдаём модели пронумерованный список: заголовок, выдержка, адрес.
        # Модель сама выберет нужное и сформулирует ответ человеку.
        lines = [f"Результаты поиска по запросу «{query}»:"]
        for number, item in enumerate(results, start=1):
            lines.append(f"{number}. {item.title}\n   {item.snippet}\n   Источник: {item.url}")
        return "\n".join(lines)

    async def _create_reminder(self, args: dict, ctx: ToolContext) -> str:
        raw_when = str(args.get("when", "")).strip()
        what = str(args.get("what", "")).strip()

        if not what:
            return "Ошибка: не указано, о чём напомнить."
        what = what[:MAX_REMINDER_TEXT]

        fire_at = self._parse_when(raw_when)
        if fire_at is None:
            return (
                f"Ошибка: не удалось разобрать время {raw_when!r}. "
                f"Нужен формат ISO 8601, например 2026-07-28T09:00:00+03:00."
            )

        now = datetime.now(timezone.utc)
        if fire_at <= now:
            # Модель ошиблась с датой — сообщаем текущее время, чтобы ей было
            # от чего пересчитать, и она переспросила или исправилась.
            return (
                f"Ошибка: {fire_at.astimezone(TIMEZONE):%d.%m.%Y %H:%M} уже прошло. "
                f"Сейчас {format_now(datetime.now(TIMEZONE))}. "
                f"Уточни у пользователя, когда именно напомнить."
            )

        reminder = self._store.create(ctx.user_id, ctx.chat_id, what, fire_at)
        logger.info("Создано напоминание %s на %s", reminder.id, reminder.fire_at)
        return f"Напоминание #{reminder.id} создано: «{reminder.text}» на {reminder.local_time()}."

    async def _create_recurring_reminder(self, args: dict, ctx: ToolContext) -> str:
        what = str(args.get("what", "")).strip()
        if not what:
            return "Ошибка: не указано, о чём напоминать."
        what = what[:MAX_REMINDER_TEXT]

        try:
            now = datetime.now(timezone.utc)
            if not args.get("kind"):
                raise RecurrenceError("укажи тип повтора")
            rule = Recurrence.build(now=now, **{k: args[k] for k in RULE_FIELDS if k in args})
            first_fire = rule.next_after(now)
            if first_fire is None:
                return "Ошибка: в заданном периоде нет будущих отправок. Уточни даты."
        except (RecurrenceError, OverflowError) as exc:
            return f"Ошибка: {exc}."

        reminder = self._store.create(ctx.user_id, ctx.chat_id, what, first_fire, repeat=rule)
        logger.info("Создано повторяющееся напоминание %s: %s", reminder.id, rule.describe())
        return (
            f"Повторяющееся напоминание #{reminder.id} создано: «{reminder.text}», "
            f"{rule.describe()}. Первое сработает {reminder.local_time()}."
        )

    async def _edit_reminder(self, args, ctx):
        rid = args.get("reminder_id")
        if type(rid) is not int or rid <= 0:
            return "Ошибка: укажи номер из списка."
        old = self._store.active(rid, ctx.user_id)
        if not old:
            return "Ошибка: активное напоминание не найдено."
        text = args.get("what", old.text)
        if not isinstance(text, str) or not text.strip():
            return "Ошибка: нужен текст напоминания."
        now = datetime.now(timezone.utc)
        try:
            fire, rule = self._edited_schedule(old, args, now)
            if fire is None or fire <= now:
                return "Ошибка: в расписании нет будущих отправок. Уточни дату и время."
        except (RecurrenceError, OverflowError) as exc:
            return f"Ошибка: {exc}."
        updated = replace(old, text=text.strip()[:MAX_REMINDER_TEXT], fire_at=fire, repeat=rule)
        if updated == old:
            return "Изменений нет. " + old.schedule_description()
        self._store.update(updated)
        return f"Напоминание #{rid} изменено. «{updated.text}» — {updated.schedule_description()}."

    def _edited_schedule(self, old, args, now):
        rule = old.repeat
        changes = {k: args[k] for k in RULE_FIELDS if k in args}
        if "when" in args:
            if rule or changes:
                raise RecurrenceError("для серии используй start_date и at, без when")
            return self._parse_when(str(args["when"])), None
        local = old.fire_at.astimezone(TIMEZONE)
        if not rule and "kind" not in changes:
            if changes.keys() - {"at"}:
                raise RecurrenceError("укажи тип серии")
            if "at" in changes:
                local = datetime.combine(local.date(), parse_time(changes["at"]), TIMEZONE)
            return local.astimezone(timezone.utc), None

        kind = changes.get("kind", rule.kind if rule else None)
        same = rule and kind == rule.kind
        params = {"kind": kind}
        if "duration_days" in changes or "duration_months" in changes:
            base = (
                parse_date(changes["start_date"])
                if "start_date" in changes
                else now.astimezone(TIMEZONE).date()
            )
            end = series_end(
                base,
                changes.get("until"),
                changes.pop("duration_months", None),
                changes.pop("duration_days", None),
            )
            changes["until"] = end.isoformat()
        if rule:
            if rule.until and not args.get("clear_until"):
                params["until"] = rule.until.isoformat()
            if rule.remaining and not args.get("clear_count"):
                params["count"] = rule.remaining
        if kind != INTERVAL and (not rule or rule.kind != INTERVAL):
            params["at"] = f"{rule.hour:02d}:{rule.minute:02d}" if rule else local.strftime("%H:%M")
        if same:
            params["every"] = rule.every
            if kind == INTERVAL:
                params["every_minutes"] = rule.every_minutes
            if kind == WEEKLY:
                params["weekdays"] = [d + 1 for d in rule.weekdays]
            if kind in (MONTHLY, YEARLY):
                params["day_of_month"] = rule.day_of_month
            if kind == YEARLY and "start_date" not in changes:
                params["month"] = (rule.anchor or local.date()).month
            # При смене только времени или лимита сохраняем фазу серии.
            if (
                rule.anchor
                and changes.get("every", rule.every) == rule.every
                and "month" not in changes
            ):
                params["start_date"] = rule.anchor.isoformat()
        params.update(changes)
        new = Recurrence.build(now=now, **params)
        unchanged_cycle = (
            same
            and not ({"start_date", "month"} & changes.keys())
            and (new.every, new.weekdays, new.day_of_month, new.every_minutes)
            == (rule.every, rule.weekdays, rule.day_of_month, rule.every_minutes)
        )
        if unchanged_cycle:
            if new.until and local.date() > new.until:
                raise RecurrenceError("ближайшая отправка позже окончания серии")
            if kind == INTERVAL or "at" not in changes:
                return old.fire_at, new
            # Не возвращаем уже отправленное сегодня напоминание.
            now = max(
                now,
                datetime.combine(local.date(), datetime.min.time(), TIMEZONE).astimezone(
                    timezone.utc
                )
                - timedelta(microseconds=1),
            )
        return new.next_after(now), new

    async def _list_reminders(self, args: dict, ctx: ToolContext) -> str:
        reminders = self._store.list_pending(ctx.user_id)
        if not reminders:
            return "Активных напоминаний нет."

        lines = [f"#{r.id}: «{r.text}» — {r.schedule_description()}" for r in reminders]
        return "Активные напоминания:\n" + "\n".join(lines)

    async def _cancel_reminder(self, args: dict, ctx: ToolContext) -> str:
        raw_id = args.get("reminder_id")
        try:
            reminder_id = int(raw_id)
        except (TypeError, ValueError):
            return f"Ошибка: номер напоминания должен быть числом, а получено {raw_id!r}."

        cancelled = self._store.cancel(reminder_id, ctx.user_id)
        if cancelled is None:
            # Либо номера не существует, либо он чужой, либо напоминание уже
            # сработало. Для модели разница несущественна.
            return (
                f"Ошибка: активного напоминания #{reminder_id} нет. "
                f"Покажи пользователю список через list_reminders."
            )

        logger.info("Отменено напоминание %s", reminder_id)
        return f"Напоминание #{reminder_id} («{cancelled.text}») отменено."

    @staticmethod
    def _parse_when(raw: str) -> datetime | None:
        """Разбирает время из ответа модели.

        Модель обычно присылает ISO со смещением, но иногда забывает часовой
        пояс. В этом случае считаем, что время указано в поясе пользователя, —
        так интуитивно правильнее, чем принять его за UTC и ошибиться на часы.
        """
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError:
            return None

        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=TIMEZONE)
        return parsed.astimezone(timezone.utc)
