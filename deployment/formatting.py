"""Форматирование результатов распознавания чеков для ответов бота."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any, Sequence

_PURCHASE_DATE_FORMATS = (
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d",
    "%d.%m.%Y %H:%M",
    "%d.%m.%Y %H:%M:%S",
    "%d.%m.%Y",
    "%d/%m/%Y %H:%M",
    "%d/%m/%Y",
)

_UNKNOWN = "не указано"

RECEIPTS_LIMIT = 20
RECEIPT_CALLBACK_PREFIX = "receipt:"


def parse_total(value: Any) -> float:
    """Приводит сумму из ответа модели ("1 234,56") к float."""
    if not value:
        return 0.0
    try:
        return float(str(value).replace(" ", "").replace(",", "."))
    except (ValueError, TypeError):
        return 0.0


def parse_purchase_date(data: dict[str, Any]) -> datetime | None:
    """Собирает дату покупки из полей date/time ответа модели."""
    raw_date = str(data.get("date") or "").strip()
    raw_time = str(data.get("time") or "").strip()
    if not raw_date:
        return None

    candidates = [raw_date]
    if raw_time:
        candidates.insert(0, f"{raw_date} {raw_time}")

    for candidate in candidates:
        for fmt in _PURCHASE_DATE_FORMATS:
            try:
                return datetime.strptime(candidate, fmt)
            except ValueError:
                continue
    return None


def _format_total(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def format_receipt(data: dict[str, Any]) -> str:
    """Человекочитаемая сводка по чеку: дата, магазин, сумма, товары."""
    store = str(data.get("store_name") or "").strip()
    total = parse_total(data.get("total"))
    purchase_date = parse_purchase_date(data)

    lines = [
        f"📅 <b>Дата покупки:</b> {purchase_date.strftime('%d.%m.%Y %H:%M') if purchase_date else _UNKNOWN}",
        f"🏪 <b>Магазин:</b> {html.escape(store) if store else _UNKNOWN}",
        f"💰 <b>Сумма:</b> {_format_total(total)}",
    ]

    items = data.get("line_items") or []
    if items:
        lines.append("")
        lines.append("📦 <b>Список товаров:</b>")
        for item in items:
            name = html.escape(str(item.get("item_name") or "").strip() or _UNKNOWN)
            price = str(item.get("item_value") or "").strip() or _UNKNOWN
            quantity = str(item.get("item_quantity") or "").strip()
            quantity_part = f" × {quantity}" if quantity else ""
            lines.append(f"  • {name} — {price}{quantity_part}")

    return "\n".join(lines)


def format_receipts_list(receipts: Sequence[Any], limit: int = RECEIPTS_LIMIT) -> str:
    """Список сохранённых чеков пользователя (новые сверху)."""
    if not receipts:
        return "У вас пока нет сохранённых покупок. Пришлите фото чека — я всё запишу!"

    shown = list(receipts)[:limit]
    lines = [f"🧾 <b>Ваши покупки ({len(receipts)}):</b>", ""]
    for receipt in shown:
        when = receipt.purchase_date or receipt.time
        store = str(receipt.shop_name or "").strip() or _UNKNOWN
        lines.append(
            f"📅 {when.strftime('%d.%m.%Y %H:%M')} | "
            f"🏪 {html.escape(store)} | "
            f"💰 {_format_total(float(receipt.total or 0.0))}"
        )

    if len(receipts) > limit:
        lines.append("")
        lines.append(f"Показаны последние {limit} из {len(receipts)}.")

    return "\n".join(lines)


def receipt_callback_data(receipt_id: int) -> str:
    return f"{RECEIPT_CALLBACK_PREFIX}{receipt_id}"


def parse_receipt_callback_data(data: str) -> int | None:
    try:
        return int(data.removeprefix(RECEIPT_CALLBACK_PREFIX))
    except ValueError:
        return None
