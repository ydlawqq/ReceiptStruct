import datetime
from types import SimpleNamespace

import pytest

from formatting import (
    format_receipt,
    format_receipts_list,
    parse_purchase_date,
    parse_receipt_callback_data,
    parse_total,
    receipt_callback_data,
)


class TestParseTotal:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("123.45", 123.45),
            ("1 234,56", 1234.56),
            ("1234.56", 1234.56),
            (12.5, 12.5),
            (None, 0.0),
            ("", 0.0),
            ("abc", 0.0),
        ],
    )
    def test_parse_total(self, raw, expected):
        assert parse_total(raw) == pytest.approx(expected)


class TestParsePurchaseDate:
    def test_date_and_time_iso(self):
        data = {"date": "2024-01-01", "time": "12:00"}
        assert parse_purchase_date(data) == datetime.datetime(2024, 1, 1, 12, 0)

    def test_date_only_dot_format(self):
        assert parse_purchase_date({"date": "01.02.2024"}) == datetime.datetime(2024, 2, 1)

    def test_missing_date(self):
        assert parse_purchase_date({"time": "12:00"}) is None
        assert parse_purchase_date({}) is None

    def test_unparseable(self):
        assert parse_purchase_date({"date": "неизвестно"}) is None


class TestFormatReceipt:
    def test_full_receipt(self):
        data = {
            "store_name": "Пятёрочка",
            "date": "2024-01-01",
            "time": "12:00",
            "total": "123,45",
            "line_items": [
                {"item_name": "Хлеб", "item_value": "30.00", "item_quantity": "1"},
                {"item_name": "Молоко", "item_value": "89.90", "item_quantity": "2"},
            ],
        }
        text = format_receipt(data)
        assert "01.01.2024 12:00" in text
        assert "Пятёрочка" in text
        assert "123.45" in text
        assert "Хлеб — 30.00 × 1" in text
        assert "Молоко — 89.90 × 2" in text

    def test_missing_fields_shown_as_unknown(self):
        text = format_receipt({})
        assert "не указано" in text
        assert "0" in text

    def test_escapes_html_in_store_name(self):
        text = format_receipt({"store_name": "<b>&Магазин"})
        assert "&lt;b&gt;&amp;Магазин" in text

    def test_item_without_quantity(self):
        text = format_receipt({"line_items": [{"item_name": "Хлеб", "item_value": "30.00"}]})
        assert "Хлеб — 30.00" in text
        assert "×" not in text


class TestFormatReceiptsList:
    @staticmethod
    def make_receipt(purchase_date, shop_name, total):
        return SimpleNamespace(
            purchase_date=purchase_date,
            time=datetime.datetime(2026, 12, 1, 10, 0),
            shop_name=shop_name,
            total=total,
        )

    def test_empty(self):
        assert "нет сохранённых покупок" in format_receipts_list([])

    def test_newest_first(self):
        receipts = [
            self.make_receipt(datetime.datetime(2024, 2, 1, 13, 0), "Пятёрочка", 200.0),
            self.make_receipt(datetime.datetime(2024, 1, 1, 12, 0), "Магнит", 100.0),
        ]
        text = format_receipts_list(receipts)
        assert "Ваши покупки (2)" in text
        assert text.index("Пятёрочка") < text.index("Магнит")

    def test_truncation_note(self):
        receipts = [
            self.make_receipt(datetime.datetime(2024, 1, i, 12, 0), f"Магазин {i}", 10.0)
            for i in range(1, 4)
        ]
        text = format_receipts_list(receipts, limit=2)
        assert "Показаны последние 2 из 3." in text
        assert "Магазин 1" in text
        assert "Магазин 3" not in text

    def test_falls_back_to_recognition_time(self):
        receipts = [self.make_receipt(None, "Магнит", 100.0)]
        text = format_receipts_list(receipts)
        assert "01.12.2026 10:00" in text


class TestReceiptCallbackData:
    def test_round_trip(self):
        assert parse_receipt_callback_data(receipt_callback_data(42)) == 42

    def test_invalid_id(self):
        assert parse_receipt_callback_data("receipt:abc") is None
