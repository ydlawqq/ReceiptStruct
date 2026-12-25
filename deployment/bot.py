"""Telegram-бот DocStruct: распознавание чеков через сервис инференса.

Принимает фото чека, отправляет его на POST /extract (FastAPI),
сохраняет результат в PostgreSQL и показывает пользователю сводку:
дата покупки, магазин, сумма, список товаров.
"""

import json
import logging
import os
import tempfile

from aiohttp import web
from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, InlineKeyboardMarkup, Message
from aiogram.utils.keyboard import InlineKeyboardBuilder
from aiogram.webhook.aiohttp_server import SimpleRequestHandler, setup_application

from client import InferenceClient
from config import get_settings
from db.connector import engine, session
from db.models.models import run_models
from db.repos.receipt import ReceiptRepo
from db.repos.user import UserRepo
from formatting import (
    RECEIPT_CALLBACK_PREFIX,
    RECEIPTS_LIMIT,
    format_receipt,
    format_receipts_list,
    parse_purchase_date,
    parse_receipt_callback_data,
    parse_total,
    receipt_callback_data,
)

logger = logging.getLogger(__name__)

settings = get_settings()

model_url = os.getenv("MODEL_URL", "http://inference:8000")
client = InferenceClient(model_url)

router = Router()

WELCOME = (
    "Привет! Я умею распознавать чеки 🧾\n\n"
    "Пришли фотографию чека — я извлеку дату покупки, магазин, "
    "сумму и список товаров, и сохраню покупку.\n\n"
    "💡 Совет: отправляй чек файлом, а не фото — так Telegram не сожмёт "
    "изображение, и распознавание будет точнее.\n\n"
    "Команда /list покажет твои сохранённые покупки."
)

NOT_IMAGE = "Пришли, пожалуйста, изображение чека (jpg/png) файлом или фото."
ASK_IMAGE = "Я работаю только с фотографиями чеков 📷 Пришли изображение чека."
PROCESSING = "⏳ Распознаю чек, это займёт минуту..."
LIST_HINT = "Нажми на чек, чтобы посмотреть состав покупок."


def _external_id(update: Message | CallbackQuery) -> str:
    return str(update.from_user.id) if update.from_user else "anonymous"


def _extract_data(result: dict) -> dict:
    """Ответ инференса может прийти словарём или JSON-строкой в поле result."""
    raw = result.get("result", result)
    if isinstance(raw, str):
        return json.loads(raw)
    return raw


async def save_receipt(external_id: str, data: dict) -> bool:
    async with session() as db_session:
        user_repo = UserRepo(db_session)
        await user_repo.add_user_at_first_call(external_id=external_id, country="")
        db_user = await user_repo.get_user_by_external_id(external_id)

        if db_user is None:
            logger.error("Пользователь %s не найден в БД после вставки", external_id)
            return False

        receipt_repo = ReceiptRepo(db_session)
        await receipt_repo.add_receipt(
            user_id=db_user.id,
            purchase_date=parse_purchase_date(data),
            shop_name=data.get("store_name", ""),
            total=parse_total(data.get("total")),
            products=data,
        )
    return True


async def process_receipt(message: Message, media) -> None:
    status = await message.answer(PROCESSING)
    external_id = _external_id(message)

    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            image_path = os.path.join(tmp_dir, "receipt.jpg")
            await message.bot.download(media, destination=image_path)
            result = await client.generate(image=image_path)

        data = _extract_data(result)
        try:
            saved = await save_receipt(external_id, data)
        except Exception:
            logger.exception("Не удалось сохранить чек в БД")
            saved = False
    except Exception:
        logger.exception("Ошибка распознавания чека")
        await status.edit_text("❌ Не удалось распознать чек. Попробуй прислать изображение ещё раз.")
        return

    text = format_receipt(data)
    if not saved:
        text += "\n\n⚠️ Чек распознан, но не сохранён в базу — попробуй позже."
    await status.edit_text(text)


async def ensure_user(external_id: str) -> None:
    try:
        async with session() as db_session:
            await UserRepo(db_session).add_user_at_first_call(external_id=external_id, country="")
    except Exception:
        logger.exception("Не удалось сохранить пользователя в БД")


@router.message(CommandStart())
async def cmd_start(message: Message) -> None:
    await ensure_user(_external_id(message))
    await message.answer(WELCOME)


def _receipts_keyboard(receipts) -> InlineKeyboardMarkup:
    builder = InlineKeyboardBuilder()
    for receipt in receipts[:RECEIPTS_LIMIT]:
        when = receipt.purchase_date or receipt.time
        store = str(receipt.shop_name or "").strip() or "Чек"
        builder.button(
            text=f"📅 {when:%d.%m.%Y} · {store}"[:64],
            callback_data=receipt_callback_data(receipt.id),
        )
    builder.adjust(1)
    return builder.as_markup()


@router.message(Command("list"))
async def cmd_list(message: Message) -> None:
    external_id = _external_id(message)
    try:
        async with session() as db_session:
            user_repo = UserRepo(db_session)
            db_user = await user_repo.get_user_by_external_id(external_id)
            if db_user is None:
                await message.answer(
                    "У вас пока нет сохранённых покупок. Пришлите фото чека — я всё запишу!"
                )
                return
            receipts = await ReceiptRepo(db_session).get_receipts_by_user_id(db_user.id)
    except Exception:
        logger.exception("Не удалось получить список покупок")
        await message.answer("❌ Не удалось загрузить покупки. Попробуй позже.")
        return

    if not receipts:
        await message.answer(format_receipts_list(receipts))
        return

    text = f"{format_receipts_list(receipts)}\n\n{LIST_HINT}"
    await message.answer(text, reply_markup=_receipts_keyboard(receipts))


@router.callback_query(F.data.startswith(RECEIPT_CALLBACK_PREFIX))
async def on_receipt_selected(callback: CallbackQuery) -> None:
    external_id = _external_id(callback)
    receipt_id = parse_receipt_callback_data(callback.data)
    try:
        async with session() as db_session:
            db_user = await UserRepo(db_session).get_user_by_external_id(external_id)
            receipt = None
            if db_user is not None and receipt_id is not None:
                receipt = await ReceiptRepo(db_session).get_receipt_by_user_id(db_user.id, receipt_id)
    except Exception:
        logger.exception("Не удалось получить чек")
        await callback.answer("❌ Не удалось загрузить чек. Попробуй позже.", show_alert=True)
        return

    if receipt is None:
        await callback.answer("Чек не найден.", show_alert=True)
        return

    await callback.message.answer(format_receipt(receipt.products))
    await callback.answer()


@router.message(F.photo)
async def on_photo(message: Message) -> None:
    await process_receipt(message, message.photo[-1])


@router.message(F.document, F.document.mime_type.startswith("image/"))
async def on_image_document(message: Message) -> None:
    await process_receipt(message, message.document)


@router.message(F.document)
async def on_other_document(message: Message) -> None:
    await message.answer(NOT_IMAGE)


@router.message(F.text)
async def on_text(message: Message) -> None:
    await message.answer(ASK_IMAGE)


@router.message()
async def on_anything(message: Message) -> None:
    await message.answer(ASK_IMAGE)


async def on_startup(bot: Bot) -> None:
    try:
        await run_models(engine)
    except Exception:
        logger.exception("Не удалось создать таблицы в БД")

    await bot.set_webhook(
        settings.webhook_url,
        secret_token=settings.webhook_secret,
        allowed_updates=["message", "callback_query"],
    )
    logger.info("Webhook установлен: %s", settings.webhook_url)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    settings.validate()

    bot = Bot(
        token=settings.TELEGRAM_BOT_TOKEN,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )

    dp = Dispatcher()
    dp.include_router(router)
    dp.startup.register(on_startup)

    app = web.Application()
    # Отвечаем Telegram 200 сразу, обработка в фоне: инференс занимает
    # десятки секунд, иначе Telegram повторит update и чек обработается дважды.
    SimpleRequestHandler(
        dispatcher=dp,
        bot=bot,
        secret_token=settings.webhook_secret,
        handle_in_background=True,
    ).register(app, path=settings.WEBHOOK_PATH)
    setup_application(app, dp, bot=bot)

    logger.info("Запуск webhook-сервера на %s:%s%s", settings.WEBAPP_HOST, settings.WEBAPP_PORT, settings.WEBHOOK_PATH)
    web.run_app(app, host=settings.WEBAPP_HOST, port=settings.WEBAPP_PORT)


if __name__ == "__main__":
    main()
