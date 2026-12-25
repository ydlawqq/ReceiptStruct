# DocStruct

Сервис извлечения структурированных данных из чеков и документов на базе мультимодальной модели **Qwen2-VL-2B-Instruct**, дообученной под задачу с помощью **LoRA (QLoRA)**.

Проект состоит из трёх независимых частей:

- **Обучение** — дообучение модели на датасете чеков, результат — PEFT-адаптер;
- **Инференс** — HTTP-сервис на FastAPI, который по изображению возвращает структурированный JSON;
- **Telegram-бот** — приём фото чеков, сводка по покупке (дата, магазин, сумма, товары) и сохранение чеков в PostgreSQL.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9.1-ee4c2c)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688)
![aiogram](https://img.shields.io/badge/aiogram-3.x-2CA5E0)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15-336791)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)

---

## Содержание

- [Возможности](#возможности)
- [Стек технологий](#стек-технологий)
- [Архитектура](#архитектура)
- [Структура проекта](#структура-проекта)
- [База данных](#база-данных)
- [Обучение (QLoRA)](#обучение-qlora)
- [Быстрый старт (Docker)](#быстрый-старт-docker)
- [Telegram-бот](#telegram-бот)
- [API](#api)
- [Конфигурация](#конфигурация)
- [Локальный запуск без Docker](#локальный-запуск-без-docker)
- [Тестирование](#тестирование)

---

## Возможности

- Извлечение данных из чеков: на вход — изображение, на выходе — JSON (позиции, суммы, итоги);
- LoRA-дообучение (QLoRA): 4-bit квантование + low-rank адаптеры, экономия памяти и времени;
- Инференс как отдельный сервис: FastAPI + асинхронная очередь, независимость от БД;
- Telegram-бот на aiogram: приём фото/файла чека прямо в мессенджере, сводка по покупке в ответе;
- **Сохранение распознанных чеков в PostgreSQL** с привязкой к пользователю;
- **Свой список покупок у каждого пользователя** — команда `/list` показывает только ваши чеки;
- Совместимость с CPU: автоматический fallback на `float16` при отсутствии CUDA;
- Готовая конфигурация Docker Compose: подъём всего стека одной командой (CPU/GPU).

---

## Стек

| Компонент     | Версия                              |
|---------------|-------------------------------------|
| Python        | 3.12                                |
| PyTorch       | 2.9.1                               |
| TorchVision   | 0.24.1                              |
| Transformers  | 5.3.0                               |
| PEFT          | 0.20.0                              |
| qwen-vl-utils | 0.0.14                              |
| TRL (SFTTrainer) | latest                          |
| FastAPI / Uvicorn | 0.110+ / 0.29+                  |
| aiogram       | 3.15+                               |
| PostgreSQL    | 15 (сервис `db`)                   |
| SQLAlchemy    | 2.x (async)                         |
| Модель        | `Qwen/Qwen2-VL-2B-Instruct`        |

---

## Архитектура

```
┌──────────────────────┐       ┌───────────────────────────────┐
│   Обучение (QLoRA)   │       │    Инференс (FastAPI)         │
│                      │       │                               │
│  dataset → trainer   │       │  POST /extract                │
│  → adapters/         │──────>│  └─> InferenceQueue ─> model  │
└──────────────────────┘       │  └─> JSON-ответ              │
                               └───────────────┬───────────────┘
                                               │
                                               ▼
                               ┌───────────────────────────────┐
                                │      Telegram-бот (aiogram)    │
                                │  фото чека в мессенджер        │
                               │  → POST /extract → результат   │
                               │  → сохранение в PostgreSQL     │
                               └───────────────┬───────────────┘
                                               │
                                               ▼
                               ┌───────────────────────────────┐
                               │    PostgreSQL (сервис db)      │
                               │  users / receipts             │
                               └───────────────────────────────┘
```

---

## Структура проекта

```
.
├── src/
│   ├── configs/
│   │   └── qwen2_2b.yaml          # конфиг модели (обучение + инференс)
│   ├── model/
│   │   ├── __init__.py            # экспорты конфигов и промпта
│   │   ├── config.py              # загрузка YAML-конфига
│   │   ├── prompts.py             # промпт извлечения
│   │   ├── inference/
│   │   │   ├── __init__.py        # экспорт VLMModel
│   │   │   └── model.py           # загрузка модели + генерация
│   │   └── api/
│   │       ├── __init__.py        # экспорт app, InferenceQueue, main
│   │       ├── endpoint.py        # FastAPI приложение (/extract, /health)
│   │       ├── queue.py           # асинхронная очередь инференса
│   │       └── serve.py           # CLI-запуск сервиса
│   ├── scripts/                   # вспомогательные скрипты
│   └── tests/                     # тесты
├── training/                      # обучение (не попадает в контейнер инференса)
│   ├── __init__.py                # экспорты JSONTrainer, коллаторов, конфигов
│   ├── main.py                    # entry point `train`
│   ├── train.py                   # SFTTrainer + QLoRA
│   ├── utils.py                   # JSONTrainer, метрики валидности JSON
│   └── data/
│       ├── __init__.py            # экспорт prepare_datasets, коллаторов
│       └── prepare_dataset.py     # подготовка датасета, коллаторы
├── adapters/
│   └── qwen2vl-2b/                # обученный PEFT-адаптер
├── deployment/                    # Telegram-бот (aiogram)
│   ├── bot.py                     # webhook-сервер и хендлеры + запись в БД
│   ├── formatting.py              # форматирование сводки и списка покупок
│   ├── config.py                  # настройки бота (токен, webhook) из .env
│   ├── client.py                  # HTTP-клиент к инференсу
│   ├── migrations/                # SQL-миграции для существующих БД
│   ├── db/                        # слой работы с PostgreSQL
│   │   ├── __init__.py            # экспорт engine, session, моделей
│   │   ├── connector.py           # движок и фабрика сессий SQLAlchemy
│   │   ├── database.py            # настройки подключения (из .env)
│   │   ├── models/
│   │   │   ├── __init__.py        # экспорт Base, User, Receipt
│   │   │   └── models.py          # SQLAlchemy-модели (users, receipts)
│   │   └── repos/
│   │       ├── __init__.py        # экспорт UserRepo, ReceiptRepo
│   │       ├── user.py            # репозиторий пользователей
│   │       └── receipt.py         # репозиторий чеков
│   ├── tests/                     # unit-тесты форматирования
│   ├── Dockerfile                 # сборка образа бота
│   └── requirements.txt           # зависимости aiogram + БД
├── Dockerfile                     # сборка образа инференса
├── docker-compose.yml             # сервисы: db + inference + bot
├── docker-compose.gpu.yml         # оверлей для NVIDIA GPU
└── pyproject.toml                 # метаданные и зависимости пакета
```

---

## База данных

Проект использует **PostgreSQL 15** для хранения пользователей и распознанных чеков.

### Модели

**`users`** — пользователи чата:

| Поле          | Тип      | Описание                                    |
|---------------|----------|---------------------------------------------|
| `id`          | int      | Первичный ключ (автоинкремент)              |
| `external_id` | str      | Telegram user ID пользователя               |
| `country`     | str      | Страна пользователя                         |
| `firs_call`   | datetime | Время первого обращения                     |

**`receipts`** — распознанные чеки:

| Поле        | Тип      | Описание                                    |
|-------------|----------|---------------------------------------------|
| `id`        | int      | Первичный ключ (автоинкремент)              |
| `time`      | datetime | Время распознавания                         |
| `user_id`   | int      | FK → `users.id` (CASCADE)                   |
| `purchase_date` | datetime | Дата покупки из чека (nullable)         |
| `shop_name` | str      | Название магазина                           |
| `total`     | float    | Сумма чека                                  |
| `products`  | JSON     | Полный JSON-ответ модели (позиции и пр.)    |

---

## Обучение (QLoRA)

### Пайплайн

1. **Датасет**: `mychen76/ds_receipts_v2_test` (HuggingFace) — колонки `image` и `text`.
   Код подготовки: `training/data/prepare_dataset.py`.
2. **Предобработка целевого поля**: из JSON удаляются поля `tax`, `subtotal`, `ignore`, `tips`, а из позиций — `item_key`.
3. **Разбиение**: 90% train / 10% val.
4. **Квантование**: 4-bit `BitsAndBytes` (nf4 + double quant) — режим QLoRA.
5. **LoRA**: адаптеры на `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`.
6. **Маскирование промпта**: токены пользовательской части исключаются из loss — модель обучается только на ответе ассистента.
7. **Early stopping**: `patience=1`, `threshold=0.1`.
8. **Результат**: PEFT-адаптер сохраняется в `adapters/qwen2vl-2b` и используется инференсом.

---

### Запуск

```bash
train --config src/configs/qwen2_2b.yaml
```

### Ключевые параметры конфига

| Секция        | Параметр           | Значение по умолчанию               | Описание                              |
|---------------|--------------------|-------------------------------------|---------------------------------------|
| `model`       | `name`             | `Qwen/Qwen2-VL-2B-Instruct`         | Базовая модель                       |
| `model`       | `adapters_dir`     | `adapters/qwen2vl-2b`               | Каталог сохранения/чтения адаптера   |
| `quantization`| `load_in_4bit`     | `true`                              | 4-bit квантование (только NVIDIA GPU)|
| `lora`        | `r` / `alpha`      | `16` / `32`                         | Ранг и масштаб LoRA                  |
| `lora`        | `target_modules`   | `[q,k,v,o,gate,up_proj]`            | Целевые слои                          |
| `training`    | `num_train_epochs` | `3`                                 | Число эпох                            |
| `training`    | `learning_rate`    | `2e-5`                              | Скорость обучения                     |
| `training`    | `output_dir`       | `adapters/qwen2vl-2b`               | Каталог адаптера                      |

> **Примечание.** Обучение на CPU не предусмотрено.

---

## Быстрый старт (Docker)

### Требования

- для GPU-режима: NVIDIA драйвер + nvidia-container-toolkit;
- файл `.env` в корне проекта:

```env
DB_HOST=localhost
DB_USER=ydlawq
DB_PASS=ydlawq
DB_PORT=5432
DB_NAME=mydb

MODEL_PORT=8000

# Telegram-бот (заполните перед запуском)
TELEGRAM_BOT_TOKEN=
WEBHOOK_BASE_URL=
WEBHOOK_PATH=/tg/webhook
WEBHOOK_SECRET_TOKEN=
WEBAPP_PORT=8002

MODEL_URL=http://inference:8000
```

## Запуск окружения

```bash
cd /home/ydlawq/DocStruct
docker compose up -d --build
```

- `db` — PostgreSQL на `localhost:5432`;
- `inference` — на `http://localhost:8000`;
- `bot` — webhook-сервер бота на `localhost:8002` (принимает обновления Telegram).


### Проверка

```bash
# статус контейнеров — должны быть Up
docker compose ps

# health — отвечает {"status":"ok"} только после полной загрузки модели
curl localhost:8000/health

# логи загрузки модели
docker compose logs -f inference
```

Ожидаемые строки в логах:

```
INFO:src.model.inference.model:Загрузка модели Qwen/Qwen2-VL-2B-Instruct...
INFO:src.model.inference.model:Загрузка адаптеров PEFT из /app/adapters/qwen2vl-2b...
INFO:src.model.inference.model:Модель полностью загружена и готова к генерации
```
---

## Telegram-бот

Telegram-бот на aiogram 3.x заменил веб-интерфейс: чек присылается фото или файлом прямо в мессенджер, бот распознаёт его, сохраняет в PostgreSQL и возвращает сводку: дата покупки, магазин, сумма, список товаров. Бот открыт для всех, у каждого пользователя — свой список покупок.

### Как это работает

1. Пользователь отправляет боту фото или файл-изображение чека.
2. Бот (`deployment/bot.py`) скачивает изображение во временный файл.
3. `deployment/client.py` отправляет его на `POST /extract` сервиса инференса (`MODEL_URL`).
4. FastAPI обрабатывает изображение через очередь и возвращает JSON.
5. Бот форматирует результат (`deployment/formatting.py`), **сохраняет чек в PostgreSQL** (пользователь + чек + дата покупки) и показывает сводку.
6. Обработка запускается в фоне — Telegram сразу получает HTTP 200, поэтому долгий инференс не приводит к повторной обработке чека.

### Команды

| Команда   | Действие                                                     |
|-----------|--------------------------------------------------------------|
| `/start`  | Приветствие и подсказка                                      |
| `/list`   | Список сохранённых покупок пользователя (новые сверху, до 20) |
| фото/файл | Распознать чек и сохранить                                   |

### Ключевые файлы

| Файл                          | Назначение                                              |
|-------------------------------|---------------------------------------------------------|
| `deployment/bot.py`           | Webhook-сервер aiogram, хендлеры + запись в БД          |
| `deployment/formatting.py`    | Форматирование сводки и списка покупок                  |
| `deployment/config.py`        | Настройки бота (токен, webhook) из `.env`               |
| `deployment/client.py`        | HTTP-клиент к инференсу (таймаут 600 с)                 |
| `deployment/db/`              | Слой работы с PostgreSQL (модели, репозитории)          |
| `deployment/migrations/`      | SQL-миграции для существующих БД                        |
| `deployment/Dockerfile`       | Сборка образа бота                                      |
| `deployment/requirements.txt` | Зависимости: aiogram, aiohttp, httpx, sqlalchemy, asyncpg |

### Переменные окружения бота

| Переменная                           | По умолчанию            | Описание                                                           |
|--------------------------------------|-------------------------|--------------------------------------------------------------------|
| `TELEGRAM_BOT_TOKEN`                 | —                       | Токен бота от @BotFather                                           |
| `WEBHOOK_BASE_URL`                   | —                       | Публичный HTTPS-адрес для webhook (например `https://example.com`) |
| `WEBHOOK_PATH`                       | `/tg/webhook`           | Путь webhook-роута                                                 |
| `WEBHOOK_SECRET_TOKEN`               | пусто                   | Secret-токен для проверки запросов Telegram                        |
| `WEBAPP_PORT`                        | `8002`                  | Хост-порт webhook-сервера бота                                     |
| `MODEL_URL`                          | `http://inference:8000` | Базовый URL сервиса инференса                                      |
| `DB_HOST`                            | `db`                    | Хост PostgreSQL (внутри docker-сети)                               |
| `DB_USER`/`DB_PASS`/`DB_NAME`/`DB_PORT` | из `.env`            | Параметры БД                                                       |

### Настройка webhook

Telegram присылает обновления только по HTTPS. Варианты:

1. **Свой домен + reverse proxy** (nginx/Caddy) — проксируйте `WEBHOOK_PATH` на `localhost:$WEBAPP_PORT`;
2. **Caddy в docker-compose** — автоматический Let's Encrypt;
3. **Туннель для разработки** — `cloudflared tunnel --url http://localhost:8002`, полученный адрес в `WEBHOOK_BASE_URL`.

Существующую БД нужно один раз дополнить колонкой `purchase_date`:

```bash
docker compose exec -T db psql -U $DB_USER -d $DB_NAME \
  < deployment/migrations/001_add_purchase_date.sql
```

### Использование

1. Заполни `TELEGRAM_BOT_TOKEN` и `WEBHOOK_BASE_URL` в `.env`.
2. Убедись, что инференс готов: `curl localhost:8000/health` → `{"status":"ok"}`.
3. `docker compose up -d --build` — бот установит webhook при старте.
4. Пришли чек фото или файлом — на CPU генерация занимает десятки секунд.
5. `/list` — список твоих сохранённых покупок.

---

## API

### `GET /health`

Проверка готовности сервиса. Отвечает `200` только после загрузки модели.

```bash
curl localhost:8000/health
```

```json
{"status":"ok"}
```

### `POST /extract`

Принимает изображение чека (multipart/form-data) и возвращает распознанный JSON.

```bash
curl -X POST localhost:8000/extract \
  -F "file=@/путь/к/чеку.jpg" \
  -o result.json -w "HTTP %{http_code}\n"
```

Ответ — JSON с извлечёнными данными (состав полей зависит от датасета обучения):

```json
{
  "result": {
    "store_name": "Магазин",
    "store_addr": "ул. Ленина, 1",
    "telephone": "+7...",
    "date": "2024-01-01",
    "time": "12:00",
    "total": "123.45",
    "line_items": [
      {"item_name": "Хлеб", "item_value": "30.00", "item_quantity": "1"}
    ]
  }
}
```

---

## Конфигурация

Инференс управляется YAML-конфигом `src/configs/qwen2_2b.yaml` и переменными окружения:

| Переменная     | По умолчанию                     | Описание                                          |
|----------------|----------------------------------|---------------------------------------------------|
| `CONFIG_PATH`  | `src/configs/qwen2_2b.yaml`      | Путь к YAML-конфигу модели                       |
| `ADAPTERS_DIR` | из конфига (`adapters/qwen2vl-2b`) | Абсолютный путь к PEFT-адаптерам (важно в контейнере) |
| `HF_HOME`      | `~/.cache/huggingface`           | Кэш базовой модели HuggingFace                   |

Приоритет пути к конфигу:

1. явный флаг `--config`;
2. переменная `CONFIG_PATH`;
3. значение по умолчанию `src/configs/qwen2_2b.yaml`.

---

## Тестирование

Проект покрыт unit-тестами на `pytest`.

### Запуск тестов

```bash
# все быстрые тесты (без загрузки модели)
pytest

# только медленные тесты (загрузка модели + адаптеры)
pytest -m slow

# конкретный файл
pytest src/tests/config_test.py
```

### Тестовые файлы

| Файл                       | Что покрывает                                                  |
|----------------------------|-----------------------------------------------------------------|
| `src/tests/config_test.py` | Загрузка YAML-конфига, корректность значений (модель, LoRA, квантование, обучение) |
| `src/tests/dataset_utils_test.py` | Обработка датасета: `_target_change` (удаление `tax`, `subtotal`, `item_key`), `_make_messages` (структура сообщений для модели) |
| `src/tests/collators_test.py`    | Коллаторы обучения и оценки: маскирование pad/image-токенов, `add_generation_prompt` |
| `src/tests/utils_test.py`        | `JSONTrainer`: метрика `json_valid_rate`, `evaluation_loop`, `get_eval_dataloader` |
| `src/tests/model_test.py`        | (slow) Генерация модели: валидность и структура JSON-ответа |

### Маркеры

- `default` (без маркера) — быстрые тесты, не требуют GPU и загрузки модели;
- `slow` — интеграционный тест: загружает реальную модель `Qwen2-VL-2B-Instruct` с адаптерами. Требует GPU и наличия `adapters/qwen2vl-2b`.
