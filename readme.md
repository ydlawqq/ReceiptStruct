# DocStruct

Сервис извлечения структурированных данных из чеков и документов на базе мультимодальной модели **Qwen2-VL-2B-Instruct**, дообученной под задачу с помощью **LoRA (QLoRA)**.

Проект состоит из трёх независимых частей:

- **Обучение** — дообучение модели на датасете чеков, результат — PEFT-адаптер;
- **Инференс** — HTTP-сервис на FastAPI, который по изображению возвращает структурированный JSON;
- **Telegram-бот** — приём фото чеков и сводка по покупке (дата, магазин, сумма, товары), история покупок у каждого пользователя.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9.1-ee4c2c)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688)
![aiogram](https://img.shields.io/badge/aiogram-3.x-2CA5E0)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)

---

## Содержание

- [Возможности](#возможности)
- [Стек технологий](#стек-технологий)
- [Архитектура](#архитектура)
- [Структура проекта](#структура-проекта)
- [Обучение (QLoRA)](#обучение-qlora)
- [Быстрый старт (Docker)](#быстрый-старт-docker)
- [Telegram-бот](#telegram-бот)
- [Конфигурация](#конфигурация)
- [Тестирование](#тестирование)

---

## Возможности

- Извлечение данных из чеков: на вход — изображение, на выходе — JSON (позиции, суммы, итоги);
- LoRA-дообучение (QLoRA): 4-bit квантование + low-rank адаптеры, экономия памяти и времени;
- Инференс как отдельный сервис: FastAPI + асинхронная очередь;
- Telegram-бот на aiogram: приём фото/файла чека прямо в мессенджере, сводка по покупке в ответе;
- **История покупок у каждого пользователя** — команда `/list` показывает сохранённые чеки, по нажатию на чек — состав покупок;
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
│   ├── bot.py                     # webhook-сервер и хендлеры
│   ├── formatting.py              # форматирование сводки и списка покупок
│   ├── config.py                  # настройки бота (токен, webhook) из .env
│   ├── client.py                  # HTTP-клиент к инференсу
│   ├── tests/                     # unit-тесты форматирования
│   ├── Dockerfile                 # сборка образа бота
│   └── requirements.txt           # зависимости бота
├── Dockerfile                     # сборка образа инференса
├── docker-compose.yml             # оркестрация сервисов
├── docker-compose.gpu.yml         # оверлей для NVIDIA GPU
└── pyproject.toml                 # метаданные и зависимости пакета
```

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

Бот на aiogram 3.x: чек присылается фото или файлом прямо в мессенджер, бот распознаёт его через сервис инференса и возвращает сводку — дата покупки, магазин, сумма, список товаров. У каждого пользователя своя история покупок.

### Команды

| Команда   | Действие |
|-----------|----------|
| `/start`  | Приветствие и подсказка |
| `/list`   | История покупок (новые сверху, до 20); по нажатию на чек — состав покупок |
| фото/файл | Распознать чек и сохранить |

### Запуск

1. Заполнить `TELEGRAM_BOT_TOKEN` и `WEBHOOK_BASE_URL` в `.env`.
2. Убедиться, что инференс готов: `curl localhost:8000/health` → `{"status":"ok"}`.
3. `docker compose up -d --build` — бот установит webhook при старте.

Telegram присылает обновления только по HTTPS, поэтому для `WEBHOOK_BASE_URL` нужен публичный адрес: свой домен с reverse proxy (nginx/Caddy) или туннель для разработки — `cloudflared tunnel --url http://localhost:8002`. На CPU генерация занимает десятки секунд.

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
