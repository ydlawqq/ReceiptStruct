# Анализ проекта DocStruct

> Автоматический разбор кодовой базы: архитектура, ключевые методы реализации,
> найденные проблемы и идеи развития. Актуально на коммит `2f63d68` (add gpu toolkit).

---

## 1. Что это

Сервис извлечения структурированных данных (JSON) из фотографий чеков на базе
мультимодальной модели **Qwen2-VL-2B-Instruct**, дообученной через **QLoRA**
(4-bit квантование + LoRA-адаптеры). Проект распадается на три независимых части:

| Часть | Каталог | Роль |
|---|---|---|
| Обучение | `training/` | SFT-дообучение, на выходе PEFT-адаптер в `adapters/qwen2vl-2b` |
| Инференс | `src/` | FastAPI-сервис `POST /extract`: изображение → JSON |
| Бот | `deployment/` | Telegram-бот (aiogram 3, webhook): фото чека → сводка → PostgreSQL |

Оркестрация — `docker-compose.yml` (db + inference + bot) с GPU-оверлеем
`docker-compose.gpu.yml`.

```
Обучение (QLoRA) ──> adapters/ ──> Инференс (FastAPI + asyncio-очередь)
                                        ▲
Telegram-бот (aiogram) ── HTTP ─────────┘
        │
        ▼
PostgreSQL (users / receipts)
```

---

## 2. Ключевые особенности и методы реализации

### 2.1 Инференс (`src/`)

**Загрузка модели — `src/model/inference/model.py` (`VLMModel`)**

- Класс-обёртка: базовая модель `Qwen2VLForConditionalGeneration` + `PeftModel.from_pretrained` поверх неё.
- Квантование через `BitsAndBytesConfig` (nf4 + double quant, compute dtype из YAML).
- **CPU-fallback**: если CUDA недоступна — квантование отключается, dtype форсируется в `float16` (bitsandbytes на CPU не работает).
- `AutoProcessor(..., max_pixels=768*24*24)` — ограничение разрешения входного изображения, снижает время генерации и память.
- Генерация под `@torch.inference_mode()`, `max_new_tokens=1024`, обрезка промпта по длине `input_ids`, декод без skip-спецтокенов.

**HTTP-слой — `src/model/api/endpoint.py`**

- Модель загружается в FastAPI `lifespan` — до этого `/health` отвечает `503 loading model`. Docker `HEALTHCHECK` и `depends_on: service_healthy` у бота завязаны на это.
- Путь к конфигу: флаг `--config` → env `CONFIG_PATH` → дефолт (`src/model/config.py`).

**Очередь инференса — `src/model/api/queue.py` (`InferenceQueue`)**

- Паттерн "один воркер": `asyncio.Queue` без maxsize → единственный воркер-таск
  исполняет `model.generate` через `asyncio.to_thread` (GPU-вызовы сериализуются,
  event loop не блокируется).
- Каждый запрос получает `asyncio.Future`, результат доставляется через `await future`;
  исключения пробрасываются в вызвавший код через `future.set_exception`.

**Конфигурация — `src/model/config.py` + `src/configs/qwen2_2b.yaml`**

- YAML → dataclasses (`ModelConfig`, `LoraConfig`, `DataConfig`, `TrainingConfig`, `QuantizationConfig`).
- Один конфиг обслуживает и обучение, и инференс.

**Промпт — `src/model/prompts.py`**

- Жёсткий шаблон JSON-структуры (`store_name`, `date`, `total`, `line_items[...]`),
  запрет Markdown/обрамления, "пустое поле, если значения нет".

### 2.2 Обучение (`training/`)

**Пайплайн — `training/train.py` (`create_trainer`)**

1. Датасет `mychen76/ds_receipts_v2_test` (HF, колонки `image`/`text`), сплит 90/10.
2. Очистка таргета `_target_change`: из JSON цели удаляются `tax`, `subtotal`, `ignore`, `tips`, из позиций — `item_key` (датасет хранит JSON дважды закодированным: `json.loads(json.loads(t))`).
3. Квантование 4-bit (nf4, double quant) → `prepare_model_for_kbit_training` → `get_peft_model` (LoRA r=16, alpha=32, dropout=0.05, target: q/k/v/o/gate/up_proj).
4. `use_cache=False`, gradient checkpointing, `enable_input_require_grads()` — стандартный QLoRA-набор.
5. `SFTConfig` с `dataset_kwargs={'skip_prepare_dataset': True}` и `remove_unused_columns=False` — подготовку данных берут на себя кастомные коллаторы.

**Кастомные коллаторы — `training/data/prepare_dataset.py`**

- `BaseQwenCollator._prepare_inputs`: chat-template + `process_vision_info` + пакетная токенизация с `padding=True`.
- `TrainQwenCollator`: строит `labels` с маскированием loss:
  - pad-токены → `-100`;
  - image-токены (`<|image_pad|>`) → `-100`;
  - вся префиксная часть до `<|im_start|>assistant\n` включительно → `-100`
    (модель учится только на ответе ассистента). Поиск маркера — скользящее
    сравнение 3 токенов, обрабатывается только первое вхождение (single-turn).
- `EvalQwenCollator`: без labels, с `add_generation_prompt=True` — для генерации.

**Метрика вместо loss — `training/utils.py` (`JSONTrainer`)**

- Наследник `transformers.Trainer` с полностью переопределённым `evaluation_loop`:
  на валидации модель **генерирует** ответы (не считает loss), метрика —
  `eval_json_valid_rate` = доля ответов, парсящихся `json.loads`.
- Отдельный `eval_data_collator` подается через `get_eval_dataloader`.
- Эта же метрика используется как `metric_for_best_model` и в `EarlyStoppingCallback(patience=1, threshold=0.1)`.
- Идея: для задачи "выдать JSON" валидность формата — более честный критерий, чем perplexity.

**Гиперпараметры — `training/experiments/hyperopt_search.py`**

- Optuna (TPE + MedianPruner), оптимизация `eval_json_valid_rate`,
  перебор lr / weight_decay / warmup / scheduler / lora_r / alpha-r / dropout.
- Оформлен как "ноутбук в .py" (`# %%` ячейки под VS Code/jupytext).
- ⚠️ Файл **обрывается на маркере `# ====CONTINUE====`** — заявленные ячейки
  (smoke-test, objective, таблица trials, графики) не написаны.

**Entry point — `training/main.py`**: `train --config ...` (console-script из pyproject), сохранение адаптера в `config.training.output_dir`.

### 2.3 Telegram-бот (`deployment/`)

**bot.py**

- aiogram 3.x **webhook-режим** на aiohttp (`SimpleRequestHandler` с
  `handle_in_background=True`): Telegram мгновенно получает HTTP 200, а тяжёлая
  обработка (инференс — десятки секунд на CPU) идёт в фоне — это предотвращает
  повторную доставку update и двойную обработку чека.
- Проверка подлинности обновлений через `secret_token` webhook.
- Хендлеры каскадом: `/start`, `/list`, `F.photo`, `F.document image/*`,
  `F.document` (отбой), `F.text` (отбой), catch-all.
- Паттерн "статусное сообщение": бот сразу отвечает "⏳ Распознаю...", а после
  завершения **редактирует** его (`status.edit_text`) — пользователь видит прогресс.
- Промежуточный temp-dir для скачивания изображения (`TemporaryDirectory`).
- Терпимость к деградации: ошибка сохранения в БД не теряет результат —
  сводка показывается с предупреждением "чек распознан, но не сохранён".

**Данные — `deployment/db/`**

- SQLAlchemy 2 async (`asyncpg`), `create_async_engine(pool_size=5, max_overflow=10)`.
- Репозитории `UserRepo` / `ReceiptRepo`; вставка пользователя идемпотентна —
  `INSERT ... ON CONFLICT (external_id) DO NOTHING`.
- Модели: `users(external_id unique, country, firs_call)`,
  `receipts(time, user_id FK CASCADE, purchase_date nullable, shop_name, total, products JSON)`.
- Схема создаётся `Base.metadata.create_all` при старте; для существующих БД —
  ручная SQL-миграция `deployment/migrations/001_add_purchase_date.sql`.
- `products: JSON` хранит полный сырой ответ модели — ничего не теряется.

**Парсинг и форматирование — `deployment/formatting.py`**

- `parse_total`: терпимый парсер сумм ("1 234,56" → 1234.56), ошибка → 0.0.
- `parse_purchase_date`: комбинации date+time и 8 форматов дат, ошибка → None.
- HTML-экранирование пользовательских строк (магазин, товары) — бот работает в
  `ParseMode.HTML`, защита от injection в Telegram-разметку.

**Конфигурация — `deployment/config.py`, `deployment/db/database.py`**

- `pydantic-settings` (`BaseSettings`), чтение `.env` из корня проекта,
  валидация обязательных полей с человекочитаемым сообщением об ошибке.

### 2.4 Инфраструктура

- **`Dockerfile` (инференс)**: `ARG TORCH_INDEX` — один образ собирается и под CPU
  (wheel-индекс pytorch/cpu), и под CUDA (`cu121`) через build-arg. Кэш HF вынесен
  в volume, адаптеры в bind-mount (можно заменить без пересборки).
  `HEALTHCHECK` с `start_period=300s` (модель грузится долго).
- **`docker-compose.yml`**: три сервиса, healthcheck-цепочка
  `db → inference (start_period=600s) → bot`; restart unless-stopped.
- **`docker-compose.gpu.yml`**: оверлей с `deploy.resources.reservations.devices`
  (nvidia-container-toolkit) — `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up`.
- Секреты — через `.env` (в `.gitignore`, не коммитится).

### 2.5 Тесты

- `pytest` с маркером `slow` (реальная загрузка модели) и быстрыми тестами.
- Хорошее покрытие чистой логики: конфиг, очистка таргета, коллаторы (моки
  процессора/токенизатора с реальными id Qwen-токенов), `JSONTrainer`
  (мок-модель, мок-dataloader), форматирование бота.
- `deployment/tests/conftest.py` добавляет каталог в `sys.path` — тесты бота
  импортируют модули по имени (`from formatting import ...`).

---

## 3. Что подправить (найденные проблемы)

### 3.1 Дефекты и хрупкие места

1. **`hyperopt_search.py` не дописан** — обрыв на `# ====CONTINUE====`, половина
   заявленного в docstring функционала отсутствует. Дописать или удалить, пока
   он не вводит в заблуждение.

2. **`POST /extract` падает 500 на невалидном JSON модели** (`endpoint.py`):
   `json.loads(result)` без try/except. Метрика `json_valid_rate` существует
   именно потому, что модель иногда выдаёт мусор — API должен отвечать
   `502/422` с телом ошибки (или вернуть сырой текст), а не 500.
   Заодно: `Image.open` может упасть на битом файле → нужен `400 bad image`;
   лог `logger.info('ПЗ')` — мусор, убрать.

3. **Очередь инференса без ограничений** (`queue.py`): `asyncio.Queue()` без
   `maxsize` и таймаутов. При наплыве запросов очередь растёт бесконечно,
   клиенты ждут вечно. Стоит: `maxsize`, ответ `503/429` при переполнении,
   таймаут ожидания в `submit`, отмена будущего при disconnect клиента.

4. **Бот-клиент создаёт новый `httpx.AsyncClient` на каждый запрос**
   (`client.py`) — нет переиспользования соединений. Один клиент на приложение
   (с connection pooling и общим таймаутом) проще и быстрее.

5. **`get_receipts_by_user_id` без LIMIT/ORDER BY** — грузит все чеки
   пользователя в память; ограничение `limit=20` применяется уже в Python
   (`format_receipts_list`). Перенести `ORDER BY time DESC LIMIT N` в SQL.

6. **Деньги во `float`** — `Receipt.total: Mapped[float]`. Для денежных сумм
   правильнее `Numeric(12, 2)`/Decimal; float накапливает ошибку и странно
   округляется при агрегациях.

7. **`deployment/` — не пакет**: абсолютные импорты (`from client import ...`,
   `from db.connector import ...`) работают только потому, что `conftest.py`
   и Dockerfile подкладывают каталог в `sys.path`. Из-за этого `deployment`
   не входит в setuptools-пакеты, нет точки входа `bot` в pyproject, есть риск
   коллизии имён (`config`, `client` — слишком общие). Сделать пакет с
   относительными импортами + console-script.

8. **Мёртвый код**: `sync_engine` в `db/connector.py` (и зависимость
   `psycopg2-binary` нужна только ему); неиспользуемые импорты в
   `models.py` (`update`, `Table`, `MetaData`, `Enum`, `CheckConstraint`, ...);
   training-импорты в `src/model/inference/model.py` (`get_peft_model`,
   `prepare_model_for_kbit_training`, `EarlyStoppingCallback`,
   `AutoModelForCausalLM`...) — инференс-контейнер тянет лишнее.

9. **Конфиг врёт про данные**: `data.train_path/val_path` из YAML
   не читаются — `prepare_datasets()` хардкодит имя HF-датасета и сплит.
   Также не используются `lora.enabled`, `training.optim` частично расходится
   с кодом. Правило: конфиг-параметр либо читается, либо удаляется из YAML.

10. **`_target_change` падает `KeyError`, если в сэмпле нет какого-то из
    удаляемых полей** (`del t['tax']` и т.д.). Заменить на
    `t.pop('tax', None)` — датасеты обновляются, поля появляются/исчезают.

11. **Опечатки и нейминг**: `firs_call` (→ `first_call`), лог "ПЗ",
    микс `evaluation_strategy` (поле конфига) vs `eval_strategy` (TRL).
    Переименование колонки БД потребует миграции — можно оставить синонимом,
    но в коде исправить.

12. **`TrainQwenCollator`: маскирование маркера assistant в питоновском цикле
    с `torch.all` по срезам на каждый токен** — медленно и находит только
    первое вхождение. Надёжнее: токенизировать промпт и ответ раздельно и
    маскировать по длине промпта (классический completion-only loss).

13. **`prepare_datasets` материализует весь датасет списком** в памяти
    (`converted_ds_train = [_make_messages(e) for e in ...]`) — при росте
    датасета обучение упрётся в RAM. Держать `Dataset` ленивым, а маппинг
    делать в коллаторе.

14. **Нет CI**: ни GitHub Actions, ни линтеров (`ruff`/`black`/`mypy`) в
    dev-зависимостях — отсюда и неиспользуемые импорты, и опечатки.

15. **`webhook_url` не снегоустойчив**: если Telegram временно недоступен при
    старте, `set_webhook` уронит приложение (restart спасёт, но лучше retry с
    backoff). Аналогично `run_models` при старте.

16. **Мелочи Docker**: `deployment/Dockerfile` копирует весь контекст
    (`COPY . .`) без `.dockerignore` — в образ могут попасть `.env`, тесты,
    мусор. Проверить, что `.env` не утекает в образ (сейчас `.gitignore` его
    скрывает только для git). Добавить `deployment/.dockerignore` с `.env`.

### 3.2 Безопасность (если деплоить наружу)

- `POST /extract` полностью открыт: без API-key, без rate limit. Любой, кто
  найдёт порт, будет бесплатно греть GPU. Минимум: `X-API-Key` middleware.
- `WEBHOOK_SECRET_TOKEN` опционален — без него webhook можно подделать
  (бот примет левый update). Сделать обязательным при `validate()`.
- `.env` с паролем БД лежит в корне и подкладывается обоим контейнерам —
  для продакшена лучше secrets/менеджер, но для pet-проекта приемлемо.

---

## 4. Как улучшить (по убыванию ценности)

### Качество распознавания

1. **Structured output / guided decoding** — главная точка роста. Заставить
   модель декодировать по JSON-схеме (outlines, xgrammar, lm-format-enforcer
   или `response_format` у vLLM) → `json_valid_rate` станет ровно 1.0, метрика
   в обучении сменится на содержательную (точность полей).
2. **Метрики полей, а не только валидность JSON**: сейчас обучение
   оптимизирует "ответ похож на JSON", но не "данные верные". Добавить
   в `evaluation_loop` field-level F1 по `line_items`, точность `total`
   (±1%), `date`. Это честный сигнал для early stopping и для hyperopt.
3. **Базовая модель**: Qwen2-VL-2B — нижняя планка. Qwen2.5-VL-3B/7B при той же
   схеме QLoRA обычно дают заметный прирост на чеках; 3B всё ещё влезает в
   8-12 GB VRAM в 4-bit.
4. **Датасет**: `mychen76/ds_receipts_v2_test` — англоязычные сгенерированные
   чеки, а промпт и реальное использование — русские чеки (кавычки "Итого",
   форматы дат 01.02.2024). Собрать/разметить 300–1000 реальных русских чеков
   (semi-auto: распознать базовой моделью → поправить руками) — самый
   дешёвый большой прирост качества.
5. **Вторая попытка при невалидном JSON**: если ответ не парсится —
   повторная генерация с уточнением в промпте (дешёвый +несколько % валидности
   до внедрения guided decoding).

### Надёжность и эксплуатация

6. **Alembic вместо `create_all` + ручных SQL-миграций**: автогенерация
   миграций по моделям, версияция, `upgrade head` при старте контейнера.
7. **CI (GitHub Actions)**: `ruff check`, `pytest` (быстрые), сборка обоих
   образов. Pre-commit с ruff+black решает половину раздела 3.1 автоматически.
8. **Ограничение очереди + rate limit + таймауты** (п. 3.1.3) и API-key
   на `/extract`.
9. **Наблюдаемость**: middleware с временем инференса, счётчик queue depth,
   `/metrics` в формате Prometheus; лог с id запроса (корреляция бот↔инференс).
10. **Lock-файлы зависимостей**: `uv lock`/`pip-tools` — сейчас `trl` плавает
    "latest", что для обучающего стека (совместимость transformers/peft/trl)
    означает внезапные поломки. Зафиксировать версионную тройку.

### Продукт (бот)

11. **Статистика трат**: `/stats` — сумма и топ магазинов за месяц; данные уже
    в БД, SQL-агрегации по `receipts` — это самый заметный пользовательский
    фич поверх того, что уже работает.
12. **Пагинация `/list`** inline-кнопками + просмотр деталей чека
    (позиции сохранены в `products`).
13. **Удаление/правка чека**: `/delete <id>`, inline-кнопка "удалить" —
    модель ошибается, пользователю нужен способ почистить.
14. **Хранить исходное фото**: MinIO/S3 + путь в `receipts` — даёт возможность
    переразпознавания при улучшении модели и разбор спорных кейсов.
15. **Кэш дедупликации**: SHA-256 изображения → если чек уже обрабатывался этим
    пользователем, вернуть сохранённый результат (экономия минуты GPU и защита
    от повторной отправки того же фото).

### Обучение

16. **Дописать Optuna-скрипт** (он уже спроектирован в docstring) и перенести
    победившие значения в YAML.
17. **Сохранение конфига запуска вместе с адаптером**: копировать YAML +
    git hash + метрики в `adapters/<run>/` — сейчас непонятно, каким конфигом
    получен лежащий адаптер (`training_args.bin` частично спасает, но не весь
    контекст).
18. **PEFT merge при выкатке**: `merge_and_unload()` на этапе сборки инференс-
    образа убирает overhead PeftModel на инференсе (без адда зависимостей peft
    в рантайм, если сохранить merged-чекпоинт в safetensors).

---

## 5. Резюме

Проект компактный (~2 250 строк Python), но архитектурно грамотный для своего
масштаба: честное разделение обучение/инференс/бот, сериализация GPU-доступа
через asyncio-очередь, healthcheck-цепочка в compose, webhook-бот с фоновой
обработкой, осмысленная кастомная метрика обучения (valid JSON rate) и хорошее
покрытие чистой логики тестами.

Главные векторы: (1) защитить и ограничить публичный `/extract`, (2) заменить
"валидность JSON" на guided decoding + field-метрики, (3) русскоязычный датасет
чеков, (4) гигиена — CI, линтер, Alembic, lock-файлы, дописать/удалить
hyperopt-скрипт. Из продуктового — статистика трат и управление списком чеков
в боте: данные для них уже собраны и лежат в PostgreSQL.
