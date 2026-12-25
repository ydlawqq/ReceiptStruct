-- Миграция: колонка purchase_date в таблице receipts.
-- create_all() не добавляет колонки в существующие таблицы, поэтому
-- один раз выполните этот скрипт на работающей БД:
--   docker compose exec db psql -U $DB_USER -d $DB_NAME -f - < deployment/migrations/001_add_purchase_date.sql
-- (или скопируйте SQL-файл в контейнер и выполните psql -f).

ALTER TABLE receipts ADD COLUMN IF NOT EXISTS purchase_date TIMESTAMP WITH TIME ZONE;
