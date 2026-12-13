# Checklist безопасного запуска

Порядок для Linux или macOS. Команды выполняются из каталога проекта. Не включайте реальные отклики, пока `dry_run` не проработал без ошибок.

## 1. Подготовка

- [ ] Python 3.11+:

```bash
python3 --version
```

- [ ] Виртуальное окружение:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

- [ ] Для тестов дополнительно:

```bash
python3 -m pip install -r requirements-dev.txt
```

- [ ] CloakBrowser:

```bash
python3 -m cloakbrowser install
```

- [ ] Проверка браузера без HH.ru:

```bash
python3 -m scripts.browser_smoke --backend cloakbrowser --no-headless --profile-dir .browser-smoke-profile
```

Ожидаемые строки: `status=200`, `title=Example Domain`.

- [ ] Если macOS блокирует Chromium, откройте `Chromium.app` из `~/.cloakbrowser` через правый клик → **Open**. Не отключайте Gatekeeper глобально.
- [ ] Для резервного Playwright:

```bash
python3 -m playwright install chromium
```

`BROWSER_BACKEND` переключается вручную, автоматического fallback нет.

## 2. LLM: OpenCode Go

- [ ] Получите API-ключ в OpenCode Console → Personal API keys. Выберите workspace с активной подпиской Go.
- [ ] Если в Console есть регион, для LongCat-моделей выберите **Global**.
- [ ] В `.env`:

```ini
LLM_PROVIDER=openai_compatible
LLM_MODEL="deepseek-v4.1-flash"
OPENAI_COMPATIBLE_BASE_URL="https://opencode.ai/inference/go/openai/v1"
OPENAI_COMPATIBLE_API_KEY=ваш_ключ
OPENAI_COMPATIBLE_JSON_MODE=true
OPENAI_COMPATIBLE_REASONING_EFFORT=low
LLM_TIMEOUT_SECONDS=120
LLM_MAX_OUTPUT_TOKENS=4000
LLM_MAX_REQUESTS_PER_DAY=2000
CAPTCHA_MODEL="deepseek-v4.1-flash"
CAPTCHA_SWITCH_TO_ENGLISH=true
```

- [ ] Ключ хранится только в `.env`; не вставляйте его в Git, issue или сообщения.

## 3. Telegram

- [ ] Откройте официальный `@BotFather`.
- [ ] Выполните `/newbot`.
- [ ] Сохраните токен приватно.
- [ ] Получите свой числовой Telegram user ID.
- [ ] Откройте созданного бота и нажмите **Start**.
- [ ] В `.env`:

```ini
TG_BOT_TOKEN=токен_из_BotFather
TG_USER_ID=ваш_telegram_id
```

## 4. Локальная конфигурация

- [ ] Создайте файлы из шаблонов:

```bash
cp .env.example .env
cp profile.example.yaml profile.yaml
```

- [ ] Для первого запуска оставьте:

```ini
APP_MODE=dry_run
ENABLE_REAL_APPLY=false
AUTO_APPLY_ENABLED=false
BROWSER_BACKEND=cloakbrowser
BROWSER_HEADLESS=false
BROWSER_PROFILE_DIR=.browser-profile
```

- [ ] Заполните `profile.yaml`:

  - `candidate.name`;
  - хотя бы один `candidate.desired_positions`;
  - `candidate.experience_summary`;
  - `hh.resume_name` точно как на HH.ru;
  - хотя бы один `hh.search_queries`;
  - остальные поля — только правдивыми данными.

- [ ] Проверьте, что личные файлы не попадут в Git:

```bash
git check-ignore .env profile.yaml .browser-profile agent.db cookies.json legend/legend_full.json
```

## 5. Проверка без реальных откликов

- [ ] Конфигурация:

```bash
python3 main.py --check-config
```

- [ ] Один запрос к LLM:

```bash
python3 main.py --check-llm
```

В логе должны быть ожидаемые `provider`, `model`, `success=true`; ключ печататься не должен.

- [ ] Синтаксис и тесты:

```bash
python3 -m compileall .
pytest -q
```

## 6. Первый dry-run

- [ ] Запуск:

```bash
python3 main.py
```

- [ ] В открытом браузере войдите в HH.ru вручную, затем нажмите Enter в терминале.
- [ ] В Telegram выполните `/status` — режим должен быть `dry_run`.
- [ ] Дождитесь превью вакансии: кнопки «Откликнуться» быть не должно.
- [ ] Проверьте `/stats`, `/pause`, `/resume`.
- [ ] Остановите приложение через `Ctrl+C`.

## 7. Переход к реальным откликам

### `approval`

```ini
APP_MODE=approval
ENABLE_REAL_APPLY=true
AUTO_APPLY_ENABLED=false
```

Каждая подходящая вакансия приходит в Telegram с кнопкой «Откликнуться». Подтверждение одноразовое, истекает через 30 минут и принимается только от вашего Telegram ID.

### `auto`

```ini
APP_MODE=auto
ENABLE_REAL_APPLY=true
AUTO_APPLY_ENABLED=true
```

Бот сам откликается на подходящие вакансии, **включая AI/LLM**, если не включена ручная работа. По умолчанию `manual_review_disabled=True`, то есть AI/LLM откликаются автоматически.

- [ ] Если AI/LLM должны приходить на ручной отклик, включите в Telegram-меню:

```text
🧑‍💻 Ручная работа: вкл
```

Тогда AI/LLM-вакансии уходят в `pending_approval`, а не в автоотклик. Формы с файлами и тестовыми заданиями всегда остаются ручными.

- [ ] Проверьте дневной лимит и рабочее окно:

```ini
MAX_APPLICATIONS_PER_DAY=120
AUTO_APPLY_START_HOUR=8
AUTO_APPLY_END_HOUR=22
AUTO_APPLY_TIMEZONE=Europe/Moscow
```

- [ ] После изменения `.env` пересоздайте Docker-контейнер, а не просто перезапускайте:

```bash
docker compose up -d --force-recreate
```

## 8. Docker

- [ ] Сборка и запуск:

```bash
docker compose build
docker compose up -d
docker logs -f hh-ai-agent
```

- [ ] Проверьте, что контейнер `Up`, в логах есть `search_cycle_started`, а в Telegram отвечает `/status`.
- [ ] При изменении `.py`, который примонтирован в `docker-compose.yml`, достаточно `docker compose restart`.
- [ ] При изменении `.env`, `docker-compose.yml` или добавлении нового `.py` в volumes нужен `docker compose up -d --force-recreate`.
- [ ] Новый `.py` сначала добавьте в `volumes:`, иначе контейнер продолжит работать со старым кодом из образа.

## 9. Бэкап и безопасность

- [ ] Бэкап SQLite:

```bash
mkdir -p backups
sqlite3 agent.db ".backup 'backups/agent-backup.db'"
sqlite3 backups/agent-backup.db "PRAGMA integrity_check;"
```

Результат: `ok`.

- [ ] Не коммитьте `.env`, `profile.yaml`, `legend/`, `agent.db*`, `cookies.json`, `.browser-profile*`, `*.log`.
- [ ] Храните ключи только в `.env`.
- [ ] Не запускайте бота от `root`.
- [ ] Перед экспериментами с базой: `cp agent.db "agent.db.backup-$(date +%Y%m%d%H%M)"`.

## 10. Если что-то пошло не так

- [ ] `/pause` в Telegram.
- [ ] Смотрите `agent.log`, не публикуя его целиком.
- [ ] Проверьте `/pending` и `/stats`.
- [ ] Если статус `applying`, сначала вручную проверьте HH.ru; не запускайте повторный отклик автоматически.
- [ ] Для нового входа остановите приложение и сохраните старый профиль:

```bash
mv .browser-profile .browser-profile.backup
```

- [ ] Запустите снова с `BROWSER_HEADLESS=false` и войдите в HH.ru.
