import os
import logging
import tempfile
import json
from dataclasses import dataclass, field
from typing import Dict, Optional, List

import requests
from dotenv import load_dotenv
from openai import OpenAI

from telegram import (
    Update,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    CallbackQueryHandler,
    ContextTypes,
    filters,
)

# ============================
# ЛОГИРОВАНИЕ И .env
# ============================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
OPENAI_TRANSCRIBE_MODEL = os.getenv("OPENAI_TRANSCRIBE_MODEL", "whisper-1")

TG_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

CONFLUENCE_BASE_URL = os.getenv("CONFLUENCE_BASE_URL")
CONFLUENCE_EMAIL = os.getenv("CONFLUENCE_EMAIL")
CONFLUENCE_API_TOKEN = os.getenv("CONFLUENCE_API_TOKEN")
CONFLUENCE_SPACE_ID = os.getenv("CONFLUENCE_SPACE_ID")
CONFLUENCE_PARENT_PAGE_ID = os.getenv("CONFLUENCE_PARENT_PAGE_ID")

client = OpenAI(api_key=OPENAI_API_KEY)

# ============================
# СУЩНОСТЬ СЕССИИ
# ============================


@dataclass
class SessionState:
    scenario: Optional[str] = None  # "new" или "existing"
    step: int = 0

    # Общий контекст
    raw_context: List[str] = field(default_factory=list)

    # Сценарий B — отдельные контексты
    design_context: List[str] = field(default_factory=list)
    tz_context: List[str] = field(default_factory=list)
    code_context: List[str] = field(default_factory=list)
    extra_context: List[str] = field(default_factory=list)

    # Целевой функционал
    target_functionality: Optional[str] = None

    # Поля требований
    goal: Optional[str] = None
    scope: Optional[str] = None
    business_rules: Optional[str] = None
    kpi: Optional[str] = None
    assumptions: Optional[str] = None
    additional_notes: Optional[str] = None

    # Интервью
    pending_fields: List[str] = field(default_factory=list)
    current_field_index: int = 0

    # Результаты
    summary_text: Optional[str] = None
    artifacts: Dict[str, str] = field(default_factory=dict)


SESSIONS: Dict[int, SessionState] = {}


def get_session(chat_id: int) -> SessionState:
    if chat_id not in SESSIONS:
        SESSIONS[chat_id] = SessionState()
    return SESSIONS[chat_id]


# ============================
# ВСПОМОГАТЕЛЬНЫЕ: OpenAI
# ============================

def call_openai_json(prompt: str) -> dict:
    """
    Вызываем OpenAI и жёстко просим JSON + русский язык в значениях.
    """
    logger.info("Calling OpenAI with prompt length=%d", len(prompt))
    completion = client.chat.completions.create(
        model=OPENAI_MODEL,
        response_format={"type": "json_object"},  # строго JSON
        messages=[
            {
                "role": "system",
                "content": (
                    "Ты — старший бизнес/системный аналитик. "
                    "Всегда отвечай в формате валидного JSON. "
                    "Все ключи в JSON должны быть на английском языке, "
                    "а все текстовые значения — на русском языке."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    content = completion.choices[0].message.content
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        logger.exception("Failed to parse JSON from model (json_object mode). Content: %s", content)
        data = {"raw": content}
    return data


def llm_fill_requirements_from_context(session: SessionState):
    """
    На основе raw_context и target_functionality пытаемся автоматически
    заполнить goal/scope/business_rules/kpi/assumptions/additional_notes.
    """
    ctx = "\n".join(session.raw_context)
    prompt = f"""
You are an AI Business Analyst.

Based on the following materials and the target functionality, infer as much as you can.
If some field cannot be inferred, set it to null.

Target functionality:
{session.target_functionality or ""}

Materials:
{ctx}

Return STRICT JSON with keys:
- goal (string or null)
- scope (string or null)
- business_rules (string or null)
- kpi (string or null)
- assumptions (string or null)
- additional_notes (string or null)
"""
    data = call_openai_json(prompt)

    session.goal = session.goal or data.get("goal")
    session.scope = session.scope or data.get("scope")
    session.business_rules = session.business_rules or data.get("business_rules")
    session.kpi = session.kpi or data.get("kpi")
    session.assumptions = session.assumptions or data.get("assumptions")
    session.additional_notes = session.additional_notes or data.get("additional_notes")


def llm_summarize_materials(session: SessionState) -> str:
    """
    Для сценария B: саммари текущей системы по design/tz/code/extra.
    """
    prompt = f"""
You are a senior business analyst.

Summarize the current system based on the following materials.
Return STRICT JSON with key "short_summary" with a concise Russian summary (5–10 предложений).

Design materials:
{os.linesep.join(session.design_context)}

Specifications / TZ:
{os.linesep.join(session.tz_context)}

Code-related materials:
{os.linesep.join(session.code_context)}

Additional materials:
{os.linesep.join(session.extra_context)}
"""
    data = call_openai_json(prompt)
    summary = data.get("short_summary") or data.get("raw") or ""
    return summary


def llm_summarize_raw_context(session: SessionState) -> str:
    """
    Для сценария A: саммари по всем загруженным материалам (raw_context).
    """
    ctx = "\n".join(session.raw_context)
    prompt = f"""
Ты — старший бизнес-аналитик.
Сделай краткое резюме задачи на основе материалов ниже.

Материалы:
{ctx}

Верни строгий JSON:
{{ "short_summary": "<5–10 предложений по-русски>" }}
"""
    data = call_openai_json(prompt)
    return data.get("short_summary") or data.get("raw") or ""


def llm_generate_artifacts(session: SessionState) -> Dict[str, str]:
    """
    Генерация BRD + Use Case + User Stories + mermaid + leading indicators.
    """
    prompt = f"""
You are a senior business/system analyst.

Create a full set of analytical artifacts in Russian for the following functionality.

Scenario: {session.scenario}
Target functionality: {session.target_functionality}

Goal:
{session.goal}

Scope:
{session.scope}

Business rules:
{session.business_rules}

KPI:
{session.kpi}

Assumptions and dependencies:
{session.assumptions}

Additional notes:
{session.additional_notes}

Return STRICT JSON with keys:
- brd_html: string. Business Requirements Document in simple HTML (h2/h3, p, ul/li).
- use_case: string. Detailed textual Use Case.
- user_stories: string. Set of user stories in format "Как <роль>, я хочу..., чтобы...".
- mermaid_process: string. Mermaid-код для диаграммы процесса (flowchart). 
  Должен использовать актуальный синтаксис Mermaid v10, формат:

  flowchart TD
      A[Начало] --> B[Шаг 1]
      B --> C[Шаг 2]
      C --> D[Конец]
- mermaid_usecase: string. Mermaid flowchart-style use case diagram.
  Диаграмма ДОЛЖНА использовать современный синтаксис Mermaid v10+, НЕЛЬЗЯ использовать 'usecaseDiagram'.
  Используй ТОЛЬКО формат flowchart TD, чтобы показать акторов и use case’ы. Пример:

  flowchart TD
      actor_user[Клиент]
      actor_psych[Психолог]
      UC1[Регистрация]
      UC2[Создание анкеты]

      actor_user --> UC1
      actor_psych --> UC2
- leading_indicators: string. Description of leading indicators (ранние индикаторы успеха).
"""
    data = call_openai_json(prompt)
    return {
        "brd_html": data.get("brd_html", ""),
        "use_case": data.get("use_case", ""),
        "user_stories": data.get("user_stories", ""),
        "mermaid_process": data.get("mermaid_process", ""),
        "mermaid_usecase": data.get("mermaid_usecase", ""),
        "leading_indicators": data.get("leading_indicators", ""),
    }


def transcribe_audio(file_path: str) -> str:
    """
    Транскрипция аудио/voice через OpenAI Whisper.
    """
    if not OPENAI_TRANSCRIBE_MODEL:
        return ""

    with open(file_path, "rb") as f:
        try:
            result = client.audio.transcriptions.create(
                model=OPENAI_TRANSCRIBE_MODEL,
                file=f,
                language="ru",
            )
            text = getattr(result, "text", None) or ""
            return text
        except Exception as e:
            logger.exception("Transcription failed: %s", e)
            return ""


# ============================
# ВСПОМОГАТЕЛЬНЫЕ: Confluence
# ============================

def create_confluence_page(title: str, html_body: str) -> Optional[str]:
    """
    Создаёт страницу в Confluence через space.id (для /rest/api/content).
    """
    if not (CONFLUENCE_BASE_URL and CONFLUENCE_SPACE_ID and CONFLUENCE_EMAIL and CONFLUENCE_API_TOKEN):
        logger.warning("Confluence env vars not fully set (need BASE_URL, SPACE_ID, EMAIL, API_TOKEN).")
        return None

    url = f"{CONFLUENCE_BASE_URL}/rest/api/content"
    headers = {"Content-Type": "application/json"}

    body = {
        "type": "page",
        "title": title,
        "space": {           # 👈 ВАЖНО: объект space, а не spaceId
            "id": CONFLUENCE_SPACE_ID
        },
        "body": {
            "storage": {
                "value": html_body,
                "representation": "storage",
            }
        },
    }

    if CONFLUENCE_PARENT_PAGE_ID:
        body["ancestors"] = [{"id": CONFLUENCE_PARENT_PAGE_ID}]

    resp = requests.post(
        url,
        headers=headers,
        auth=(CONFLUENCE_EMAIL, CONFLUENCE_API_TOKEN),
        data=json.dumps(body),
    )

    if resp.status_code not in (200, 201):
        logger.error("Failed to create Confluence page: %s %s", resp.status_code, resp.text)
        return None

    page = resp.json()
    page_id = page.get("id")
    logger.info("Confluence page created: id=%s", page_id)
    return page_id



def upload_confluence_attachment(page_id: str, file_path: str, file_name: str) -> bool:
    """
    Загружает вложение на страницу Confluence.
    Требует X-Atlassian-Token: no-check, иначе 403 XSRF.
    """
    if not (CONFLUENCE_BASE_URL and CONFLUENCE_EMAIL and CONFLUENCE_API_TOKEN):
        logger.warning("Confluence env vars not fully set, skipping attachment upload")
        return False

    url = f"{CONFLUENCE_BASE_URL}/rest/api/content/{page_id}/child/attachment"

    headers = {
        "X-Atlassian-Token": "no-check",  
    }

    with open(file_path, "rb") as f:
        files = {
            "file": (file_name, f, "image/png"),
        }
        params = {"minorEdit": "true"}

        resp = requests.post(
            url,
            headers=headers,
            params=params,
            files=files,
            auth=(CONFLUENCE_EMAIL, CONFLUENCE_API_TOKEN),
        )

    if resp.status_code not in (200, 201):
        logger.error("Failed to upload attachment: %s %s", resp.status_code, resp.text)
        return False

    logger.info("Attachment uploaded to Confluence page %s", page_id)
    return True



# ============================
# ВСПОМОГАТЕЛЬНЫЕ: Mermaid (заглушка)
# ============================

def render_mermaid_to_png(mermaid_code: str, diagram_name: str) -> Optional[str]:
    """
    Рендерит Mermaid в PNG через mermaid-cli (mmdc).
    Требования:
      - установлен Node.js
      - npm install -g @mermaid-js/mermaid-cli
      - бинарь mmdc доступен в PATH
    Возвращает путь к PNG или None, если не получилось.
    """
    import subprocess
    import tempfile

    try:
        tmpdir = tempfile.gettempdir()
        mmd_path = os.path.join(tmpdir, f"{diagram_name}.mmd")
        png_path = os.path.join(tmpdir, f"{diagram_name}.png")

        # пишем mermaid-код во временный .mmd
        with open(mmd_path, "w", encoding="utf-8") as f:
            f.write(mermaid_code)

        # вызываем mmdc
        cmd = ["mmdc", "-i", mmd_path, "-o", png_path, "-b", "transparent"]
        logger.info("Rendering mermaid via: %s", " ".join(cmd))
        subprocess.run(cmd, check=True)

        if os.path.exists(png_path):
            logger.info("Mermaid rendered to %s", png_path)
            return png_path
        else:
            logger.warning("Mermaid PNG was not created at %s", png_path)
            return None

    except Exception as e:
        logger.exception("Mermaid render failed: %s", e)
        return None



# ============================
# TELEGRAM: утилита для сбора контекста
# ============================

async def append_message_to_context_list(
    message: Message,
    context_list: List[str],
    download_dir: str,
):
    """
    Сохраняем текст / файлы / аудио в context_list.
    Транскрипцию делаем ТОЛЬКО для audio/voice.
    """
    if message.text:
        context_list.append(f"TEXT: {message.text}")

    file_path = None
    need_transcribe = False

    # Документы (PDF, docx и т.п.) — сохраняем путь, БЕЗ транскрипции
    if message.document:
        file = await message.document.get_file()
        file_path = os.path.join(download_dir, message.document.file_name or "doc.bin")
        await file.download_to_drive(file_path)
        context_list.append(f"FILE: {file_path}")

    # Картинки — сохраняем путь, БЕЗ транскрипции
    elif message.photo:
        photo = message.photo[-1]
        file = await photo.get_file()
        file_path = os.path.join(download_dir, f"photo_{photo.file_unique_id}.jpg")
        await file.download_to_drive(file_path)
        context_list.append(f"PHOTO: {file_path}")

    # Аудио — скачиваем и отмечаем, что нужно транскрибировать
    elif message.audio:
        file = await message.audio.get_file()
        file_path = os.path.join(download_dir, message.audio.file_name or "audio.m4a")
        await file.download_to_drive(file_path)
        need_transcribe = True

    # Голосовые — тоже транскрибируем
    elif message.voice:
        file = await message.voice.get_file()
        file_path = os.path.join(download_dir, f"voice_{message.voice.file_unique_id}.ogg")
        await file.download_to_drive(file_path)
        need_transcribe = True

    # Транскрипция только если это реально audio/voice
    if need_transcribe and file_path:
        transcript = transcribe_audio(file_path)
        if transcript:
            context_list.append(f"AUDIO_TRANSCRIPT: {transcript}")



def is_done_keyword(text: Optional[str]) -> bool:
    if not text:
        return False
    t = text.strip().lower()
    return t in ("готово", "нет", "далее", "дальше")


# ============================
# TELEGRAM HANDLERS
# ============================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    SESSIONS[chat_id] = SessionState()  # сброс

    keyboard = [
        [
            InlineKeyboardButton("🆕 Новый продукт / проект", callback_data="scenario_new"),
            InlineKeyboardButton("♻️ Доработка существующего решения", callback_data="scenario_existing"),
        ]
    ]
    reply_markup = InlineKeyboardMarkup(keyboard)

    await update.message.reply_text(
        "Привет! Я AI Business Analyst.\n"
        "Выберите, с чем работаем:",
        reply_markup=reply_markup,
    )


async def scenario_choice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    chat_id = query.message.chat.id
    session = get_session(chat_id)

    if query.data == "scenario_new":
        session.scenario = "new"
        session.step = 1
        await query.message.reply_text(
            "Сценарий 🆕 Новый продукт / проект.\n\n"
            "Шаг 1. Сначала соберём все материалы по задаче.\n"
            "Отправьте текст, файлы, скрины, аудио.\n"
            "Когда закончите — напишите «готово», если материалов нет — «нет»."
        )
    elif query.data == "scenario_existing":
        session.scenario = "existing"
        session.step = 10
        await query.message.reply_text(
            "Сценарий ♻️ Доработка существующего решения.\n\n"
            "Шаг 10. Отправьте дизайн проекта (PDF, скрины, схемы, Figma и т.п.).\n"
            "Когда закончите — напишите «далее» или «нет»."
        )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message = update.effective_message
    chat_id = update.effective_chat.id
    session = get_session(chat_id)

    if not session.scenario:
        await message.reply_text("Нажмите /start, чтобы начать.")
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        if session.scenario == "new":
            await handle_scenario_new(update, context, session, tmpdir)
        elif session.scenario == "existing":
            await handle_scenario_existing(update, context, session, tmpdir)
        else:
            await message.reply_text("Неизвестный сценарий. Нажмите /start для перезапуска.")


# ============================
# СЦЕНАРИЙ A: Новый продукт / проект
# ============================

async def handle_scenario_new(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    session: SessionState,
    tmpdir: str,
):
    message = update.effective_message

    # Шаг 1 — сбор материалов
    if session.step == 1:
        if is_done_keyword(message.text):
            # Делаем саммари по raw_context
            summary = llm_summarize_raw_context(session)
            session.summary_text = summary

            await message.reply_text(
                "Вот как я сейчас вижу задачу (укороченно):\n\n" + summary
            )

            session.step = 2
            await message.reply_text(
                "Шаг 2. Определи конкретный функционал, для которого пишем требования.\n\n"
            )
        else:
            await append_message_to_context_list(message, session.raw_context, tmpdir)
            await message.reply_text("Принял в контекст. Когда всё пришлёте — напишите «готово» или «нет».")
        return

    # Шаг 2 — пользователь пишет функционал
    if session.step == 2:
        if not message.text:
            await message.reply_text("Пожалуйста, опиши функционал текстом.")
            return

        session.target_functionality = message.text.strip()

        # Перед интервью пытаемся автодостать поля из контекста
        llm_fill_requirements_from_context(session)

        # Подготовка списка полей для интервью (только пустые)
        fields_order = ["goal", "scope", "business_rules", "kpi", "assumptions", "additional_notes"]
        session.pending_fields = [
            f for f in fields_order if getattr(session, f) is None or getattr(session, f) == ""
        ]
        session.current_field_index = 0

        if not session.pending_fields:
            await send_summary_and_generate(update, context, session)
            return

        session.step = 15
        await message.reply_text("Теперь проведу короткое интервью по требованиям к этому функционалу.")
        await ask_next_interview_question(update, context, session)
        return

    # Шаг 15+ — интервью
    if session.step == 15:
        await handle_interview_step(update, context, session, tmpdir)
        return

    await message.reply_text("Что-то пошло не так в сценарии A. Попробуйте /start для перезапуска.")


# ============================
# СЦЕНАРИЙ B: Доработка существующего решения
# ============================

async def handle_scenario_existing(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    session: SessionState,
    tmpdir: str,
):
    message = update.effective_message

    # Шаг 10 — дизайн
    if session.step == 10:
        if is_done_keyword(message.text):
            session.step = 11
            await message.reply_text(
                "Шаг 11. Отправьте ТЗ, регламенты, описания процессов, ссылки на Notion/Confluence.\n"
                "Когда закончите — напишите «далее» или «нет»."
            )
        else:
            await append_message_to_context_list(message, session.design_context, tmpdir)
            await append_message_to_context_list(message, session.raw_context, tmpdir)
            await message.reply_text("Принял материалы по дизайну. Напишите «далее», когда будете готовы.")
        return

    # Шаг 11 — ТЗ
    if session.step == 11:
        if is_done_keyword(message.text):
            session.step = 12
            await message.reply_text(
                "Шаг 12. Отправьте ссылки на репозиторий, архивы, файлы кода, фрагменты.\n"
                "Когда закончите — напишите «далее» или «нет»."
            )
        else:
            await append_message_to_context_list(message, session.tz_context, tmpdir)
            await append_message_to_context_list(message, session.raw_context, tmpdir)
            await message.reply_text("Принял ТЗ/регламенты. Напишите «далее», когда закончите.")
        return

    # Шаг 12 — код
    if session.step == 12:
        if is_done_keyword(message.text):
            session.step = 13
            await message.reply_text(
                "Шаг 13. Отправьте дополнительные материалы: презентации, переписки, письма, заметки.\n"
                "Когда закончите — напишите «готово» или «нет»."
            )
        else:
            await append_message_to_context_list(message, session.code_context, tmpdir)
            await append_message_to_context_list(message, session.raw_context, tmpdir)
            await message.reply_text("Принял материалы по коду. Напишите «далее», когда будете готовы.")
        return

    # Шаг 13 — доп. материалы + саммари системы
    if session.step == 13:
        if is_done_keyword(message.text):
            summary = llm_summarize_materials(session)
            session.summary_text = summary
            session.raw_context.append(f"SYSTEM_SUMMARY: {summary}")

            await message.reply_text("Вот как я вижу текущую систему (укороченно):\n\n" + summary)
            session.step = 14
            await message.reply_text(
                "Шаг 14. Теперь определи, какой функционал хочешь ДОБАВИТЬ или изменить в этом проекте.\n\n"
                "Например: «добавить онлайн-оплату», «улучшить поиск», «сделать личный кабинет»."
            )
        else:
            await append_message_to_context_list(message, session.extra_context, tmpdir)
            await append_message_to_context_list(message, session.raw_context, tmpdir)
            await message.reply_text("Принял дополнительные материалы. Напишите «готово» или «нет», когда всё отправите.")
        return

    # Шаг 14 — выбор функционала
    if session.step == 14:
        if not message.text:
            await message.reply_text("Пожалуйста, опиши функционал текстом.")
            return

        session.target_functionality = message.text.strip()

        llm_fill_requirements_from_context(session)

        fields_order = ["goal", "scope", "business_rules", "kpi", "assumptions", "additional_notes"]
        session.pending_fields = [
            f for f in fields_order if getattr(session, f) is None or getattr(session, f) == ""
        ]
        session.current_field_index = 0

        if not session.pending_fields:
            await send_summary_and_generate(update, context, session)
            return

        session.step = 15
        await message.reply_text("Теперь проведу короткое интервью по требованиям к этому функционалу.")
        await ask_next_interview_question(update, context, session)
        return

    # Шаг 15+ — интервью
    if session.step == 15:
        await handle_interview_step(update, context, session, tmpdir)
        return

    await message.reply_text("Что-то пошло не так в сценарии B. Попробуйте /start для перезапуска.")


# ============================
# ОБЩЕЕ ИНТЕРВЬЮ (goal/scope/...)
# ============================

def field_prompt(field_name: str) -> str:
    if field_name == "goal":
        return "Опиши, пожалуйста, ЦЕЛЬ этого функционала. Что считаем успехом?"
    if field_name == "scope":
        return (
            "Опиши SCOPE: что ВХОДИТ в рамки этого функционала, а что НЕ ВХОДИТ.\n"
            "Можно в свободной форме, но чётко раздели IN и OUT."
        )
    if field_name == "business_rules":
        return "Опиши основные БИЗНЕС-ПРАВИЛА и ограничения для этого функционала."
    if field_name == "kpi":
        return "Какие KPI успеха проекта/функционала ты хочешь видеть? Дай 2–5 измеримых метрик."
    if field_name == "assumptions":
        return "Какие ВАЖНЫЕ ПРЕДПОЛОЖЕНИЯ и ЗАВИСИМОСТИ есть? От чего зависит успех?"
    if field_name == "additional_notes":
        return "Есть ли дополнительные заметки, риски, идеи, которые важно учитывать?"
    return "Дай, пожалуйста, дополнительную информацию по этому полю."


async def ask_next_interview_question(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    session: SessionState,
):
    chat_id = update.effective_chat.id
    if session.current_field_index >= len(session.pending_fields):
        await send_summary_and_generate(update, context, session)
        return

    field_name = session.pending_fields[session.current_field_index]
    prompt = field_prompt(field_name)
    await context.bot.send_message(chat_id=chat_id, text=prompt)


async def handle_interview_step(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    session: SessionState,
    tmpdir: str,
):
    """
    Интервью-поле: поддержка текста + voice/audio.
    """
    message = update.effective_message

    if session.current_field_index >= len(session.pending_fields):
        await send_summary_and_generate(update, context, session)
        return

    field_name = session.pending_fields[session.current_field_index]
    value = ""

    # 1) Текст
    if message.text:
        value = message.text.strip()

    # 2) Голос / аудио
    elif message.voice or message.audio:
        if message.voice:
            tg_file = await message.voice.get_file()
            file_path = os.path.join(tmpdir, f"voice_{message.voice.file_unique_id}.ogg")
        else:
            tg_file = await message.audio.get_file()
            file_path = os.path.join(tmpdir, message.audio.file_name or "audio.m4a")

        await tg_file.download_to_drive(file_path)
        transcript = transcribe_audio(file_path)
        if transcript:
            value = transcript.strip()
            session.raw_context.append(f"AUDIO_INTERVIEW_{field_name}: {transcript}")

    # 3) Фоллбек
    if not value:
        value = "(ответ не текстом, см. материалы чата)"

    setattr(session, field_name, value)

    session.current_field_index += 1

    if session.current_field_index >= len(session.pending_fields):
        await send_summary_and_generate(update, context, session)
    else:
        await ask_next_interview_question(update, context, session)


# ============================
# РЕЗЮМЕ + ГЕНЕРАЦИЯ АРТЕФАКТОВ
# ============================

async def send_summary_and_generate(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    session: SessionState,
):
    chat_id = update.effective_chat.id

    summary_lines = [
        f"Сценарий: {session.scenario}",
        f"Функционал: {session.target_functionality}",
        f"Цель: {session.goal}",
        f"SCOPE: {session.scope}",
        f"Бизнес-правила: {session.business_rules}",
        f"KPI: {session.kpi}",
        f"Предположения: {session.assumptions}",
        f"Доп. заметки: {session.additional_notes}",
    ]
    short_summary = "Супер, вот обобщённые требования (укороченно):\n\n" + "\n".join(summary_lines)
    session.summary_text = short_summary

    await context.bot.send_message(chat_id=chat_id, text=short_summary)

    await context.bot.send_message(
        chat_id=chat_id,
        text="Требований достаточно. Генерирую BRD, артефакты и страницу в Confluence…",
    )

    artifacts = llm_generate_artifacts(session)
    session.artifacts = artifacts

    brd_html = artifacts.get("brd_html", "")
    use_case = artifacts.get("use_case", "")
    user_stories = artifacts.get("user_stories", "")
    leading_indicators = artifacts.get("leading_indicators", "")
    mermaid_process = artifacts.get("mermaid_process", "")
    mermaid_usecase = artifacts.get("mermaid_usecase", "")

    full_html = f"""
<h1>AI Business Analyst — Требования</h1>

<h2>Функционал</h2>
<p>{session.target_functionality}</p>

<h2>Краткое резюме</h2>
<p>{session.summary_text.replace(os.linesep, "<br/>")}</p>

<h2>BRD</h2>
{brd_html}

<h2>Use Case</h2>
<pre>
{use_case}
</pre>

<h2>User Stories</h2>
<pre>
{user_stories}
</pre>

<h2>Лидирующие индикаторы</h2>
<pre>
{leading_indicators}
</pre>

<h2>Диаграмма процесса</h2>
<ac:image><ri:attachment ri:filename="process_diagram.png" /></ac:image>

<h2>Use Case диаграмма</h2>
<ac:image><ri:attachment ri:filename="usecase_diagram.png" /></ac:image>
"""



    process_png = None
    usecase_png = None

    if mermaid_process:
        process_png = render_mermaid_to_png(mermaid_process, "process_diagram")
    if mermaid_usecase:
        usecase_png = render_mermaid_to_png(mermaid_usecase, "usecase_diagram")

    page_id = create_confluence_page(
        title=f"BRD — {session.target_functionality}",
        html_body=full_html,
    )

    if page_id and (process_png or usecase_png):
        if process_png and os.path.exists(process_png):
            upload_confluence_attachment(page_id, process_png, "process_diagram.png")
        if usecase_png and os.path.exists(usecase_png):
            upload_confluence_attachment(page_id, usecase_png, "usecase_diagram.png")

    if page_id:
        confluence_link = f"{CONFLUENCE_BASE_URL}/pages/{page_id}"
        await context.bot.send_message(
            chat_id=chat_id,
            text=f"Готово! Страница в Confluence:\n{confluence_link}",
        )
    else:
        await context.bot.send_message(
            chat_id=chat_id,
            text="Не удалось создать страницу в Confluence (проверьте конфиг). Артефакты всё равно сгенерированы.",
        )

    await context.bot.send_message(chat_id=chat_id, text="Use Case:\n\n" + use_case[:4000])
    await context.bot.send_message(chat_id=chat_id, text="User Stories:\n\n" + user_stories[:4000])
    await context.bot.send_message(chat_id=chat_id, text="Лидирующие индикаторы:\n\n" + leading_indicators[:4000])

    await context.bot.send_message(
        chat_id=chat_id,
        text="Можно сразу начать новую задачу: /start",
    )

    SESSIONS[chat_id] = SessionState()


# ============================
# MAIN
# ============================

def main():
    if not TG_TOKEN:
        raise RuntimeError("TELEGRAM_BOT_TOKEN не задан в .env")

    application = Application.builder().token(TG_TOKEN).build()

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CallbackQueryHandler(scenario_choice, pattern=r"^scenario_"))

    application.add_handler(
        MessageHandler(
            filters.ALL & ~filters.COMMAND,
            handle_message,
        )
    )

    application.run_polling()


if __name__ == "__main__":
    main()
