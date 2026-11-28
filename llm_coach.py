import os
import time
from pathlib import Path
import chess
import requests

from coach import format_eval

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

KB_PATH = Path(__file__).parent / "knowledge_base" / "chess_guide.md"


def load_knowledge_sections() -> dict[str, str]:
    """Зчитує розділи з власної бази знань chess_guide.md."""
    if not KB_PATH.exists():
        return {}
    sections: dict[str, str] = {}
    current_title = None
    buffer: list[str] = []
    for line in KB_PATH.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            if current_title:
                sections[current_title] = "\n".join(buffer).strip()
            current_title = line.replace("## ", "").strip()
            buffer = []
        else:
            buffer.append(line)
    if current_title:
        sections[current_title] = "\n".join(buffer).strip()
    return sections


def retrieve_relevant_knowledge(
    board: chess.Board, cp_loss: int = 0, user_question: str = ""
) -> tuple[str, str]:
    """Обирає найбільш доречну пораду з бази знань (простий RAG)."""
    sections = load_knowledge_sections()
    if not sections:
        return "Загальні принципи", "Контролюйте центр та захищайте свої фігури."

    q = user_question.lower()
    if any(w in q for w in ("рокір", "корол", "безпек")):
        title = "Безпека короля та рокіровка"
    elif any(w in q for w in ("дебют", "почат", "центр")):
        title = "Дебютні принципи"
    elif any(w in q for w in ("ендшпіл", "пішак", "фінал")):
        title = "Ендшпіль"
    elif cp_loss >= 80 or any(w in q for w in ("зевок", "тактик", "вилка", "мат", "помил")):
        title = "Тактика та зевки"
    else:
        # Вибір за фазою партії
        piece_count = len(board.piece_map())
        if board.fullmove_number <= 10:
            title = "Дебютні принципи"
        elif piece_count <= 10:
            title = "Ендшпіль"
        else:
            title = "Мітельшпіль та координація"

    return title, sections.get(title, next(iter(sections.values())))


def _call_gemini(system_prompt: str, user_prompt: str) -> tuple[str | None, str | None]:
    """
    Викликає Google Gemini API з таймаутом 10 с та повторними спробами при 429/503.
    Повертає (текст_відповіді, текст_помилки_українською).
    """
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()

    if not api_key or api_key == "your_gemini_api_key_here":
        return None, "API-ключ Gemini не налаштовано у файлі .env."
    if genai is None or types is None:
        return None, "Не встановлено бібліотеку google-genai."

    # Таймаут 10_000 мс (10 секунд), щоб запит ніколи не зависав нескінченно
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=10_000),
    )
    max_attempts = 3

    for attempt in range(1, max_attempts + 1):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.4,
                    max_output_tokens=240,
                ),
            )
            text = (response.text or "").strip()
            if text:
                return text, None
            return None, "Gemini повернув порожню відповідь."
        except Exception as err:
            status_code = getattr(err, "code", None)
            err_msg = str(err)

            is_503 = status_code == 503 or "503" in err_msg
            is_429 = status_code == 429 or "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg

            # При 503 пробуємо ще (до 3 спроб), при 429 робимо максимум 1 короткий повтор, щоб не гальмувати гру
            if is_503 and attempt < max_attempts:
                time.sleep(2)
                continue
            if is_429 and attempt == 1:
                time.sleep(1.5)
                continue

            if status_code in (400, 401, 403) or "API_KEY_INVALID" in err_msg or "API key" in err_msg:
                return None, "Невірний або недійсний GEMINI_API_KEY."
            if is_429:
                return None, "Вичерпано безкоштовний ліміт запитів Gemini (429)."
            if is_503:
                return None, "Сервер Gemini тимчасово перевантажений (503)."
            return None, "Не вдалося підключитися до Gemini API (таймаут або немає інтернету)."

    return None, "Сервіс Gemini не відповів."

def _call_groq_backup(system_prompt: str, user_prompt: str) -> str | None:
    """Запасний хмарний план №1 (Groq API), якщо в .env задано GROQ_API_KEY."""
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if not groq_key:
        return None
    groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()

    try:
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {groq_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": groq_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.4,
                "max_tokens": 220,
            },
            timeout=10,
        )
        if resp.status_code == 200:
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
    except Exception:
        return None
    return None


def enrich_feedback_with_llm(
    board_before: chess.Board,
    board_after: chess.Board,
    local_feedback: dict,
    eval_white: int,
    opening: str | None,
) -> dict:
    """Доповнює аналіз ходу живим поясненням від ШІ-моделі з урахуванням бази знань."""
    kb_title, kb_text = retrieve_relevant_knowledge(
        board_after, cp_loss=local_feedback.get("cp_loss", 0)
    )

    system_prompt = (
        "Ти — дружній і досвідчений шаховий ШІ-тренер (як на Chess.com). "
        "Відповідай виключно українською мовою, лаконічно (2-3 речення, без markdown-заголовків). "
        "Спирайся лише на передані факти рушія — не вигадуй неіснуючих фігур чи ходів."
    )

    user_prompt = (
        f"Позиція до ходу (FEN): {board_before.fen()}\n"
        f"Зіграний хід: {local_feedback['played_san']}\n"
        f"Класифікація рушієм: {local_feedback['label']} (втрата {local_feedback['cp_loss']} сантипішаків)\n"
        f"Найкращий хід за версією рушія: {local_feedback['best_san']}\n"
        f"Поточна оцінка позиції: {format_eval(eval_white)}\n"
        f"Дебют: {opening or 'не визначено'}\n"
        f"Локальне спостереження: {local_feedback['comment']}\n"
        f"Правило з нашої бази знань ({kb_title}): {kb_text}\n\n"
        "Поясни учню простими словами, чому цей хід хороший або в чому помилка, і дай коротку пораду."
    )

    llm_text, err_msg = _call_gemini(system_prompt, user_prompt)
    if llm_text:
        local_feedback["comment"] = llm_text
        local_feedback["ai_provider"] = f"Gemini ({os.getenv('GEMINI_MODEL', 'gemini-3.8-flash')})"
        local_feedback["kb_topic"] = kb_title
        return local_feedback

    # Запасний план №1: Groq API
    groq_text = _call_groq_backup(system_prompt, user_prompt)
    if groq_text:
        local_feedback["comment"] = groq_text
        local_feedback["ai_provider"] = "Groq (резервний ШІ)"
        local_feedback["ai_warning"] = f"{err_msg} Перемкнувся на резервний Groq."
        local_feedback["kb_topic"] = kb_title
        return local_feedback

    # Запасний план №2: локальний офлайн-аналізатор з coach.py
    local_feedback["ai_provider"] = "Офлайн-тренер (запасний план)"
    local_feedback["ai_warning"] = f"{err_msg} Працює локальний офлайн-тренер."
    local_feedback["kb_topic"] = kb_title
    return local_feedback


def answer_user_question(
    board: chess.Board,
    question: str,
    best_san: str,
    eval_white: int,
    san_history: list[str],
) -> dict:
    """Відповідає на запитання користувача по поточній шаховій позиції."""
    kb_title, kb_text = retrieve_relevant_knowledge(board, user_question=question)

    system_prompt = (
        "Ти — шаховий ШІ-тренер. Відповідай українською мовою (навіть якщо запитання іншою мовою), "
        "коротко й по суті (3-4 речення). Пояснюй план гри для поточної позиції."
    )

    recent_moves = " ".join(san_history[-10:]) if san_history else "партія щойно почалась"
    user_prompt = (
        f"Поточна позиція (FEN): {board.fen()}\n"
        f"Чий зараз хід: {'Білих' if board.turn == chess.WHITE else 'Чорних'}\n"
        f"Останні ходи: {recent_moves}\n"
        f"Оцінка позиції рушієм: {format_eval(eval_white)}\n"
        f"Найкращий хід зараз: {best_san}\n"
        f"Релевантний матеріал з бази знань ({kb_title}): {kb_text}\n\n"
        f"Запитання учня: {question}"
    )

    llm_text, err_msg = _call_gemini(system_prompt, user_prompt)
    if llm_text:
        return {
            "answer": llm_text,
            "ai_provider": f"Gemini ({os.getenv('GEMINI_MODEL', 'gemini-3.8-flash')})",
            "kb_topic": kb_title,
        }

    groq_text = _call_groq_backup(system_prompt, user_prompt)
    if groq_text:
        return {
            "answer": groq_text,
            "ai_provider": "Groq (резервний ШІ)",
            "warning": f"{err_msg} Використано резервний Groq.",
            "kb_topic": kb_title,
        }

    # Запасний офлайн-режим, якщо інтернет відсутній
    turn_label = "білих" if board.turn == chess.WHITE else "чорних"
    fallback_answer = (
        f"Зараз хід {turn_label}, оцінка позиції {format_eval(eval_white)}. "
        f"Найсильнішим ходом виглядає {best_san}. "
        f"Порада з бази знань («{kb_title}»): {kb_text}"
    )
    return {
        "answer": fallback_answer,
        "ai_provider": "Офлайн-тренер (запасний план)",
        "warning": f"{err_msg} Відповідь сформовано локально.",
        "kb_topic": kb_title,
    }