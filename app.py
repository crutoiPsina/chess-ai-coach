import uuid
from datetime import datetime
import chess
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

# Завантажуємо змінні середовища з .env ДО ініціалізації модулів
load_dotenv()

from engine import ChessEngineWrapper
from coach import (
    detect_opening,
    eval_to_bar_percent,
    evaluate_player_move,
    explain_hint,
    format_eval,
)
from llm_coach import answer_user_question, enrich_feedback_with_llm
from storage import get_stats_summary, init_db, save_game_record

app = Flask(__name__)
engine = ChessEngineWrapper()
init_db()

GAMES: dict[str, dict] = {}


def determine_result_label(board: chess.Board, player_color: str) -> str:
    if not board.is_game_over():
        return "Триває"
    outcome = board.outcome()
    if outcome is None or outcome.winner is None:
        return "Нічия"
    player_won = (outcome.winner == chess.WHITE and player_color == "white") or (
        outcome.winner == chess.BLACK and player_color == "black"
    )
    return "Перемога" if player_won else "Поразка"


def build_state_payload(game: dict, coach_feedback: dict | None = None) -> dict:
    board: chess.Board = game["board"]
    eval_white = game["last_eval_white"]

    status = "playing"
    result_text = None
    if board.is_game_over():
        status = "gameover"
        res_label = determine_result_label(board, game["player_color"])
        outcome = board.outcome()
        if res_label == "Нічия":
            result_text = "Нічия!"
        elif res_label == "Перемога":
            result_text = (
                "Перемога! Ви поставили мат."
                if outcome and outcome.termination == chess.Termination.CHECKMATE
                else "Перемога!"
            )
        else:
            result_text = (
                "Поразка. ШІ поставив мат."
                if outcome and outcome.termination == chess.Termination.CHECKMATE
                else "Поразка."
            )

    opening = detect_opening(game["uci_history"])
    game["opening"] = opening

    return {
        "game_id": game["id"],
        "fen": board.fen(),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "player_color": game["player_color"],
        "level": game["level"],
        "legal_moves": [m.uci() for m in board.legal_moves],
        "last_move": game["uci_history"][-1] if game["uci_history"] else None,
        "in_check": board.is_check(),
        "san_history": game["san_history"],
        "opening": opening,
        "eval_text": format_eval(eval_white),
        "eval_percent": eval_to_bar_percent(eval_white),
        "status": status,
        "result_text": result_text,
        "coach": coach_feedback,
        "using_stockfish": engine.using_stockfish(),
        "stats": get_stats_summary(),
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/new_game", methods=["POST"])
def new_game():
    data = request.get_json(silent=True) or {}
    player_color = data.get("color", "white")
    if player_color not in ("white", "black"):
        player_color = "white"

    try:
        level = max(1, min(3, int(data.get("level", 2))))
    except (TypeError, ValueError):
        level = 2

    game_id = str(uuid.uuid4())
    board = chess.Board()
    game = {
        "id": game_id,
        "created_at": datetime.now().isoformat(),
        "board": board,
        "player_color": player_color,
        "level": level,
        "uci_history": [],
        "san_history": [],
        "last_eval_white": 20,
        "opening": None,
        "stats": {"best": 0, "inaccuracy": 0, "mistake": 0, "blunder": 0},
    }

    coach_msg = {
        "code": "info",
        "label": "Тренер готовий",
        "badge": "🎓",
        "comment": "Партія почалась! Займайте центр дошки та розвивайте легкі фігури.",
        "best_move_uci": None,
        "ai_provider": "Готовий до аналізу",
    }

    if player_color == "black":
        bot_move = engine.pick_bot_move(board, level=level)
        if bot_move:
            san = board.san(bot_move)
            board.push(bot_move)
            game["uci_history"].append(bot_move.uci())
            game["san_history"].append(san)
            _, eval_w, _ = engine.analyze_position(board, depth=2)
            game["last_eval_white"] = eval_w
            coach_msg["comment"] = f"Суперник відкрив партію ходом {san}. Ваш хід!"

    GAMES[game_id] = game
    return jsonify(build_state_payload(game, coach_msg))


@app.route("/api/move", methods=["POST"])
def make_move():
    data = request.get_json(silent=True) or {}
    game_id = data.get("game_id")
    move_uci = data.get("move")

    game = GAMES.get(game_id)
    if not game:
        return jsonify({"error": "Гру не знайдено. Почніть нову партію."}), 404

    board: chess.Board = game["board"]
    if board.is_game_over():
        return jsonify({"error": "Гра вже завершена."}), 400

    expected_turn = chess.WHITE if game["player_color"] == "white" else chess.BLACK
    if board.turn != expected_turn:
        return jsonify({"error": "Зараз не ваш хід."}), 400

    if not isinstance(move_uci, str) or not move_uci.strip():
        return jsonify({"error": "Порожній хід."}), 400

    try:
        player_move = chess.Move.from_uci(move_uci.strip())
    except Exception:
        return jsonify({"error": "Некоректний формат ходу."}), 400

    if player_move not in board.legal_moves:
        return jsonify({"error": "Цей хід заборонений правилами шахів."}), 400

    # 1. Швидкий аналіз позиції ДО ходу для тренера (макс. 0.4 с)
    board_before = board.copy()
    best_move, best_eval_white, second_gap = engine.analyze_position(
        board_before, depth=3, time_limit=0.4
    )

    # 2. Виконуємо хід гравця
    player_san = board.san(player_move)
    board.push(player_move)
    game["uci_history"].append(player_move.uci())
    game["san_history"].append(player_san)

    # 3. Один пошук ПІСЛЯ ходу дає і оцінку ходу гравця, і найкращу відповідь бота
    bot_best_move, actual_eval_white, _ = engine.analyze_position(
        board, depth=3, time_limit=0.45
    )
    game["last_eval_white"] = actual_eval_white

    local_feedback = evaluate_player_move(
        board_before=board_before,
        player_move=player_move,
        best_move=best_move or player_move,
        best_eval_white=best_eval_white,
        actual_eval_white=actual_eval_white,
        second_best_gap=second_gap,
    )

    # Оновлюємо лічильники статистики гравця
    code = local_feedback["code"]
    if code in ("best", "great"):
        game["stats"]["best"] += 1
    elif code in ("inaccuracy", "mistake", "blunder"):
        game["stats"][code] += 1

    # Збагачуємо коментар через Gemini API (+ база знань + запасний план)
    board_after_player = board.copy()
    opening = detect_opening(game["uci_history"])
    game["opening"] = opening
    feedback = enrich_feedback_with_llm(
        board_before=board_before,
        board_after=board_after_player,
        local_feedback=local_feedback,
        eval_white=actual_eval_white,
        opening=opening,
    )

    # 4. Хід бота, якщо гра ще не завершилася
    if not board.is_game_over():
        bot_move = (
            bot_best_move
            if game["level"] == 3 and bot_best_move
            else engine.pick_bot_move(board, level=game["level"])
        )
        if bot_move:
            bot_san = board.san(bot_move)
            board.push(bot_move)
            game["uci_history"].append(bot_move.uci())
            game["san_history"].append(bot_san)
            _, eval_after_bot, _ = engine.analyze_position(
                board, depth=2, time_limit=0.2
            )
            game["last_eval_white"] = eval_after_bot
            game["opening"] = detect_opening(game["uci_history"])

    # 5. Зберігаємо прогрес в SQLite та повертаємо оновлений стан у браузер
    save_game_record(game, determine_result_label(board, game["player_color"]))
    return jsonify(build_state_payload(game, feedback))

@app.route("/api/ask_coach", methods=["POST"])
def ask_coach():
    """Інтерактивний чат з тренером по поточній позиції (з валідацією дивного введення)."""
    data = request.get_json(silent=True) or {}
    game = GAMES.get(data.get("game_id"))
    if not game:
        return jsonify({"error": "Спочатку почніть партію."}), 404

    question = data.get("question", "")
    if not isinstance(question, str):
        return jsonify({"error": "Некоректний тип запитання."}), 400

    question = question.strip()
    if not question:
        return jsonify({"error": "Запитання порожнє. Напишіть, що саме вас цікавить на дошці."}), 400
    if len(question) > 500:
        return jsonify({"error": "Запитання занадто довге (максимум 500 символів). Скоротіть текст."}), 400

    board: chess.Board = game["board"]
    best_move, eval_white, _ = engine.analyze_position(board, depth=2)
    best_san = board.san(best_move) if best_move else "немає ходів"

    result = answer_user_question(
        board=board,
        question=question,
        best_san=best_san,
        eval_white=eval_white,
        san_history=game["san_history"],
    )
    return jsonify(result)


@app.route("/api/hint", methods=["POST"])
def get_hint():
    data = request.get_json(silent=True) or {}
    game = GAMES.get(data.get("game_id"))
    if not game:
        return jsonify({"error": "Гру не знайдено."}), 404

    board: chess.Board = game["board"]
    if board.is_game_over():
        return jsonify({"error": "Гра вже завершена."}), 400

    best_move, eval_white, _ = engine.analyze_position(board, depth=3)
    if not best_move:
        return jsonify({"error": "Немає доступних ходів."}), 400

    return jsonify(explain_hint(board, best_move, eval_white))


@app.route("/api/undo", methods=["POST"])
def undo_move():
    data = request.get_json(silent=True) or {}
    game = GAMES.get(data.get("game_id"))
    if not game:
        return jsonify({"error": "Гру не знайдено."}), 404

    board: chess.Board = game["board"]
    player_turn = chess.WHITE if game["player_color"] == "white" else chess.BLACK

    pops = 0
    if len(board.move_stack) > 0:
        if board.turn != player_turn:
            board.pop()
            game["uci_history"].pop()
            game["san_history"].pop()
            pops = 1
        elif len(board.move_stack) >= 2:
            for _ in range(2):
                board.pop()
                game["uci_history"].pop()
                game["san_history"].pop()
            pops = 2

    if pops > 0:
        _, eval_white, _ = engine.analyze_position(board, depth=2)
        game["last_eval_white"] = eval_white

    feedback = {
        "code": "info",
        "label": "Хід скасовано",
        "badge": "↩",
        "comment": "Спробуйте знайти краще продовження!" if pops else "Немає ходів для скасування.",
        "best_move_uci": None,
        "ai_provider": "Локально",
    }
    return jsonify(build_state_payload(game, feedback))


if __name__ == "__main__":
    app.run(debug=True, port=5000)