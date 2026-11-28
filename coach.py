import chess
from engine import PIECE_VALUES, MATE_SCORE, MATE_THRESHOLD

PIECE_NAMES_UK = {
    chess.PAWN: "пішак",
    chess.KNIGHT: "кінь",
    chess.BISHOP: "слон",
    chess.ROOK: "тура",
    chess.QUEEN: "ферзь",
    chess.KING: "король",
}

PIECE_NAMES_ACC_UK = {
    chess.PAWN: "пішака",
    chess.KNIGHT: "коня",
    chess.BISHOP: "слона",
    chess.ROOK: "туру",
    chess.QUEEN: "ферзя",
    chess.KING: "короля",
}

# Короткий довідник популярних дебютів
OPENINGS = {
    "e2e4 e7e5 g1f3 b8c6 f1b5": "Іспанська партія (Ruy Lopez)",
    "e2e4 e7e5 g1f3 b8c6 f1c4": "Італійська партія",
    "e2e4 e7e5 f1c4": "Дебют слона",
    "e2e4 e7e5 d2d4": "Центральний дебют",
    "e2e4 c7c5": "Сицилійський захист",
    "e2e4 e7e6": "Французький захист",
    "e2e4 c7c6": "Захист Каро-Канн",
    "e2e4 d7d5": "Скандинавський захист",
    "d2d4 d7d5 c2c4": "Ферзевий гамбіт",
    "d2d4 g8f6 c2c4 e7e6": "Німецький захист / Новоіндійський захист",
    "d2d4 d7d5 c1f4": "Лондонська система",
    "c2c4": "Англійський початок",
    "g1f3 d7d5": "Дебют Реті",
}


def detect_opening(move_uci_history: list[str]) -> str | None:
    joined = " ".join(move_uci_history[:10])
    matched = None
    for seq, name in OPENINGS.items():
        if joined.startswith(seq):
            if matched is None or len(seq) > len(matched[0]):
                matched = (seq, name)
    return matched[1] if matched else None


def format_eval(eval_white: int) -> str:
    if abs(eval_white) >= MATE_THRESHOLD:
        plies = max(1, MATE_SCORE - abs(eval_white))
        moves_to_mate = (plies + 1) // 2
        return f"M{moves_to_mate}" if eval_white > 0 else f"-M{moves_to_mate}"
    val = eval_white / 100.0
    if val > 0:
        return f"+{val:.1f}"
    return f"{val:.1f}"


def eval_to_bar_percent(eval_white: int) -> float:
    """Переводить оцінку у відсоток висоти білої частини шкали (5% .. 95%)."""
    if abs(eval_white) >= MATE_THRESHOLD:
        return 98.0 if eval_white > 0 else 2.0
    # Логістична/лінійно-обмежена крива як на chess.com
    pawns = max(-10.0, min(10.0, eval_white / 100.0))
    return 50.0 + (pawns / 10.0) * 45.0


def find_hanging_pieces(board: chess.Board, color: chess.Color) -> list[tuple[str, int]]:
    """Знаходить фігури, які під боєм без достатнього захисту."""
    hanging = []
    for sq, piece in board.piece_map().items():
        if piece.color != color or piece.piece_type == chess.KING:
            continue
        attackers = board.attackers(not color, sq)
        if not attackers:
            continue
        defenders = board.attackers(color, sq)
        min_att_val = min(PIECE_VALUES[board.piece_at(a).piece_type] for a in attackers)
        piece_val = PIECE_VALUES[piece.piece_type]
        if not defenders or min_att_val < piece_val:
            sq_name = chess.square_name(sq)
            hanging.append((f"{PIECE_NAMES_UK[piece.piece_type]} на {sq_name}", piece_val))
    hanging.sort(key=lambda x: x[1], reverse=True)
    return hanging


def describe_move_features(board_before: chess.Board, move: chess.Move) -> list[str]:
    reasons = []
    piece = board_before.piece_at(move.from_square)
    is_capture = board_before.is_capture(move)
    is_castling = board_before.is_castling(move)

    board_after = board_before.copy()
    board_after.push(move)

    if board_after.is_checkmate():
        return ["це мат!"]
    if board_after.is_check():
        reasons.append("оголошує шах королю")
    if is_castling:
        reasons.append("убезпечує короля рокіровкою та підключає туру")
    if is_capture:
        captured = board_before.piece_at(move.to_square)
        if captured:
            reasons.append(f"забирає {PIECE_NAMES_ACC_UK[captured.piece_type]}")
        else:
            reasons.append("взяття на проході")
    if move.promotion:
        reasons.append(f"перетворює пішака на {PIECE_NAMES_ACC_UK[move.promotion]}")
    if piece and piece.piece_type in (chess.KNIGHT, chess.BISHOP):
        rank = chess.square_rank(move.from_square)
        if (piece.color == chess.WHITE and rank == 0) or (piece.color == chess.BLACK and rank == 7):
            reasons.append("розвиває легку фігуру")
    if move.to_square in (chess.D4, chess.E4, chess.D5, chess.E5) and not is_capture:
        reasons.append("бореться за центр дошки")

    return reasons


def evaluate_player_move(
    board_before: chess.Board,
    player_move: chess.Move,
    best_move: chess.Move,
    best_eval_white: int,
    actual_eval_white: int,
    second_best_gap: int,
) -> dict:
    player_color = board_before.turn
    sign = 1 if player_color == chess.WHITE else -1

    best_eval_player = best_eval_white * sign
    actual_eval_player = actual_eval_white * sign
    cp_loss = max(0, best_eval_player - actual_eval_player)

    player_san = board_before.san(player_move)
    best_san = board_before.san(best_move)

    board_after = board_before.copy()
    board_after.push(player_move)

    is_same_as_best = player_move == best_move

    # Класифікація ходу
    if board_after.is_checkmate():
        code, label, badge = "best", "Блискучий мат!", "★"
    elif is_same_as_best or cp_loss <= 12:
        if second_best_gap >= 150:
            code, label, badge = "great", "Чудовий хід!", "!"
        else:
            code, label, badge = "best", "Найкращий хід", "★"
    elif cp_loss <= 38:
        code, label, badge = "good", "Хороший хід", "✓"
    elif cp_loss <= 95:
        code, label, badge = "inaccuracy", "Неточність", "?!"
    elif cp_loss <= 220:
        code, label, badge = "mistake", "Помилка", "?"
    else:
        code, label, badge = "blunder", "Груба помилка (зевок)", "??"

    # Підсилення класифікації, якщо пропущено мат або зівнуто мат
    if best_eval_player >= MATE_THRESHOLD and actual_eval_player < MATE_THRESHOLD:
        code, label, badge = "mistake", "Пропущений мат", "?"
    if actual_eval_player <= -MATE_THRESHOLD and best_eval_player > -MATE_THRESHOLD:
        code, label, badge = "blunder", "Зевок мату", "??"

    # Формуємо живе пояснення українською
    parts = []
    played_feats = describe_move_features(board_before, player_move)
    best_feats = describe_move_features(board_before, best_move)
    hanging = find_hanging_pieces(board_after, player_color)

    if code in ("best", "great"):
        if played_feats:
            parts.append(f"Хід {player_san} — сильне рішення: він {', '.join(played_feats)}.")
        else:
            parts.append(f"Хід {player_san} тримає позицію в ідеальному балансі.")
        if code == "great":
            parts.append("Це був практично єдиний виграшний шлях!")
    elif code == "good":
        if played_feats:
            parts.append(f"Непоганий хід {player_san}: {', '.join(played_feats)}.")
        else:
            parts.append(f"Хід {player_san} цілком надійний.")
        if not is_same_as_best:
            parts.append(f"Трохи точніше було зіграти {best_san}.")
    else:
        # Неточність / Помилка / Зевок
        if actual_eval_player <= -MATE_THRESHOLD:
            parts.append(f"Обережно! Після {player_san} суперник отримує форсований мат.")
        elif hanging:
            piece_desc, _ = hanging[0]
            parts.append(f"Після {player_san} ваш {piece_desc} залишається без належного захисту.")
        elif best_eval_player >= MATE_THRESHOLD:
            parts.append(f"Ви пропустили форсований мат ходом {best_san}!")
        else:
            loss_pawns = cp_loss / 100.0
            parts.append(f"Хід {player_san} погіршує позицію (втрата ≈ {loss_pawns:.1f} пішака).")

        if not is_same_as_best:
            if best_feats:
                parts.append(f"Краще було {best_san} — цей хід {', '.join(best_feats)}.")
            else:
                parts.append(f"Сильнішим продовженням було {best_san}.")

    return {
        "code": code,
        "label": label,
        "badge": badge,
        "comment": " ".join(parts),
        "played_san": player_san,
        "best_move_uci": best_move.uci() if not is_same_as_best and code in ("inaccuracy", "mistake", "blunder") else None,
        "best_san": best_san,
        "cp_loss": cp_loss,
    }


def explain_hint(board: chess.Board, best_move: chess.Move, eval_white: int) -> dict:
    best_san = board.san(best_move)
    feats = describe_move_features(board, best_move)
    if feats:
        text = f"Тренер радить хід {best_san}: він {', '.join(feats)}."
    else:
        text = f"Тренер радить {best_san} — це покращує координацію ваших фігур (оцінка {format_eval(eval_white)})."
    return {
        "best_move_uci": best_move.uci(),
        "best_san": best_san,
        "comment": text,
    }