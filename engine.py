import os
import random
import shutil
import threading
import time
import chess
import chess.engine

MATE_SCORE = 100000
MATE_THRESHOLD = 90000

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}

PAWN_PST = [
     0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
     5,  5, 10, 27, 27, 10,  5,  5,
     0,  0,  0, 24, 24,  0,  0,  0,
     5, -5,-10,  0,  0,-10, -5,  5,
     5, 10, 10,-22,-22, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
]

KNIGHT_PST = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
]

BISHOP_PST = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
]

ROOK_PST = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10, 10, 10, 10, 10,  5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     0,  0,  0,  5,  5,  0,  0,  0,
]

QUEEN_PST = [
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
     -5,  0,  5,  5,  5,  5,  0, -5,
      0,  0,  5,  5,  5,  5,  0, -5,
    -10,  5,  5,  5,  5,  5,  0,-10,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20,
]

KING_PST = [
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20, 20,  0,  0,  0,  0, 20, 20,
     20, 30, 10,  0,  0, 10, 30, 20,
]

PST_MAP = {
    chess.PAWN: PAWN_PST,
    chess.KNIGHT: KNIGHT_PST,
    chess.BISHOP: BISHOP_PST,
    chess.ROOK: ROOK_PST,
    chess.QUEEN: QUEEN_PST,
    chess.KING: KING_PST,
}


class SearchTimeout(Exception):
    pass


def evaluate_white(board: chess.Board) -> int:
    score = 0
    for sq, piece in board.piece_map().items():
        val = PIECE_VALUES[piece.piece_type]
        rank = chess.square_rank(sq)
        file = chess.square_file(sq)
        pst = PST_MAP[piece.piece_type]
        if piece.color == chess.WHITE:
            score += val + pst[(7 - rank) * 8 + file]
        else:
            score -= val + pst[rank * 8 + file]
    return score


def evaluate_side(board: chess.Board) -> int:
    s = evaluate_white(board)
    return s if board.turn == chess.WHITE else -s


def move_order_score(board: chess.Board, move: chess.Move, pv_move: chess.Move | None = None) -> int:
    if pv_move and move == pv_move:
        return 100000
    score = 0
    if board.is_capture(move):
        victim = board.piece_at(move.to_square)
        attacker = board.piece_at(move.from_square)
        v_val = PIECE_VALUES[victim.piece_type] if victim else 100
        a_val = PIECE_VALUES[attacker.piece_type] if attacker else 100
        score += 10000 + 10 * v_val - a_val
    if move.promotion:
        score += 9000 + PIECE_VALUES.get(move.promotion, 0)
    return score


def ordered_moves(board: chess.Board, captures_only: bool = False, pv_move: chess.Move | None = None):
    moves = [m for m in board.legal_moves if (not captures_only or board.is_capture(m))]
    moves.sort(key=lambda m: move_order_score(board, m, pv_move), reverse=True)
    return moves


def quiescence(board: chess.Board, alpha: int, beta: int, ply: int, q_depth: int, deadline: float, state: list) -> int:
    state[0] += 1
    if (state[0] & 255) == 0 and time.perf_counter() > deadline:
        raise SearchTimeout()

    if board.is_checkmate():
        return -MATE_SCORE + ply

    stand_pat = evaluate_side(board)
    if q_depth <= 0:
        return stand_pat
    if stand_pat >= beta:
        return beta
    if stand_pat > alpha:
        alpha = stand_pat

    for move in ordered_moves(board, captures_only=True):
        board.push(move)
        score = -quiescence(board, -beta, -alpha, ply + 1, q_depth - 1, deadline, state)
        board.pop()
        if score >= beta:
            return beta
        if score > alpha:
            alpha = score
    return alpha


def negamax(board: chess.Board, depth: int, alpha: int, beta: int, ply: int, deadline: float, state: list) -> int:
    state[0] += 1
    if (state[0] & 255) == 0 and time.perf_counter() > deadline:
        raise SearchTimeout()

    if board.is_checkmate():
        return -MATE_SCORE + ply
    if board.is_stalemate() or board.is_insufficient_material() or board.is_fifty_moves() or board.is_repetition(3):
        return 0
    if depth <= 0:
        return quiescence(board, alpha, beta, ply, q_depth=1, deadline=deadline, state=state)

    best = -MATE_SCORE - 100
    for move in ordered_moves(board):
        board.push(move)
        score = -negamax(board, depth - 1, -beta, -alpha, ply + 1, deadline, state)
        board.pop()
        if score > best:
            best = score
        if score > alpha:
            alpha = score
        if alpha >= beta:
            break
    return best


class ChessEngineWrapper:
    def __init__(self):
        self.lock = threading.Lock()
        self.sf_path = os.environ.get("STOCKFISH_PATH") or shutil.which("stockfish")
        self.sf_engine = None
        if self.sf_path:
            try:
                self.sf_engine = chess.engine.SimpleEngine.popen_uci(self.sf_path)
            except Exception:
                self.sf_engine = None

    def using_stockfish(self) -> bool:
        return self.sf_engine is not None

    def analyze_position(self, board: chess.Board, depth: int = 3, time_limit: float = 0.55):
        """
        Ітеративне заглиблення з жорстким лімітом часу (ніколи не зависає).
        Повертає: (best_move, eval_white, second_best_gap)
        """
        if board.is_game_over():
            if board.is_checkmate():
                w_score = -MATE_SCORE if board.turn == chess.WHITE else MATE_SCORE
            else:
                w_score = 0
            return None, w_score, 0

        if self.sf_engine is not None:
            with self.lock:
                try:
                    info = self.sf_engine.analyse(
                        board,
                        chess.engine.Limit(time=min(0.4, time_limit)),
                        multipv=2,
                    )
                    if isinstance(info, list) and len(info) > 0:
                        top = info[0]
                        best_move = top["pv"][0]
                        score_white = self._sf_score_to_white(top["score"].white())
                        gap = 0
                        if len(info) > 1:
                            s1 = self._sf_score_to_side(top["score"], board.turn)
                            s2 = self._sf_score_to_side(info[1]["score"], board.turn)
                            gap = max(0, s1 - s2)
                        return best_move, score_white, gap
                except Exception:
                    self.sf_engine = None

        # Працюємо на копії дошки, щоб переривання за часом ніколи не пошкодило основну гру
        search_board = board.copy()
        deadline = time.perf_counter() + time_limit
        state = [0]

        best_move = next(iter(search_board.legal_moves))
        best_eval_white = evaluate_white(search_board)
        best_gap = 0

        for cur_depth in range(1, depth + 1):
            try:
                scored = []
                alpha = -MATE_SCORE - 1000
                beta = MATE_SCORE + 1000
                for move in ordered_moves(search_board, pv_move=best_move):
                    if time.perf_counter() > deadline and cur_depth > 1:
                        raise SearchTimeout()
                    search_board.push(move)
                    score = -negamax(search_board, cur_depth - 1, -beta, -alpha, 1, deadline, state)
                    search_board.pop()
                    scored.append((score, move))
                    if score > alpha:
                        alpha = score

                scored.sort(key=lambda x: x[0], reverse=True)
                best_score_side, best_move = scored[0]
                best_gap = (best_score_side - scored[1][0]) if len(scored) > 1 else 0
                best_eval_white = best_score_side if search_board.turn == chess.WHITE else -best_score_side
            except SearchTimeout:
                break

        return best_move, best_eval_white, best_gap

    def pick_bot_move(self, board: chess.Board, level: int = 2) -> chess.Move | None:
        if board.is_game_over():
            return None

        if level == 1:
            search_board = board.copy()
            deadline = time.perf_counter() + 0.25
            state = [0]
            scored = []
            for move in ordered_moves(search_board):
                search_board.push(move)
                try:
                    score = -negamax(search_board, 1, -MATE_SCORE, MATE_SCORE, 1, deadline, state)
                except SearchTimeout:
                    score = -evaluate_side(search_board)
                search_board.pop()
                scored.append((score, move))
            scored.sort(key=lambda x: x[0], reverse=True)
            top_k = scored[: min(3, len(scored))]
            weights = [0.55, 0.30, 0.15][: len(top_k)]
            return random.choices([m for _, m in top_k], weights=weights, k=1)[0]

        depth = 2 if level == 2 else 3
        limit = 0.25 if level == 2 else 0.45
        best_move, _, _ = self.analyze_position(board, depth=depth, time_limit=limit)
        return best_move

    @staticmethod
    def _sf_score_to_white(pov_score: chess.engine.Score) -> int:
        if pov_score.is_mate():
            m = pov_score.mate()
            plies = max(1, abs(m) * 2 - (1 if m > 0 else 0))
            return (MATE_SCORE - plies) if m > 0 else -(MATE_SCORE - plies)
        return int(pov_score.score(mate_score=MATE_SCORE))

    @staticmethod
    def _sf_score_to_side(pov_score: chess.engine.PovScore, turn: chess.Color) -> int:
        s = pov_score.pov(turn)
        if s.is_mate():
            m = s.mate()
            plies = max(1, abs(m) * 2 - (1 if m > 0 else 0))
            return (MATE_SCORE - plies) if m > 0 else -(MATE_SCORE - plies)
        return int(s.score(mate_score=MATE_SCORE))