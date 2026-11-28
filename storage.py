import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).parent / "chess_coach.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Створює таблицю партій, якщо її ще немає."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS games (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                player_color TEXT NOT NULL,
                level INTEGER NOT NULL,
                result TEXT NOT NULL,
                opening TEXT,
                moves_count INTEGER DEFAULT 0,
                best_moves INTEGER DEFAULT 0,
                inaccuracies INTEGER DEFAULT 0,
                mistakes INTEGER DEFAULT 0,
                blunders INTEGER DEFAULT 0
            )
            """
        )
        conn.commit()


def save_game_record(game: dict, result_label: str) -> None:
    """Зберігає або оновлює статистику поточної партії в базі даних."""
    stats = game["stats"]
    with get_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO games (
                id, created_at, player_color, level, result, opening,
                moves_count, best_moves, inaccuracies, mistakes, blunders
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                game["id"],
                game["created_at"],
                game["player_color"],
                game["level"],
                result_label,
                game.get("opening") or "Невідомий дебют",
                len(game["san_history"]),
                stats["best"],
                stats["inaccuracy"],
                stats["mistake"],
                stats["blunder"],
            ),
        )
        conn.commit()


def get_stats_summary() -> dict:
    """Повертає загальну статистику гравця та 5 останніх партій."""
    with get_connection() as conn:
        totals = conn.execute(
            """
            SELECT
                COUNT(*) AS total_games,
                SUM(CASE WHEN result = 'Перемога' THEN 1 ELSE 0 END) AS wins,
                SUM(CASE WHEN result = 'Нічия' THEN 1 ELSE 0 END) AS draws,
                SUM(CASE WHEN result = 'Поразка' THEN 1 ELSE 0 END) AS losses,
                COALESCE(SUM(best_moves), 0) AS total_best,
                COALESCE(SUM(blunders), 0) AS total_blunders
            FROM games
            WHERE moves_count > 0
            """
        ).fetchone()

        recent = conn.execute(
            """
            SELECT created_at, player_color, result, opening, moves_count, best_moves, blunders
            FROM games
            WHERE moves_count > 0
            ORDER BY created_at DESC
            LIMIT 5
            """
        ).fetchall()

    return {
        "total_games": totals["total_games"] or 0,
        "wins": totals["wins"] or 0,
        "draws": totals["draws"] or 0,
        "losses": totals["losses"] or 0,
        "total_best": totals["total_best"] or 0,
        "total_blunders": totals["total_blunders"] or 0,
        "recent": [
            {
                "date": r["created_at"][:16].replace("T", " "),
                "color": "Білі" if r["player_color"] == "white" else "Чорні",
                "result": r["result"],
                "opening": r["opening"],
                "moves": r["moves_count"],
                "best": r["best_moves"],
                "blunders": r["blunders"],
            }
            for r in recent
        ],
    }