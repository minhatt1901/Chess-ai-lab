"""FastAPI server for the AI vs. AI Chess Lab interface."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import threading
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.engine._compat import load_openings_fens
from src.engine.board import STARTPOS_FEN, Board
from src.engine.movegen import find_king_square, generate_legal_moves, is_in_check
from src.engine.types import BLACK, WHITE, Move, SearchTelemetry
from src.rl.evaluator import LinearEvaluator, ensure_initial_checkpoint
from src.rl.td_leaf import TDLeafTrainer
from src.web.agent_runner import DualAgentRunner

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

app = FastAPI(title="Chess AI Lab — AI vs. AI")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class NewGameRequest(BaseModel):
    white_weights: str | None = None
    black_weights: str | None = None
    d_max: int = Field(default=4, ge=1, le=8)
    timeout_s: float = Field(default=2.5, ge=0.05, le=10.0)
    fen: str | None = None


class LoadFenRequest(BaseModel):
    fen: str


class TrainRequest(BaseModel):
    games: int = Field(default=30, ge=1, le=2000)
    depth: int = Field(default=2, ge=1, le=4)
    alpha: float = Field(default=0.015, gt=0.0, le=1.0)
    lam: float = Field(default=0.7, ge=0.0, le=1.0)
    eta: float = Field(default=1e-4, ge=0.0, le=0.1)
    max_plies: int = Field(default=120, ge=10, le=400)


class TrainingManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.running: bool = False
        self.current_game: int = 0
        self.total_games: int = 0
        self.white_wins: int = 0
        self.black_wins: int = 0
        self.draws: int = 0
        self.last_delta_norm: float = 0.0
        self.last_reason: str = ""
        self.elapsed_s: float = 0.0
        self.status_text: str = "Sẵn sàng huấn luyện"
        self.error: str | None = None

    def snapshot(self) -> dict:
        with self._lock:
            heatmap_exists = (RESULTS_DIR / "weights_heatmap.png").exists()
            return {
                "running": self.running,
                "current_game": self.current_game,
                "total_games": self.total_games,
                "white_wins": self.white_wins,
                "black_wins": self.black_wins,
                "draws": self.draws,
                "last_delta_norm": round(self.last_delta_norm, 6),
                "last_reason": self.last_reason,
                "elapsed_s": round(self.elapsed_s, 2),
                "status_text": self.status_text,
                "error": self.error,
                "heatmap_available": heatmap_exists,
            }

    def start(self, req: TrainRequest) -> dict:
        with self._lock:
            if self.running:
                raise HTTPException(status_code=409, detail="Quá trình huấn luyện đang chạy.")
            self._stop_event.clear()
            self.running = True
            self.current_game = 0
            self.total_games = req.games
            self.white_wins = 0
            self.black_wins = 0
            self.draws = 0
            self.last_delta_norm = 0.0
            self.last_reason = ""
            self.elapsed_s = 0.0
            self.error = None
            self.status_text = f"Đang huấn luyện (0/{req.games})..."

        self._thread = threading.Thread(target=self._run, args=(req,), daemon=True)
        self._thread.start()
        return self.snapshot()

    def stop(self) -> dict:
        with self._lock:
            if self.running:
                self._stop_event.set()
                self.status_text = "Đang dừng sau ván hiện tại..."
        return self.snapshot()

    def _run(self, req: TrainRequest) -> None:
        t0 = time.perf_counter()
        try:
            init_path = CHECKPOINTS_DIR / "weights_init.npy"
            out_path = CHECKPOINTS_DIR / "weights_trained.npy"
            ensure_initial_checkpoint(init_path)
            evaluator = LinearEvaluator.load(init_path)
            w_init = evaluator.weights.copy()
            openings = load_openings_fens(PROJECT_ROOT)

            trainer = TDLeafTrainer(
                evaluator=evaluator,
                depth=req.depth,
                alpha=req.alpha,
                lam=req.lam,
                eta=req.eta,
                max_plies=req.max_plies,
                timeout_s=1.0,
            )

            for g in range(1, req.games + 1):
                if self._stop_event.is_set():
                    break
                fen = openings[(g - 1) % len(openings)]
                outcome = trainer.play_and_update(fen)
                with self._lock:
                    self.current_game = g
                    if outcome.result_white > 0:
                        self.white_wins += 1
                    elif outcome.result_white < 0:
                        self.black_wins += 1
                    else:
                        self.draws += 1
                    self.last_delta_norm = outcome.delta_norm
                    self.last_reason = outcome.reason
                    self.elapsed_s = time.perf_counter() - t0
                    self.status_text = f"Đang huấn luyện ({g}/{req.games})..."

            evaluator.save(out_path)
            try:
                from scripts.train import plot_weights_heatmap

                plot_weights_heatmap(w_init, evaluator.weights, RESULTS_DIR / "weights_heatmap.png")
            except Exception:
                pass

            with self._lock:
                self.elapsed_s = time.perf_counter() - t0
                if self._stop_event.is_set():
                    self.status_text = f"Đã dừng tại ván {self.current_game}/{self.total_games} (đã lưu weights_trained.npy)"
                else:
                    self.status_text = f"Hoàn tất {self.current_game}/{self.total_games} ván (đã lưu weights_trained.npy)"
        except Exception as exc:
            with self._lock:
                self.error = str(exc)
                self.status_text = "Lỗi khi huấn luyện"
        finally:
            with self._lock:
                self.running = False


class GameSession:
    def __init__(self) -> None:
        self.board: Board = Board.from_fen(STARTPOS_FEN)
        self.runner: DualAgentRunner = DualAgentRunner()
        self.moves: list[str] = []
        self.last_move: dict[str, int | str] | None = None
        self.telemetry_white: SearchTelemetry | None = None
        self.telemetry_black: SearchTelemetry | None = None
        self.white_label: str = "weights_init.npy"
        self.black_label: str = "weights_trained.npy"

    def evaluate_status(self) -> tuple[str, bool]:
        legal = generate_legal_moves(self.board)
        if not legal:
            if is_in_check(self.board, self.board.turn):
                winner = "Đen thắng (Chiếu bí)" if self.board.turn == WHITE else "Trắng thắng (Chiếu bí)"
                return winner, True
            return "Hòa (Hết nước đi)", True
        if self.board.is_threefold_repetition():
            return "Hòa (Lặp lại 3 lần)", True
        if self.board.is_fifty_move_draw():
            return "Hòa (Luật 50 nước)", True
        if self.board.is_insufficient_material():
            return "Hòa (Không đủ quân)", True
        return "Đang đấu", False

    def result_token(self) -> str:
        legal = generate_legal_moves(self.board)
        if not legal and is_in_check(self.board, self.board.turn):
            return "0-1" if self.board.turn == WHITE else "1-0"
        if (
            not legal
            or self.board.is_threefold_repetition()
            or self.board.is_fifty_move_draw()
            or self.board.is_insufficient_material()
        ):
            return "1/2-1/2"
        return "*"

    def build_pgn(self) -> str:
        result = self.result_token()
        headers = [
            '[Event "Chess AI Lab - AI vs. AI"]',
            f'[White "{self.white_label}"]',
            f'[Black "{self.black_label}"]',
            f'[Result "{result}"]',
        ]
        tokens: list[str] = []
        for idx in range(0, len(self.moves), 2):
            move_no = idx // 2 + 1
            pair = f"{move_no}. {self.moves[idx]}"
            if idx + 1 < len(self.moves):
                pair += f" {self.moves[idx + 1]}"
            tokens.append(pair)
        tokens.append(result)
        return "\n".join(headers) + "\n\n" + " ".join(tokens) + "\n"

    def to_payload(self) -> dict:
        status, is_over = self.evaluate_status()
        in_check_sq = find_king_square(self.board, self.board.turn) if is_in_check(self.board, self.board.turn) else -1
        return {
            "fen": self.board.to_fen(),
            "squares": self.board.squares,
            "turn": self.board.turn,
            "last_move": self.last_move,
            "in_check_sq": in_check_sq,
            "is_game_over": is_over,
            "status": status,
            "moves": self.moves,
            "telemetry_white": asdict(self.telemetry_white) if self.telemetry_white else None,
            "telemetry_black": asdict(self.telemetry_black) if self.telemetry_black else None,
        }


session = GameSession()
trainer_mgr = TrainingManager()


def _resolve_weights_path(name: str | None) -> Path | None:
    if not name:
        return None
    candidate = CHECKPOINTS_DIR / Path(name).name
    return candidate if candidate.exists() else None


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/weights")
def list_weights() -> dict[str, list[str]]:
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(p.name for p in CHECKPOINTS_DIR.glob("*.npy"))
    if not files:
        files = ["weights_init.npy", "weights_trained.npy"]
    return {"weights": files}


@app.post("/api/game/new")
def new_game(req: NewGameRequest) -> dict:
    fen = req.fen.strip() if req.fen else STARTPOS_FEN
    try:
        board = Board.from_fen(fen)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"FEN không hợp lệ: {exc}") from exc

    session.board = board
    session.white_label = req.white_weights or "weights_init.npy"
    session.black_label = req.black_weights or "weights_trained.npy"
    session.runner = DualAgentRunner(
        white_weights_path=_resolve_weights_path(req.white_weights),
        black_weights_path=_resolve_weights_path(req.black_weights),
        d_max=req.d_max,
        timeout_s=req.timeout_s,
    )
    session.moves = []
    session.last_move = None
    session.telemetry_white = None
    session.telemetry_black = None
    return session.to_payload()


@app.post("/api/game/fen")
def load_fen(req: LoadFenRequest) -> dict:
    try:
        board = Board.from_fen(req.fen)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"FEN không hợp lệ: {exc}") from exc

    session.board = board
    session.runner.reset_tables()
    session.moves = []
    session.last_move = None
    session.telemetry_white = None
    session.telemetry_black = None
    return session.to_payload()


@app.post("/api/game/step")
def step_game() -> dict:
    status, is_over = session.evaluate_status()
    if is_over:
        raise HTTPException(status_code=400, detail=f"Ván đấu đã kết thúc: {status}")

    moving_side = session.board.turn
    move, telemetry = session.runner.choose_move(session.board)
    if move is None:
        raise HTTPException(status_code=400, detail="Không còn nước đi hợp lệ.")

    session.board.make_move(move)
    session.moves.append(move.uci())
    session.last_move = {"from_sq": move.from_sq, "to_sq": move.to_sq, "uci": move.uci()}
    if moving_side == WHITE:
        session.telemetry_white = telemetry
    else:
        session.telemetry_black = telemetry
    return session.to_payload()


@app.get("/api/game/pgn", response_class=PlainTextResponse)
def export_pgn() -> str:
    return session.build_pgn()


@app.post("/api/train/start")
def train_start(req: TrainRequest) -> dict:
    return trainer_mgr.start(req)


@app.post("/api/train/stop")
def train_stop() -> dict:
    return trainer_mgr.stop()


@app.get("/api/train/status")
def train_status() -> dict:
    return trainer_mgr.snapshot()


@app.get("/api/train/heatmap")
def train_heatmap() -> FileResponse:
    path = RESULTS_DIR / "weights_heatmap.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Chưa có ảnh heatmap.")
    return FileResponse(str(path), media_type="image/png")
