const PIECE_UNICODE = {
  1: "\u2659", 2: "\u2658", 3: "\u2657", 4: "\u2656", 5: "\u2655", 6: "\u2654",
  7: "\u265F", 8: "\u265E", 9: "\u265D", 10: "\u265C", 11: "\u265B", 12: "\u265A",
};

const STARTPOS_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

const state = {
  flipped: false,
  running: false,
  stepping: false,
  timerId: null,
  trainPollId: null,
  isGameOver: false,
  squares: new Array(64).fill(0),
  lastMove: null,
  inCheckSq: -1,
};

const $ = (id) => document.getElementById(id);

function showError(msg) {
  const el = $("error-banner");
  if (!msg) {
    el.textContent = "";
    el.classList.add("hidden");
    return;
  }
  el.textContent = msg;
  el.classList.remove("hidden");
}

function parseFenToSquares(fen) {
  const map = { P: 1, N: 2, B: 3, R: 4, Q: 5, K: 6, p: 7, n: 8, b: 9, r: 10, q: 11, k: 12 };
  const squares = new Array(64).fill(0);
  const placement = fen.trim().split(/\s+/)[0];
  const ranks = placement.split("/");
  ranks.forEach((rankStr, idx) => {
    const rank = 7 - idx;
    let file = 0;
    for (const ch of rankStr) {
      if (/\d/.test(ch)) {
        file += Number(ch);
      } else if (map[ch]) {
        squares[rank * 8 + file] = map[ch];
        file += 1;
      }
    }
  });
  return squares;
}

function renderBoard() {
  const boardEl = $("chessboard");
  boardEl.innerHTML = "";
  const ranks = state.flipped ? [0, 1, 2, 3, 4, 5, 6, 7] : [7, 6, 5, 4, 3, 2, 1, 0];
  const files = state.flipped ? [7, 6, 5, 4, 3, 2, 1, 0] : [0, 1, 2, 3, 4, 5, 6, 7];

  for (const r of ranks) {
    for (const f of files) {
      const sq = r * 8 + f;
      const isLight = (r + f) % 2 === 1;
      const cell = document.createElement("div");
      cell.className = `square ${isLight ? "light" : "dark"}`;
      if (state.lastMove && (sq === state.lastMove.from_sq || sq === state.lastMove.to_sq)) {
        cell.classList.add("last-move");
      }
      if (sq === state.inCheckSq) {
        cell.classList.add("in-check");
      }

      if (f === files[0]) {
        const rankLabel = document.createElement("span");
        rankLabel.className = "coord-rank";
        rankLabel.textContent = String(r + 1);
        cell.appendChild(rankLabel);
      }
      if (r === ranks[ranks.length - 1]) {
        const fileLabel = document.createElement("span");
        fileLabel.className = "coord-file";
        fileLabel.textContent = "abcdefgh"[f];
        cell.appendChild(fileLabel);
      }

      const piece = state.squares[sq];
      if (piece && PIECE_UNICODE[piece]) {
        const span = document.createElement("span");
        span.textContent = PIECE_UNICODE[piece];
        cell.appendChild(span);
      }
      boardEl.appendChild(cell);
    }
  }
}

function updateTelemetryBox(boxId, data) {
  const box = $(boxId);
  if (!data) return;
  const setField = (key, val) => {
    const target = box.querySelector(`[data-field="${key}"]`);
    if (target) target.textContent = val;
  };
  setField("eval_score", typeof data.eval_score === "number" ? data.eval_score.toFixed(3) : "--");
  setField("depth", data.depth ?? "--");
  setField("nodes_visited", data.nodes_visited?.toLocaleString?.() ?? "--");
  setField("cutoffs", data.cutoffs?.toLocaleString?.() ?? "--");
  const hitRate = data.nodes_visited > 0
    ? `${((data.tt_hits / data.nodes_visited) * 100).toFixed(1)}%`
    : "0.0%";
  setField("tt_hit_rate", hitRate);
  setField("elapsed_time_ms", typeof data.elapsed_time_ms === "number" ? data.elapsed_time_ms.toFixed(1) : "--");
}

function applyGameState(payload) {
  showError("");
  if (payload.squares) {
    state.squares = payload.squares;
  } else if (payload.fen) {
    state.squares = parseFenToSquares(payload.fen);
  }
  if (payload.fen) $("fen-input").value = payload.fen;
  state.lastMove = payload.last_move || null;
  state.inCheckSq = typeof payload.in_check_sq === "number" ? payload.in_check_sq : -1;
  state.isGameOver = Boolean(payload.is_game_over);

  $("turn-indicator").textContent = `Lượt: ${payload.turn === 0 ? "Trắng" : "Đen"}`;
  $("game-status").textContent = payload.status || "Đang đấu";

  if (payload.telemetry_white) updateTelemetryBox("telemetry-white", payload.telemetry_white);
  if (payload.telemetry_black) updateTelemetryBox("telemetry-black", payload.telemetry_black);
  if (Array.isArray(payload.moves)) {
    $("move-list").textContent = payload.moves.length ? payload.moves.join(" ") : "Chưa có nước đi.";
  }

  if (state.isGameOver) {
    stopAutoPlay();
  }
  syncButtons();
  renderBoard();
}

function syncButtons() {
  $("btn-start").disabled = state.running || state.stepping || state.isGameOver;
  $("btn-pause").disabled = !state.running;
  $("btn-step").disabled = state.running || state.stepping || state.isGameOver;
}

async function apiJson(url, options = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const contentType = resp.headers.get("content-type") || "";
  if (!contentType.includes("application/json")) {
    throw new Error("Không kết nối được FastAPI backend (hãy chạy uvicorn src.web.app:app).");
  }
  const data = await resp.json();
  if (!resp.ok) {
    throw new Error(data.detail || "Lỗi máy chủ");
  }
  return data;
}

async function loadWeightsList() {
  try {
    const data = await apiJson("/api/weights");
    if (!Array.isArray(data.weights) || !data.weights.length) return;
    for (const selId of ["white-weights-select", "black-weights-select"]) {
      const sel = $(selId);
      const prev = sel.value;
      sel.innerHTML = "";
      for (const w of data.weights) {
        const opt = document.createElement("option");
        opt.value = w;
        opt.textContent = w;
        sel.appendChild(opt);
      }
      if (data.weights.includes(prev)) sel.value = prev;
    }
  } catch {
    // Keep default options when backend is offline
  }
}

async function resetGame() {
  stopAutoPlay();
  try {
    const payload = await apiJson("/api/game/new", {
      method: "POST",
      body: JSON.stringify({
        white_weights: $("white-weights-select").value,
        black_weights: $("black-weights-select").value,
        d_max: Number($("d-max-input").value) || 4,
        timeout_s: Number($("timeout-input").value) || 2.5,
      }),
    });
    $("label-white").textContent = $("white-weights-select").value;
    $("label-black").textContent = $("black-weights-select").value;
    applyGameState(payload);
  } catch (err) {
    showError(err.message);
  }
}

async function stepOnce() {
  if (state.isGameOver || state.stepping) return;
  state.stepping = true;
  syncButtons();
  try {
    const payload = await apiJson("/api/game/step", { method: "POST" });
    applyGameState(payload);
  } catch (err) {
    stopAutoPlay();
    showError(err.message);
  } finally {
    state.stepping = false;
    syncButtons();
  }
}

function startAutoPlay() {
  if (state.running || state.isGameOver) return;
  state.running = true;
  syncButtons();
  const loop = async () => {
    if (!state.running || state.isGameOver) return;
    await stepOnce();
    if (state.running && !state.isGameOver) {
      state.timerId = setTimeout(loop, Number($("speed-slider").value));
    }
  };
  loop();
}

function stopAutoPlay() {
  state.running = false;
  if (state.timerId) {
    clearTimeout(state.timerId);
    state.timerId = null;
  }
  syncButtons();
}

async function loadFen() {
  stopAutoPlay();
  const fen = $("fen-input").value.trim();
  if (!fen) {
    showError("Vui lòng nhập chuỗi FEN trước khi nạp.");
    return;
  }
  try {
    const payload = await apiJson("/api/game/fen", {
      method: "POST",
      body: JSON.stringify({ fen }),
    });
    applyGameState(payload);
  } catch (err) {
    showError(err.message);
  }
}

async function exportPgn() {
  try {
    const resp = await fetch("/api/game/pgn");
    const pgn = await resp.text();
    const blob = new Blob([pgn], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "ai_vs_ai_match.pgn";
    a.click();
    URL.revokeObjectURL(url);
  } catch (err) {
    showError(err.message);
  }
}

function switchMode(mode) {
  const isTrain = mode === "train";
  $("btn-mode-train").classList.toggle("active", isTrain);
  $("btn-mode-match").classList.toggle("active", !isTrain);
  $("train-panel").classList.toggle("hidden", !isTrain);
  $("match-panel").classList.toggle("hidden", isTrain);
  if (isTrain) {
    stopAutoPlay();
    pollTrainStatus();
  } else {
    loadWeightsList();
  }
}

function renderTrainStatus(data) {
  $("btn-train-start").disabled = Boolean(data.running);
  $("btn-train-stop").disabled = !data.running;
  const pct = data.total_games > 0 ? Math.min(100, (data.current_game / data.total_games) * 100) : 0;
  $("train-progress-bar").style.width = `${pct.toFixed(1)}%`;
  $("train-status-text").textContent = data.error ? `Lỗi: ${data.error}` : data.status_text;
  $("tr-game").textContent = `${data.current_game} / ${data.total_games}`;
  $("tr-w").textContent = data.white_wins;
  $("tr-d").textContent = data.draws;
  $("tr-b").textContent = data.black_wins;
  $("tr-delta").textContent = Number(data.last_delta_norm || 0).toFixed(4);
  $("tr-time").textContent = `${Number(data.elapsed_s || 0).toFixed(1)}s`;
  if (data.heatmap_available && !data.running) {
    $("train-heatmap").src = `/api/train/heatmap?t=${Date.now()}`;
  }
}

async function pollTrainStatus() {
  try {
    const data = await apiJson("/api/train/status");
    renderTrainStatus(data);
    if (data.running && !state.trainPollId) {
      state.trainPollId = setInterval(async () => {
        try {
          const s = await apiJson("/api/train/status");
          renderTrainStatus(s);
          if (!s.running) {
            clearInterval(state.trainPollId);
            state.trainPollId = null;
            loadWeightsList();
          }
        } catch {
          clearInterval(state.trainPollId);
          state.trainPollId = null;
        }
      }, 1000);
    }
  } catch {
    // Ignore when backend is offline
  }
}

async function startTraining() {
  try {
    const data = await apiJson("/api/train/start", {
      method: "POST",
      body: JSON.stringify({
        games: Number($("train-games").value) || 30,
        depth: Number($("train-depth").value) || 2,
        alpha: Number($("train-alpha").value) || 0.015,
        lam: Number($("train-lam").value) || 0.7,
      }),
    });
    renderTrainStatus(data);
    pollTrainStatus();
  } catch (err) {
    $("train-status-text").textContent = `Lỗi: ${err.message}`;
  }
}

async function stopTraining() {
  try {
    const data = await apiJson("/api/train/stop", { method: "POST" });
    renderTrainStatus(data);
  } catch (err) {
    $("train-status-text").textContent = `Lỗi: ${err.message}`;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  state.squares = parseFenToSquares(STARTPOS_FEN);
  $("fen-input").value = STARTPOS_FEN;
  renderBoard();

  $("btn-mode-train").addEventListener("click", () => switchMode("train"));
  $("btn-mode-match").addEventListener("click", () => switchMode("match"));
  $("btn-goto-match").addEventListener("click", () => switchMode("match"));
  $("btn-train-start").addEventListener("click", startTraining);
  $("btn-train-stop").addEventListener("click", stopTraining);

  $("btn-flip").addEventListener("click", () => {
    state.flipped = !state.flipped;
    renderBoard();
  });
  $("btn-swap-colors").addEventListener("click", () => {
    const w = $("white-weights-select").value;
    $("white-weights-select").value = $("black-weights-select").value;
    $("black-weights-select").value = w;
    resetGame();
  });
  $("btn-reset").addEventListener("click", resetGame);
  $("btn-start").addEventListener("click", startAutoPlay);
  $("btn-pause").addEventListener("click", stopAutoPlay);
  $("btn-step").addEventListener("click", stepOnce);
  $("btn-load-fen").addEventListener("click", loadFen);
  $("btn-export-pgn").addEventListener("click", exportPgn);
  $("speed-slider").addEventListener("input", (e) => {
    $("speed-label").textContent = `${e.target.value} ms`;
  });

  loadWeightsList().then(resetGame);
});
