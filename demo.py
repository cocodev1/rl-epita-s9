"""Live demo in the browser: play Connect 4 against MCTS / AlphaZero and see what
the AI is thinking (search visits, estimated win chance, network prior).

    python demo.py            # then open http://localhost:8000
    python demo.py --port 8080 --no-browser

Only the Python standard library is needed for the server (torch for AlphaZero).
"""
import argparse
import glob
import json
import math
import random
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from games import Connect4
from mcts import puct_search, uct_search


class Brain:
    """Runs the agents on a position given as a list of moves."""

    def __init__(self, checkpoint):
        self.priors_fn = None
        self.checkpoint = checkpoint
        if checkpoint:
            import torch

            from nets import load_net, make_priors_fn
            torch.set_num_threads(2)
            self.priors_fn = make_priors_fn(load_net(checkpoint), Connect4)
        self.lock = threading.Lock()

    def agents(self):
        a = ["mcts:25", "mcts:100", "mcts:400", "mcts:1600", "random"]
        if self.priors_fn:
            a = ["az:200", "az:50", "az:0"] + a
        return a

    def think(self, moves, spec):
        state = Connect4()
        for m in moves:
            if m not in state.legal_moves():
                raise ValueError(f"illegal move {m}")
            state = state.play(m)
        if state.is_terminal():
            return {"terminal": True}

        kind, _, n = spec.partition(":")
        n = int(n or 0)
        legal = state.legal_moves()
        stats = [None] * 7
        net = None
        with self.lock:
            t0 = time.time()
            if self.priors_fn:  # what the network alone thinks of this position
                p, v = self.priors_fn(state, legal)
                net = {"prior": {int(c): float(x) for c, x in zip(legal, p)}, "win": float((v + 1) / 2)}

            if kind == "random":
                move = random.choice(legal)
            elif kind == "mcts":
                root = uct_search(state, n, math.sqrt(2), False, random.Random())
                total = sum(ch.N for ch in root.children)
                for ch in root.children:
                    stats[ch.move] = {"share": ch.N / total, "visits": ch.N, "win": ch.W / ch.N}
                move = max(root.children, key=lambda ch: ch.N).move
            elif kind == "az" and self.priors_fn:
                if n == 0:  # network only, no search
                    move = max(legal, key=lambda c: net["prior"][c])
                    for c in legal:
                        stats[c] = {"share": net["prior"][c], "visits": None, "win": None}
                else:
                    root = puct_search(state, self.priors_fn, n, return_root=True)
                    total = float(root.N.sum())
                    for i, c in enumerate(root.moves):
                        N = float(root.N[i])
                        stats[c] = {"share": N / total, "visits": int(N),
                                    "win": float((root.W[i] / N + 1) / 2) if N > 0 else None}
                    move = root.moves[int(np.argmax(root.N))]
            else:
                raise ValueError(f"unknown agent {spec}")
            ms = (time.time() - t0) * 1000

        best = stats[move]["win"] if stats[move] and stats[move]["win"] is not None else None
        return {"terminal": False, "move": int(move), "stats": stats, "net": net,
                "ms": round(ms), "agent": spec, "best_win": best}


class Handler(BaseHTTPRequestHandler):
    brain: Brain = None

    def log_message(self, *a):  # keep the terminal quiet
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif self.path == "/api/info":
            self._send(200, json.dumps({"agents": self.brain.agents(),
                                        "checkpoint": self.brain.checkpoint}))
        else:
            self._send(404, "{}")

    def do_POST(self):
        if self.path != "/api/move":
            return self._send(404, "{}")
        try:
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            res = self.brain.think(req["moves"], req["agent"])
            self._send(200, json.dumps(res))
        except Exception as e:  # bad request -> show it in the page
            self._send(400, json.dumps({"error": str(e)}))


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Connect 4 · MCTS & AlphaZero — live demo</title>
<style>
  :root { --surface:#fcfcfb; --panel:#f1f0ec; --ink:#0b0b0b; --ink2:#52514e; --grid:#e4e3df;
          --blue:#2a78d6; --orange:#eb6834; --navy:#14213d; --board:#1e3a6e; --cell:50px; }
  * { box-sizing:border-box; }
  body { margin:0; font-family: system-ui, -apple-system, "Segoe UI", Roboto, Arial, sans-serif;
         background:var(--surface); color:var(--ink); }
  header { background:var(--navy); color:#fff; padding:14px 28px; font-size:20px; font-weight:700; }
  header span { color:#9fb0d0; font-weight:400; font-size:15px; margin-left:12px; }
  main { display:flex; gap:32px; padding:16px 28px; align-items:flex-start; flex-wrap:wrap; }
  #status { font-size:22px; font-weight:700; height:32px; margin-bottom:6px; }
  #status.win { color:var(--orange); } #status.lose { color:var(--blue); }
  #board { display:grid; grid-template-columns:repeat(7, var(--cell)); gap:8px; padding:12px;
           background:var(--board); border-radius:16px; width:max-content; }
  .cell { width:var(--cell); height:var(--cell); border-radius:50%; background:var(--surface); cursor:pointer;
          transition: transform .15s; position:relative; }
  .col-hover { background:#dfe6f2; }
  .p1 { background:var(--orange); } .p2 { background:var(--blue); }
  .last::after { content:""; position:absolute; inset:19px; border-radius:50%; background:rgba(255,255,255,.55); }
  .winning { box-shadow: 0 0 0 5px #fff inset, 0 0 0 3px #fff; transform:scale(1.04); }
  #stats { display:grid; grid-template-columns:repeat(7, var(--cell)); gap:8px; padding:0 12px; margin-top:10px; }
  .stat { height:96px; display:flex; flex-direction:column; justify-content:flex-end; align-items:center;
          position:relative; }
  .bar { width:30px; background:var(--blue); border-radius:4px 4px 0 0; min-height:0; transition: height .3s; }
  .bar.chosen { background:var(--orange); }
  .prior { position:absolute; left:6px; right:6px; height:0; border-top:3px dashed var(--ink2); }
  .num { font-size:12px; color:var(--ink2); margin-bottom:4px; text-align:center; line-height:1.15; }
  .num b { color:var(--ink); font-size:16px; }
  .axis { display:grid; grid-template-columns:repeat(7, var(--cell)); gap:8px; padding:4px 12px 0;
          color:var(--ink2); font-size:13px; text-align:center; border-top:1px solid var(--grid); width:max-content; }
  .legend { color:var(--ink2); font-size:14px; margin-top:10px; max-width:600px; line-height:1.45; }
  .legend i { display:inline-block; width:14px; height:10px; border-radius:2px; vertical-align:middle; }
  aside { width:340px; display:flex; flex-direction:column; gap:16px; }
  .card { background:var(--panel); border-radius:10px; padding:16px 18px; border-left:5px solid var(--blue); }
  .card.o { border-left-color:var(--orange); }
  .card h3 { margin:0 0 10px; font-size:15px; text-transform:uppercase; letter-spacing:.04em; color:var(--blue); }
  .card.o h3 { color:var(--orange); }
  label { display:block; font-size:14px; color:var(--ink2); margin:8px 0 4px; }
  select, button { font-size:15px; padding:8px 10px; border-radius:8px; border:1px solid #c9c8c2; background:#fff; }
  select { width:100%; }
  button { cursor:pointer; margin-top:10px; margin-right:6px; }
  button.primary { background:var(--blue); color:#fff; border-color:var(--blue); }
  .tabs button { margin-top:0; }
  .tabs button.on { background:var(--navy); color:#fff; border-color:var(--navy); }
  .big { font-size:30px; font-weight:800; }
  .small { font-size:13px; color:var(--ink2); line-height:1.45; }
  .row { display:flex; justify-content:space-between; font-size:15px; margin:4px 0; }
  .hidden { display:none; }
</style></head>
<body>
<header>Connect 4 — MCTS &amp; AlphaZero <span>live demo · you are orange, the AI is blue</span></header>
<main>
  <section>
    <div id="status">Your move</div>
    <div id="board"></div>
    <div id="stats"></div>
    <div class="axis" id="axis"></div>
    <div class="legend">
      <i style="background:var(--blue)"></i> bar = share of the search (small number = visits) &nbsp;
      <i style="background:var(--orange)"></i> = column played &nbsp;
      <span style="border-top:3px dashed var(--ink2);display:inline-block;width:16px;vertical-align:middle"></span>
      = network prior (AlphaZero) &nbsp;·&nbsp; number = estimated win chance for the player who moves
    </div>
  </section>
  <aside>
    <div class="tabs"><button id="tab-play" class="on">You vs AI</button><button id="tab-watch">AI vs AI</button></div>

    <div class="card" id="play-card">
      <h3>Opponent</h3>
      <select id="opponent"></select>
      <button class="primary" id="new-you">New game · you start</button>
      <button id="new-ai">AI starts</button>
    </div>

    <div class="card hidden" id="watch-card">
      <h3>Match</h3>
      <label>Orange (moves first)</label><select id="p0"></select>
      <label>Blue</label><select id="p1"></select>
      <button class="primary" id="watch-start">Start</button>
      <button id="watch-stop">Pause</button>
    </div>

    <div class="card o">
      <h3>What the AI thinks</h3>
      <div class="row"><span>Agent</span><b id="i-agent">–</b></div>
      <div class="row"><span>Win chance (search)</span><b id="i-win">–</b></div>
      <div class="row"><span>Win chance (network alone)</span><b id="i-net">–</b></div>
      <div class="row"><span>Thinking time</span><b id="i-ms">–</b></div>
      <p class="small" id="i-explain">Play a move: the AI answers, and the bars show how it split its simulations between the 7 columns.</p>
    </div>

    <div class="card">
      <h3>Agents</h3>
      <p class="small"><b>mcts:N</b> — pure MCTS (UCB1 + random rollouts), N simulations per move.<br>
      <b>az:N</b> — AlphaZero: PUCT search guided by the trained policy/value network, no rollouts.<br>
      <b>az:0</b> — the network alone, no search at all.</p>
    </div>
  </aside>
</main>
<script>
const ROWS = 6, COLS = 7;
let board, moves, heights, over, human = 0, busy = false, mode = "play", watching = false, last = null;
const $ = id => document.getElementById(id);
const AGENT_NAMES = { "az:200": "AlphaZero · 200 sims", "az:50": "AlphaZero · 50 sims", "az:0": "Network only (no search)",
  "mcts:25": "MCTS · 25 sims", "mcts:100": "MCTS · 100 sims", "mcts:400": "MCTS · 400 sims",
  "mcts:1600": "MCTS · 1600 sims", "random": "Random" };

function buildBoard() {
  const b = $("board"); b.innerHTML = "";
  for (let r = ROWS - 1; r >= 0; r--) for (let c = 0; c < COLS; c++) {
    const d = document.createElement("div"); d.className = "cell"; d.id = `c${r}${c}`; d.dataset.col = c;
    d.onclick = () => humanMove(c);
    d.onmouseenter = () => hover(c, true); d.onmouseleave = () => hover(c, false);
    b.appendChild(d);
  }
  $("stats").innerHTML = [...Array(COLS)].map((_, c) =>
    `<div class="stat"><div class="num" id="n${c}"></div><div class="bar" id="b${c}" style="height:0"></div><div class="prior hidden" id="pr${c}"></div></div>`).join("");
  $("axis").innerHTML = [...Array(COLS)].map((_, c) => `<div>col ${c}</div>`).join("");
}
function hover(c, on) {
  if (mode !== "play" || over || busy) on = false;
  for (let r = 0; r < ROWS; r++) $(`c${r}${c}`).classList.toggle("col-hover", on && !board[r][c]);
}
function render(win = []) {
  for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
    const e = $(`c${r}${c}`);
    e.className = "cell" + (board[r][c] === 1 ? " p1" : board[r][c] === 2 ? " p2" : "")
      + (last && last[0] === r && last[1] === c ? " last" : "")
      + (win.some(([a, b]) => a === r && b === c) ? " winning" : "");
  }
}
function clearStats() {
  for (let c = 0; c < COLS; c++) { $(`b${c}`).style.height = "0"; $(`n${c}`).innerHTML = ""; $(`pr${c}`).classList.add("hidden"); }
  ["i-agent", "i-win", "i-net", "i-ms"].forEach(id => $(id).textContent = "–");
}
function reset(humanFirst) {
  board = [...Array(ROWS)].map(() => Array(COLS).fill(0)); moves = []; heights = Array(COLS).fill(0);
  over = false; last = null; human = humanFirst ? 0 : 1; clearStats(); render();
  if (mode === "play") { setStatus(humanFirst ? "Your move" : "AI is thinking…"); if (!humanFirst) aiTurn($("opponent").value); }
}
function setStatus(t, cls = "") { $("status").textContent = t; $("status").className = cls; }
function drop(c) { const r = heights[c]; board[r][c] = moves.length % 2 + 1; heights[c]++; moves.push(c); last = [r, c]; }

function findWin() {
  const dirs = [[0, 1], [1, 0], [1, 1], [1, -1]];
  for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
    const p = board[r][c]; if (!p) continue;
    for (const [dr, dc] of dirs) {
      const cells = [0, 1, 2, 3].map(k => [r + k * dr, c + k * dc]);
      if (cells.every(([a, b]) => a >= 0 && a < ROWS && b >= 0 && b < COLS && board[a][b] === p)) return { p, cells };
    }
  }
  return null;
}
function checkEnd() {
  const w = findWin();
  if (w) {
    over = true; render(w.cells);
    if (mode === "play") setStatus(w.p - 1 === human ? "You win! 🎉" : "The AI wins", w.p - 1 === human ? "win" : "lose");
    else setStatus((w.p === 1 ? "Orange" : "Blue") + " wins: " + AGENT_NAMES[$(w.p === 1 ? "p0" : "p1").value], w.p === 1 ? "win" : "lose");
    return true;
  }
  if (moves.length === ROWS * COLS) { over = true; setStatus("Draw"); return true; }
  return false;
}
function pct(x) { return x == null ? "–" : Math.round(100 * x) + "%"; }

function showStats(res) {
  const maxShare = Math.max(...res.stats.map(s => s ? s.share : 0)) || 1;
  for (let c = 0; c < COLS; c++) {
    const s = res.stats[c], bar = $(`b${c}`), num = $(`n${c}`), pr = $(`pr${c}`);
    bar.classList.toggle("chosen", c === res.move);
    if (!s) { bar.style.height = "0"; num.innerHTML = ""; pr.classList.add("hidden"); continue; }
    bar.style.height = (60 * s.share / maxShare) + "px";
    num.innerHTML = (s.win != null ? `<b>${pct(s.win)}</b><br>` : "") + (s.visits != null ? `${s.visits}` : `${pct(s.share)}`);
    if (res.net && res.agent.startsWith("az") && res.agent !== "az:0" && res.net.prior[c] > 0.03) {
      pr.classList.remove("hidden"); pr.style.bottom = (60 * res.net.prior[c] / maxShare) + "px";
    } else pr.classList.add("hidden");
  }
  $("i-agent").textContent = AGENT_NAMES[res.agent] || res.agent;
  $("i-win").textContent = pct(res.best_win);
  $("i-net").textContent = res.net ? pct(res.net.win) : "–";
  $("i-ms").textContent = res.ms + " ms";
  const w = res.best_win;
  $("i-explain").textContent = w == null ? "The network picks its favourite column directly, without looking ahead."
    : w > 0.8 ? "The AI is confident: it thinks it is winning."
    : w < 0.2 ? "The AI thinks it is losing — every column looks bad."
    : "The position looks balanced to the AI.";
}
async function aiTurn(spec) {
  busy = true;
  try {
    const r = await fetch("/api/move", { method: "POST", body: JSON.stringify({ moves, agent: spec }) });
    const res = await r.json();
    if (res.error) { setStatus("Error: " + res.error); busy = false; return false; }
    if (res.terminal) { busy = false; return false; }
    showStats(res); drop(res.move); render();
    if (!checkEnd() && mode === "play") setStatus("Your move");
  } finally { busy = false; }
  return true;
}
async function humanMove(c) {
  if (mode !== "play" || over || busy || moves.length % 2 !== human || heights[c] >= ROWS) return;
  hover(c, false); drop(c); render();
  if (checkEnd()) return;
  setStatus("AI is thinking…");
  await new Promise(r => setTimeout(r, 50));
  aiTurn($("opponent").value);
}
async function watchLoop() {
  while (watching && !over) {
    const spec = $(moves.length % 2 === 0 ? "p0" : "p1").value;
    setStatus((moves.length % 2 === 0 ? "Orange" : "Blue") + " is thinking… (" + AGENT_NAMES[spec] + ")");
    await aiTurn(spec);
    await new Promise(r => setTimeout(r, 450));
  }
  watching = false;
}
function setMode(m) {
  mode = m; watching = false;
  $("tab-play").classList.toggle("on", m === "play"); $("tab-watch").classList.toggle("on", m === "watch");
  $("play-card").classList.toggle("hidden", m !== "play"); $("watch-card").classList.toggle("hidden", m !== "watch");
  reset(true); if (m === "watch") setStatus("Pick two agents and press Start");
}

async function init() {
  buildBoard();
  const info = await (await fetch("/api/info")).json();
  const opts = info.agents.map(a => `<option value="${a}">${AGENT_NAMES[a] || a}</option>`).join("");
  ["opponent", "p0", "p1"].forEach(id => $(id).innerHTML = opts);
  $("p0").value = info.agents.includes("az:200") ? "az:200" : "mcts:1600";
  $("p1").value = "mcts:400";
  $("new-you").onclick = () => reset(true);
  $("new-ai").onclick = () => reset(false);
  $("tab-play").onclick = () => setMode("play");
  $("tab-watch").onclick = () => setMode("watch");
  $("watch-start").onclick = () => { if (over) reset(true); if (!watching) { watching = true; watchLoop(); } };
  $("watch-stop").onclick = () => { watching = false; };
  reset(true);
}
init();
</script>
</body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8024)
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to allow remote access")
    ap.add_argument("--checkpoint", default=None, help="AlphaZero net (default: last connect4 checkpoint)")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    ck = a.checkpoint or (sorted(glob.glob("checkpoints/connect4/iter_*.pt")) or [None])[-1]
    Handler.brain = Brain(ck)
    url = f"http://localhost:{a.port}"
    print(f"Demo running on {url}  (AlphaZero checkpoint: {ck})  — Ctrl+C to stop")
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
