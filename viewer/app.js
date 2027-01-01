/* Handel replay viewer: plays back a replay exported by `handel-export`.
 * No build step and no dependencies; open via a static server (see README). */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  };
  const fmt = (x) => x.toLocaleString("en-US");
  const KEY_EVENTS = new Set(["buy", "build", "trade_proposed", "trade_countered", "trade_accepted",
    "trade_rejected", "bankrupt", "game_over", "jailed", "mortgage"]);

  const S = { doc: null, url: null, showcase: [], i: 0, timer: null, cells: [], firstFrameOfRound: [] };

  // --- loading ------------------------------------------------------------------------

  // For Listen mode (listen.js, optional): where the viewer is, and a way to move it.
  window.HandelViewer = {
    get url() { return S.url; },
    show(frame) { pause(); setFrame(frame); selectTab("neg"); },
  };
  const tell = (name, detail) => document.dispatchEvent(new CustomEvent("handel:" + name, { detail }));

  async function init() {
    try {
      const saved = localStorage.getItem("handel-theme");
      if (saved) document.documentElement.dataset.theme = saved;
    } catch (_) { /* storage may be blocked */ }
    bindControls();
    const params = new URLSearchParams(location.search);
    const getJson = async (url) => {
      try {
        const r = await fetch(url, { cache: "no-store" });
        return r.ok ? await r.json() : [];
      } catch (_) { return []; } // opened from file:// or no such file: the file picker still works
    };
    const [list, showcase] = await Promise.all([getJson("replays/index.json"), getJson("replays/showcase.json")]);
    S.showcase = showcase;
    const sel = $("replay-select");
    for (const item of list) {
      const o = el("option", "", item.title || item.file);
      o.value = "replays/" + item.file;
      sel.append(o);
    }
    // The cards replace the menu when they cover every listed replay (the published site).
    const inShowcase = new Set(showcase.map((g) => g.file));
    sel.hidden = list.length === 0 || (showcase.length > 0 && list.every((x) => inShowcase.has(x.file)));
    buildPicker();
    const game = showcase.find((g) => g.slug === params.get("game"));
    const first = showcase[0] ? showcase[0].file : list[0] && list[0].file;
    const wanted = game ? "replays/" + game.file : params.get("replay") || (first && "replays/" + first);
    if (wanted) {
      sel.value = wanted;
      await loadUrl(wanted);
      const round = Number(params.get("round"));
      if (round > 0) {
        // A link to one of the game's moments lands where that moment does (on the quote).
        const m = game && (game.moments || []).find((x) => x.round === round);
        jumpToRound(round, m || {});
        keepRoundInUrl(round);
      }
    } else {
      $("meta-line").textContent = "Open a replay file exported with handel-export.";
    }
  }

  async function loadUrl(url) {
    $("meta-line").textContent = "Loading " + url + "…";
    try {
      const r = await fetch(url, { cache: "no-store" });
      if (!r.ok) throw new Error("HTTP " + r.status);
      load(await r.json());
      S.url = url;
      const u = new URL(location.href);
      const game = S.showcase.find((g) => "replays/" + g.file === url);
      u.searchParams.delete("round");
      if (game) {
        u.searchParams.delete("replay");
        u.searchParams.set("game", game.slug);
      } else {
        u.searchParams.delete("game");
        u.searchParams.set("replay", url);
      }
      history.replaceState(null, "", u);
      markActiveCard();
      tell("replay");
    } catch (e) {
      $("meta-line").textContent = "Could not load " + url + " (" + e.message + "). Serve the viewer folder " +
        "with a local web server, or use Open file.";
    }
  }

  function load(doc) {
    if (!doc || doc.format !== "handel-replay/1") {
      $("meta-line").textContent = "Not a Handel replay file.";
      return;
    }
    pause();
    S.doc = doc;
    S.firstFrameOfRound = [];
    doc.frames.forEach((f, k) => { if (S.firstFrameOfRound[f.round] === undefined) S.firstFrameOfRound[f.round] = k; });
    const m = doc.meta;
    const who = m.players.map((p, k) => `P${k} ${p.name}`).join(" · ");
    $("meta-line").textContent = `${m.game_id} · seed ${m.seed} · ${who}`;
    buildBoard();
    buildPlayers();
    buildChart();
    buildTicks();
    const notes = [];
    if (m.valued) notes.push("Win probabilities and offer values are Monte Carlo estimates: every seat is " +
      "replayed by the heuristic bot from that point (Phase 4), so they show value if the rest of the game " +
      "were played like the bot.");
    if (m.players.some((p) => p.kind === "rl")) notes.push("For the RL agent the Reasoning tab shows its three " +
      "most likely options with their probabilities and its value estimate. The win chance assumes a table of " +
      "players as strong as itself, so it reads low against weaker players.");
    if (m.redactions) notes.push(`${m.redactions} uses of a brand-like word in model-written text are shown as "full set".`);
    $("footnote").textContent = notes.join(" ");
    $("scrubber").max = String(doc.frames.length - 1);
    setFrame(0);
  }

  function keepRoundInUrl(round) {
    const u = new URL(location.href);
    u.searchParams.set("round", String(round));
    history.replaceState(null, "", u);
  }

  // --- picker (replays/showcase.json) -------------------------------------------------

  function buildPicker() {
    const root = $("games");
    root.replaceChildren();
    for (const g of S.showcase) {
      const url = "replays/" + g.file;
      const card = el("article", "game");
      card.dataset.url = url;
      const open = el("button", "game-open");
      open.type = "button";
      open.append(el("span", "game-title", g.title), el("span", "game-players", g.players || ""),
        el("span", "game-blurb", g.blurb || ""));
      open.addEventListener("click", async () => {
        if (S.url !== url) await loadUrl(url);
        showBoard();
      });
      card.append(open);
      if (g.moments && g.moments.length) {
        const chips = el("div", "moments");
        for (const m of g.moments) {
          const b = el("button", "moment", `R${m.round} · ${m.label}`);
          b.type = "button";
          b.addEventListener("click", async () => {
            if (S.url !== url) await loadUrl(url);
            jumpToRound(m.round, m);
            keepRoundInUrl(m.round);
            showBoard();
          });
          chips.append(b);
        }
        card.append(chips);
      }
      root.append(card);
    }
    $("picker").hidden = S.showcase.length === 0;
  }

  /** After a pick, bring the board into view if the cards pushed it below the fold. */
  function showBoard() {
    const top = $("layout").getBoundingClientRect().top;
    if (top > innerHeight * 0.5) {
      const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
      $("layout").scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
    }
  }

  function markActiveCard() {
    if (S.url) $("replay-select").value = S.url;
    for (const c of document.querySelectorAll(".game")) {
      const on = c.dataset.url === S.url;
      c.classList.toggle("active", on);
      c.querySelector(".game-open").setAttribute("aria-pressed", String(on));
      if (on) { // keep the active card visible when the row scrolls sideways (narrow screens)
        const row = $("games");
        const left = c.offsetLeft - row.offsetLeft;
        if (left < row.scrollLeft || left + c.offsetWidth > row.scrollLeft + row.clientWidth) row.scrollLeft = left;
      }
    }
  }

  /** Go to a moment: a round as the viewer numbers it (from 1). In that round, land on the first
   * negotiation step or reply whose message contains `find`, or on the closing step of the first
   * negotiation (`at: "end"`), or on its opening offer; with no negotiation, on the round's first
   * bankruptcy, else its start. */
  function jumpToRound(shown, opts = {}) {
    if (!S.doc) return;
    pause();
    const round = shown - 1;
    const negs = S.doc.negotiations.filter((n) => n.round === round);
    let target;
    if (negs.length) {
      const points = (n) => [...n.steps, ...(n.reply ? [n.reply] : [])];
      if (opts.find) {
        const needle = opts.find.toLowerCase();
        const hit = negs.flatMap(points).find((x) => (x.message || "").toLowerCase().includes(needle));
        if (hit) target = hit.frame;
      }
      if (target === undefined) {
        const first = negs.reduce((a, b) => (a.steps[0].frame <= b.steps[0].frame ? a : b));
        const pts = points(first);
        target = opts.at === "end" ? pts[pts.length - 1].frame : first.steps[0].frame;
      }
      selectTab("neg");
    } else {
      target = S.doc.frames.findIndex((f) => f.round === round && f.events.some((e) => e.k === "bankrupt"));
      if (target < 0) target = S.firstFrameOfRound[round];
    }
    if (target !== undefined && target >= 0) setFrame(target);
  }

  // --- board --------------------------------------------------------------------------

  function cellPlace(i) {
    if (i <= 10) return { row: 1, col: i + 1, side: "top" };
    if (i <= 20) return { row: i - 9, col: 11, side: "right" };
    if (i <= 30) return { row: 11, col: 31 - i, side: "bottom" };
    return { row: 41 - i, col: 1, side: "left" };
  }

  function buildBoard() {
    const board = $("board");
    board.querySelectorAll(".cell").forEach((c) => c.remove());
    S.cells = S.doc.board.map((sp, i) => {
      const { row, col, side } = cellPlace(i);
      const corner = i % 10 === 0;
      const c = el("div", `cell side-${side}${corner ? " corner" : ""}${sp.group < 0 && !corner ? " special" : ""}`);
      c.style.gridRow = String(row);
      c.style.gridColumn = String(col);
      if (sp.group >= 0) {
        c.style.setProperty("--band", S.doc.groups[sp.group].color);
        c.append(el("div", "band"));
      }
      c.append(el("div", "name", sp.name));
      if (sp.price) c.append(el("div", "price", sp.price + " fl"));
      const houses = el("div", "houses");
      const tokens = el("div", "tokens");
      c.append(houses, tokens);
      const groupName = sp.group >= 0 ? ` (${S.doc.groups[sp.group].name})` : "";
      c.title = sp.name + groupName + (sp.price ? `, ${sp.price} fl` : "");
      board.append(c);
      return { c, houses, tokens, owner: null };
    });
  }

  function renderBoard(f, prev) {
    S.doc.board.forEach((sp, i) => {
      const cell = S.cells[i];
      const o = f.owner[i];
      cell.c.classList.toggle("mortgaged", !!f.mortgaged[i]);
      if (cell.owner) { cell.owner.remove(); cell.owner = null; }
      if (o >= 0) {
        const b = el("span", "owner", "P" + o);
        b.dataset.p = String(o);
        b.title = `Owned by ${S.doc.meta.players[o].name}` + (f.mortgaged[i] ? " (mortgaged)" : "");
        cell.c.append(b);
        cell.owner = b;
      }
      cell.houses.replaceChildren();
      const h = f.houses[i];
      if (h === 5) cell.houses.append(el("span", "hotel", "H"));
      else for (let k = 0; k < h; k++) cell.houses.append(el("span", "house"));
      cell.tokens.replaceChildren();
      if (prev && (prev.owner[i] !== o || prev.houses[i] !== h)) {
        cell.c.classList.remove("flash");
        void cell.c.offsetWidth;
        cell.c.classList.add("flash");
      }
    });
    f.pos.forEach((pos, p) => {
      if (f.out[p]) return;
      const t = el("span", "token" + (f.jail[p] ? " jailed" : ""), "P" + p);
      t.dataset.p = String(p);
      t.title = S.doc.meta.players[p].name + (f.jail[p] ? " (in jail)" : "");
      S.cells[pos].tokens.append(t);
    });
  }

  function renderCenter(f, i) {
    const last = i === S.doc.frames.length - 1;
    $("round-label").textContent = last ? `Game over · round ${f.round + 1}` : `Round ${f.round + 1}`;
    const dice = $("dice");
    dice.replaceChildren();
    if (f.dice[0]) f.dice.forEach((d) => dice.append(el("span", "die", String(d))));
    const list = $("narration");
    list.replaceChildren();
    // a few earlier lines, faded, give context for what happens now
    const past = [];
    for (let k = i - 1; k >= 0 && past.length < 6; k--) {
      const evs = S.doc.frames[k].events;
      for (let j = evs.length - 1; j >= 0 && past.length < 6; j--) past.unshift(evs[j]);
    }
    const line = (ev, cls) => {
      const li = el("li", cls);
      if (ev.p >= 0) li.append(badge(ev.p));
      li.append(el("span", "", ev.t));
      list.append(li);
    };
    for (const ev of past) line(ev, "past");
    if (past.length) list.append(el("li", "sep"));
    const lines = f.events.length ? f.events : [{ k: "", p: -1, t: "…" }];
    for (const ev of lines) line(ev, KEY_EVENTS.has(ev.k) ? "key" : "");
    const box = $("on-table");
    const neg = f.trade ? S.doc.negotiations.find((n) => n.tid === f.trade) : null;
    if (!neg) { box.hidden = true; return; }
    const steps = neg.steps.filter((s) => s.frame <= i);
    const cur = steps[steps.length - 1];
    box.hidden = !cur;
    if (!cur) return;
    box.replaceChildren(el("div", "label", `Offer on the table · negotiation ${neg.tid}`), el("div", "", cur.terms));
    if (cur.message) box.append(el("div", "bubble", `“${cur.message}”`));
  }

  function badge(p) {
    const b = el("span", "pb", "P" + p);
    b.dataset.p = String(p);
    return b;
  }

  // --- players ------------------------------------------------------------------------

  function buildPlayers() {
    const root = $("players");
    root.replaceChildren();
    S.doc.meta.players.forEach((pl, p) => {
      const card = el("div", "player");
      card.id = "player-" + p;
      const row = el("div", "row");
      row.append(badge(p), el("span", "pname", pl.name));
      const kind = el("div", "kind", pl.kind === "llm" ? pl.model : pl.kind === "rl" ? `RL agent · ${pl.model}` : `bot · ${pl.model}`);
      const money = el("div", "money");
      money.append(el("b", "cash"), el("span", "worth muted small"));
      card.append(row, kind, money, el("div", "status"));
      root.append(card);
    });
  }

  function renderPlayers(f, i) {
    const last = i === S.doc.frames.length - 1;
    S.doc.meta.players.forEach((pl, p) => {
      const card = $("player-" + p);
      card.classList.toggle("turn", !last && f.current === p && !f.out[p]);
      card.classList.toggle("out", !!f.out[p]);
      card.querySelector(".cash").textContent = fmt(f.cash[p]) + " fl";
      card.querySelector(".worth").textContent = "worth " + fmt(f.worth[p]);
      const owned = f.owner.filter((o) => o === p).length;
      const st = card.querySelector(".status");
      st.classList.toggle("win", last && S.doc.meta.winner === p);
      st.textContent = last && S.doc.meta.winner === p ? "Winner"
        : f.out[p] ? "Bankrupt"
        : `${owned} propert${owned === 1 ? "y" : "ies"}` + (f.jail[p] ? " · in jail" : "");
    });
  }

  // --- chart --------------------------------------------------------------------------

  // The chart itself is in winchart.js (shared with the play page).
  function buildChart() {
    const tl = S.doc.timeline || [];
    $("chart-card").hidden = tl.length < 2;
    S.chart = null;
    if (tl.length < 2) { $("chart").replaceChildren(); return; }
    const maxR = Math.max(tl[tl.length - 1].round, S.doc.frames[S.doc.frames.length - 1].round) || 1;
    S.chart = window.HandelWinChart.render($("chart"), {
      timeline: tl, names: S.doc.meta.players.map((pl) => pl.name), maxRound: maxR, tooltip: $("tooltip"), badge,
      onPick: (pt) => {
        const k = S.firstFrameOfRound[pt.round];
        if (k !== undefined) { pause(); setFrame(k); }
      },
    });
  }

  function renderChart(f) {
    if (S.chart) S.chart.setNow(f.round);
  }

  // --- side panels --------------------------------------------------------------------

  function valueLine(v, actor, other) {
    if (!v) return null;
    const line = el("div", "value");
    const part = (p) => {
      const d = v.d[p] * 100;
      const s = el("span", d > 2 * v.se[p] * 100 ? "up" : d < -2 * v.se[p] * 100 ? "down" : "");
      s.textContent = `P${p} ${d >= 0 ? "+" : "−"}${Math.abs(d).toFixed(1)}`;
      return s;
    };
    line.append(document.createTextNode("If accepted: "), part(other), document.createTextNode(", "),
      part(actor), document.createTextNode(" pts win prob."));
    if (v.fair_extra !== null && v.fair_extra !== undefined) {
      const amt = Math.abs(v.fair_extra);
      const to = v.fair_extra > 0 ? other : actor;
      line.append(document.createTextNode(` Fair: ${amt} fl more to P${to}${v.rough ? " (rough)" : ""}.`));
    }
    return line;
  }

  function renderNegotiations(i) {
    const root = $("panel-neg");
    root.replaceChildren();
    const f = S.doc.frames[i];
    const shown = S.doc.negotiations.filter((n) => n.steps.length && n.steps[0].frame <= i).reverse();
    if (!shown.length) { root.append(el("div", "empty", "No negotiations yet.")); return; }
    for (const n of shown) {
      const box = el("div", "neg" + (f.trade === n.tid ? " live" : ""));
      const head = el("div", "neg-head");
      head.append(el("span", "", `#${n.tid} · round ${n.round + 1} ·`), badge(n.between[0]),
        el("span", "", "→"), badge(n.between[1]));
      const done = n.reply && n.reply.frame <= i;
      head.append(el("span", "outcome " + (done ? n.outcome : ""), done ? n.outcome : (f.trade === n.tid ? "open" : "")));
      box.append(head);
      for (const s of n.steps.filter((s) => s.frame <= i)) {
        const other = n.between[0] === s.p ? n.between[1] : n.between[0];
        const st = el("div", "step");
        const who = el("div", "who");
        who.append(badge(s.p), el("span", "", s.kind === "propose" ? "proposes" : "counters"));
        st.append(who, el("div", "terms", s.terms));
        if (s.message) st.append(el("div", "bubble", s.message));
        for (const pr of s.promises) st.append(el("div", "promise", pr));
        const v = valueLine(s.value, s.p, other);
        if (v) st.append(v);
        box.append(st);
      }
      if (done) {
        const st = el("div", "step");
        const who = el("div", "who");
        who.append(badge(n.reply.p), el("span", "", n.reply.kind === "accept" ? "accepts" : "rejects"));
        st.append(who);
        if (n.reply.message) st.append(el("div", "bubble", n.reply.message));
        box.append(st);
      }
      root.append(box);
    }
  }

  function renderReasoning(i) {
    const root = $("panel-think");
    root.replaceChildren();
    const notes = S.doc.reasoning.filter((r) => r.frame <= i).slice(-60).reverse();
    if (!notes.length) {
      root.append(el("div", "empty", "The LLM players' stated reasoning and the RL agent's top options appear here."));
      return;
    }
    for (const r of notes) {
      const n = el("div", r.rl ? "note rl" : "note");
      const who = el("div", "who");
      who.append(badge(r.p), el("span", "", `${S.doc.meta.players[r.p].name} · ${r.kind} · round ${S.doc.frames[r.frame].round + 1}`));
      n.append(who);
      if (r.rl) n.append(rlOptions(r.rl));
      else n.append(el("p", "", r.text));
      root.append(n);
    }
  }

  // An RL decision: its top options as probability bars, and its value estimate.
  function rlOptions(rl) {
    const box = el("div", "rl-box");
    for (const o of rl.top) {
      const row = el("div", o.action === rl.chosen ? "opt chosen" : "opt");
      const bar = el("span", "bar");
      const fill = el("i");
      fill.style.width = `${Math.max(1, Math.round(o.p * 100))}%`;
      bar.append(fill);
      row.append(el("span", "lbl", o.action), bar, el("span", "pct", `${Math.round(o.p * 100)}%`));
      box.append(row);
    }
    if (!rl.top.some((o) => o.action === rl.chosen)) box.append(el("div", "opt chosen", `took: ${rl.chosen}`));
    const v = el("div", "rl-value");
    const sign = rl.value >= 0 ? "+" : "";
    v.append(el("span", "", `value ${sign}${rl.value.toFixed(2)}`),
      el("span", "muted", ` · about ${Math.round(rl.win_chance * 100)}% to win at a table of equals`));
    box.append(v);
    return box;
  }

  function renderLog(i) {
    const root = $("panel-log");
    root.replaceChildren();
    const out = [];
    for (let k = i; k >= 0 && out.length < 200; k--) {
      const f = S.doc.frames[k];
      for (let j = f.events.length - 1; j >= 0 && out.length < 200; j--) out.push([f.round, f.events[j]]);
    }
    if (!out.length) { root.append(el("div", "empty", "Nothing has happened yet.")); return; }
    for (const [round, ev] of out) {
      const row = el("div", "ev");
      row.append(el("span", "r", "R" + (round + 1)));
      if (ev.p >= 0) row.append(badge(ev.p));
      row.append(el("span", "", ev.t));
      root.append(row);
    }
  }

  function buildTicks() {
    const root = $("ticks");
    root.replaceChildren();
    const last = S.doc.frames.length - 1 || 1;
    for (const n of S.doc.negotiations) {
      if (!n.steps.length) continue;
      const t = el("i", n.outcome === "accepted" ? "deal" : "");
      t.style.left = `calc(${(n.steps[0].frame / last) * 100}% - 1px)`;
      root.append(t);
    }
  }

  // --- playback -----------------------------------------------------------------------

  function setFrame(i) {
    if (!S.doc) return;
    const n = S.doc.frames.length;
    i = Math.max(0, Math.min(n - 1, i));
    const prev = Math.abs(i - S.i) === 1 ? S.doc.frames[S.i] : null;
    S.i = i;
    const f = S.doc.frames[i];
    renderBoard(f, prev);
    renderCenter(f, i);
    renderPlayers(f, i);
    renderChart(f);
    renderNegotiations(i);
    renderReasoning(i);
    renderLog(i);
    $("scrubber").value = String(i);
    $("frame-label").textContent = `${i + 1} / ${n}`;
    if (i === n - 1) pause();
    tell("frame", i);
  }

  function play() {
    if (!S.doc) return;
    if (S.i >= S.doc.frames.length - 1) setFrame(0);
    const fps = Number($("speed").value);
    clearInterval(S.timer);
    S.timer = setInterval(() => setFrame(S.i + 1), 1000 / fps);
    $("btn-play").textContent = "Pause";
  }

  function pause() {
    clearInterval(S.timer);
    S.timer = null;
    $("btn-play").textContent = "Play";
  }

  function jumpTrade(dir) {
    const starts = S.doc.negotiations.flatMap((n) => n.steps.map((s) => s.frame)).sort((a, b) => a - b);
    const target = dir > 0 ? starts.find((k) => k > S.i) : [...starts].reverse().find((k) => k < S.i);
    if (target !== undefined) { pause(); setFrame(target); selectTab("neg"); }
  }

  function selectTab(name) {
    for (const t of document.querySelectorAll(".tab")) {
      const on = t.dataset.tab === name;
      t.setAttribute("aria-selected", String(on));
      $("panel-" + t.dataset.tab).hidden = !on;
    }
  }

  function bindControls() {
    $("btn-play").addEventListener("click", () => (S.timer ? pause() : play()));
    $("btn-back").addEventListener("click", () => { pause(); setFrame(S.i - 1); });
    $("btn-fwd").addEventListener("click", () => { pause(); setFrame(S.i + 1); });
    $("btn-next-trade").addEventListener("click", () => jumpTrade(1));
    $("btn-prev-trade").addEventListener("click", () => jumpTrade(-1));
    $("scrubber").addEventListener("input", (e) => { pause(); setFrame(Number(e.target.value)); });
    $("speed").addEventListener("change", () => { if (S.timer) play(); });
    $("replay-select").addEventListener("change", (e) => loadUrl(e.target.value));
    $("replay-file").addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        try { load(JSON.parse(String(reader.result))); S.url = null; markActiveCard(); tell("replay"); } catch (err) { $("meta-line").textContent = "Could not read that file."; }
      };
      reader.readAsText(file);
    });
    for (const t of document.querySelectorAll(".tab")) t.addEventListener("click", () => selectTab(t.dataset.tab));
    $("theme-toggle").addEventListener("click", () => {
      const root = document.documentElement;
      const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
      root.dataset.theme = dark ? "light" : "dark";
      try { localStorage.setItem("handel-theme", root.dataset.theme); } catch (_) { /* ignore */ }
    });
    document.addEventListener("keydown", (e) => {
      if (e.target.closest("input, select, textarea")) return;
      if (e.key === " ") { e.preventDefault(); S.timer ? pause() : play(); }
      else if (e.key === "ArrowRight") { pause(); setFrame(S.i + 1); }
      else if (e.key === "ArrowLeft") { pause(); setFrame(S.i - 1); }
      else if (e.key === "]") jumpTrade(1);
      else if (e.key === "[") jumpTrade(-1);
    });
  }

  init();
})();
