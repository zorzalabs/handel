/* Win-probability chart, shared by the replay viewer and the play page.
 * Draws each player's estimated chance of winning by round as an SVG line chart, with a hover
 * tooltip and a "now" marker. No dependencies; defines `window.HandelWinChart`. */
(() => {
  "use strict";

  const CH = { w: 360, h: 150, l: 30, r: 34, t: 8, b: 20 };
  const ns = "http://www.w3.org/2000/svg";

  /**
   * Draw the chart into `root` (its old content is replaced).
   *   timeline   [{round, p: [win chance per player]}], at least two points
   *   names      player names, in seat order
   *   maxRound   the last round on the x axis (rounds count from 0 and are shown from 1)
   *   tooltip    element for the hover tooltip (shown and positioned here)
   *   badge      (p) => element: a player's badge
   *   onPick     optional (point) => void, called when the chart is clicked
   *   pickHint   optional text for the tooltip's first line (default "click to jump")
   * Returns {setNow(round)} to move the "now" marker.
   */
  function render(root, { timeline: tl, names, maxRound, tooltip, badge, onPick, pickHint }) {
    root.replaceChildren();
    const maxR = maxRound || 1;
    const x = (r) => CH.l + (r / maxR) * (CH.w - CH.l - CH.r);
    const y = (v) => CH.t + (1 - v) * (CH.h - CH.t - CH.b);
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", `0 0 ${CH.w} ${CH.h}`);
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "Each player's estimated win probability by round");
    const mk = (tag, attrs, parent) => {
      const n = document.createElementNS(ns, tag);
      for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
      (parent || svg).append(n);
      return n;
    };
    const el = (tag, cls, text) => {
      const n = document.createElement(tag);
      if (cls) n.className = cls;
      if (text !== undefined) n.textContent = text;
      return n;
    };
    const grid = mk("g", { class: "grid" });
    const axis = mk("g", { class: "axis" });
    for (const v of [0, 0.5, 1]) {
      mk("line", { x1: CH.l, x2: CH.w - CH.r, y1: y(v), y2: y(v) }, grid);
      const t = mk("text", { x: CH.l - 6, y: y(v) + 3, "text-anchor": "end" }, axis);
      t.textContent = Math.round(v * 100) + "%";
    }
    const step = maxR > 60 ? 20 : 10;
    for (let r = 0; r <= maxR; r += step) {
      const t = mk("text", { x: x(r), y: CH.h - 4, "text-anchor": "middle" }, axis);
      t.textContent = String(r + 1);
    }
    const n = names.length;
    for (let p = 0; p < n; p++) {
      const d = tl.map((pt, k) => `${k ? "L" : "M"}${x(pt.round).toFixed(1)},${y(pt.p[p]).toFixed(1)}`).join("");
      mk("path", { d, class: "series", stroke: `var(--p${p})` });
    }
    const ends = mk("g", { class: "end" });
    // end labels: entrants ending within 8 points share one label line
    const final = tl[tl.length - 1];
    const order = [...Array(n).keys()].sort((a, b) => final.p[b] - final.p[a]);
    const groups = [];
    for (const p of order) {
      const g = groups[groups.length - 1];
      if (g && g.v - final.p[p] < 0.08) g.ps.push(p); else groups.push({ v: final.p[p], ps: [p] });
    }
    for (const g of groups) {
      const t = mk("text", { x: x(final.round) + 5, y: y(g.v) + 3 }, ends);
      t.textContent = g.ps.map((p) => "P" + p).join(" ");
    }
    const now = mk("line", { class: "now", y1: CH.t, y2: CH.h - CH.b });
    const hover = mk("line", { class: "hover-line", y1: CH.t, y2: CH.h - CH.b, visibility: "hidden" });
    const dots = [...Array(n).keys()].map((p) => mk("circle", { r: 4, class: "dot", fill: `var(--p${p})`, visibility: "hidden" }));
    const hit = mk("rect", { x: CH.l, y: 0, width: CH.w - CH.l - CH.r, height: CH.h, fill: "transparent" });
    const nearest = (evt) => {
      const box = svg.getBoundingClientRect();
      const sx = ((evt.clientX - box.left) / box.width) * CH.w;
      let best = tl[0];
      for (const pt of tl) if (Math.abs(x(pt.round) - sx) < Math.abs(x(best.round) - sx)) best = pt;
      return best;
    };
    hit.addEventListener("mousemove", (evt) => {
      const pt = nearest(evt);
      hover.setAttribute("x1", x(pt.round));
      hover.setAttribute("x2", x(pt.round));
      hover.setAttribute("visibility", "visible");
      dots.forEach((c, p) => {
        c.setAttribute("cx", x(pt.round));
        c.setAttribute("cy", y(pt.p[p]));
        c.setAttribute("visibility", "visible");
      });
      const hint = onPick ? ` · ${pickHint || "click to jump"}` : "";
      tooltip.replaceChildren(el("div", "muted small", `Round ${pt.round + 1}${hint}`));
      [...order].sort((a, b) => pt.p[b] - pt.p[a]).forEach((p) => {
        const row = el("div", "tt-row");
        const left = el("span", "");
        left.append(badge(p), document.createTextNode(" " + names[p]));
        row.append(left, el("b", "", Math.round(pt.p[p] * 100) + "%"));
        tooltip.append(row);
      });
      tooltip.hidden = false;
      tooltip.style.left = Math.min(evt.clientX + 14, innerWidth - 270) + "px";
      tooltip.style.top = evt.clientY + 14 + "px";
    });
    hit.addEventListener("mouseleave", () => {
      tooltip.hidden = true;
      hover.setAttribute("visibility", "hidden");
      dots.forEach((c) => c.setAttribute("visibility", "hidden"));
    });
    if (onPick) hit.addEventListener("click", (evt) => onPick(nearest(evt)));
    root.append(svg);
    return {
      setNow(round) {
        const cx = x(round);
        now.setAttribute("x1", cx);
        now.setAttribute("x2", cx);
      },
    };
  }

  window.HandelWinChart = { render };
})();
