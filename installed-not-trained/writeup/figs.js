(() => {
  const A = DATA.alpha, HOST = DATA.host, W = DATA.w, START = DATA.start;
  const L = { hanoi: letters(A.hanoi), rule110: letters(A.rule110), adder: letters(A.adder) };
  const $ = (id) => document.getElementById(id);
  const SVGNS = "http://www.w3.org/2000/svg";
  const set = (e, attrs) => {
    for (const k in attrs || {}) {
      const v = attrs[k];
      if (v == null || v === false) continue;
      if (k === "text") e.textContent = v;
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
      else e.setAttribute(k, v);
    }
    return e;
  };
  const add = (e, kids) => { for (const k of kids.flat(3)) if (k != null && k !== false) e.append(k); return e; };
  const h = (tag, attrs, ...kids) => add(set(document.createElement(tag), attrs), kids);
  const sv = (tag, attrs, ...kids) => add(set(document.createElementNS(SVGNS, tag), attrs), kids);
  const fill = (node, ...kids) => { node.replaceChildren(); return add(node, kids); };
  const fmt = (n) => n.toLocaleString("en-US");
  const letterOf = (name, sym) => L[name].get(symKey(sym[0], sym[1], sym[2]));
  const PEG = "ABC", SCRIPTS = ["Hangul", "Georgian", "Armenian", "Hebrew", "Thai", "Ethiopic", "Tamil", "Devanagari", "Arabic", "Greek", "Cyrillic"];
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  // ---------- tooltip ----------
  const tip = $("tip");
  const showTip = (ev, html) => {
    tip.innerHTML = html; tip.hidden = false;
    const r = tip.getBoundingClientRect(), pad = 12;
    let x = ev.clientX + pad, y = ev.clientY + pad;
    if (x + r.width > innerWidth - 8) x = ev.clientX - r.width - pad;
    if (y + r.height > innerHeight - 8) y = ev.clientY - r.height - pad;
    tip.style.left = Math.max(8, x) + "px"; tip.style.top = Math.max(8, y) + "px";
  };
  const hideTip = () => { tip.hidden = true; };
  const hover = (node, html) => {
    node.addEventListener("pointermove", (ev) => showTip(ev, typeof html === "function" ? html(ev) : html));
    node.addEventListener("pointerleave", hideTip);
    return node;
  };
  const responsive = (box, draw) => {
    let w = 0;
    const go = () => { const nw = Math.round(box.clientWidth); if (nw && nw !== w) { w = nw; box.replaceChildren(draw(w)); } };
    new ResizeObserver(go).observe(box); go();
  };

  // ---------- Hanoi ----------
  const hanoiWords = (sym) => (sym[1] === STOP ? `column ${sym[0]} · end of line` : `disk ${sym[0]} · counter bit ${sym[1][0]} · peg ${PEG[sym[1][1]]} · carry ${sym[2] ? "travels on" : "stops"}`);
  const short = (v) => (v === STOP ? "end" : v[0] + PEG[v[1]]);
  const hcell = (sym, cls) => hover(h("span", { class: "cell " + cls, text: letterOf("hanoi", sym) }), `<b>${letterOf("hanoi", sym)}</b> ${hanoiWords(sym)}`);
  function hanoiRun(n) {
    const first = PROGRAMS.hanoi.first(n), steps = simulate("hanoi", first, 1e7);
    const states = [Array(n).fill(0)], lines = [first.map((s) => ({ sym: s, carryIn: 0 }))];
    let pegs = [], ls = [];
    for (const st of steps) {
      if (st.halt) break;
      ls.push({ sym: st.sym, carryIn: st.carry });
      if (st.sym[1] === STOP) { states.push(pegs); lines.push(ls); pegs = []; ls = []; } else pegs.push(st.sym[1][1]);
    }
    return { first, steps, states, lines };
  }
  function makeBoard(n, cls) {
    const top = 10, dh = 12, base = top + n * dh + 8, H = base + 20;
    const el = sv("svg", { viewBox: `0 0 300 ${H}`, class: "boardsvg", role: "img" });
    el.append(sv("line", { x1: 8, y1: base, x2: 292, y2: base, class: "peg" }));
    [0, 1, 2].forEach((p) => el.append(sv("line", { x1: 50 + p * 100, y1: base, x2: 50 + p * 100, y2: top, class: "peg" }), sv("text", { x: 50 + p * 100, y: base + 14, class: "peg-label", text: PEG[p] })));
    const rects = [];
    for (let d = 1; d <= n; d++) { const w = 18 + d * 9.5; rects.push(sv("rect", { x: -w / 2, y: 0, width: w, height: dh - 2, rx: 4, class: "disk " + cls })); }
    rects.slice().reverse().forEach((r) => el.append(r));
    return { el, set(state, bad) {
      const count = [0, 0, 0];
      for (let d = n; d >= 1; d--) { const p = state[d - 1]; rects[d - 1].style.transform = `translate(${50 + p * 100}px, ${base - (count[p] + 1) * dh + 1}px)`; rects[d - 1].setAttribute("class", "disk " + (d === bad ? "disk-bad" : cls)); count[p]++; }
      el.setAttribute("aria-label", "Pegs " + [0, 1, 2].map((p) => PEG[p] + ": " + (state.map((s, d) => (s === p ? d + 1 : 0)).filter(Boolean).reverse().join(" ") || "empty")).join("; "));
    } };
  }
  const player = (playBtn, labels, tick, ms) => {
    let timer = null;
    const stop = () => { clearInterval(timer); timer = null; playBtn.textContent = labels[0]; };
    const start = () => { playBtn.textContent = labels[1]; timer = setInterval(() => { if (!tick()) stop(); }, ms()); };
    playBtn.addEventListener("click", () => (timer ? stop() : start()));
    return { stop, start, get on() { return !!timer; } };
  };

  // ---------- Figure 1: the hero ----------
  (() => {
    let n = 6, t = 0, D = null;
    const slider = $("hero-t");
    const load = (k) => {
      n = k;
      const m = hanoiRun(n), host = HOST[n], hs = [Array(n).fill(0)];
      for (let i = 0; i < host.legal; i++) { const s = hs[i].slice(); s[host.moves[i][0] - 1] = PEG.indexOf(host.moves[i][2]); hs.push(s); }
      const bh = makeBoard(n, "disk-host"), bp = makeBoard(n, "disk-prog");
      fill($("hero-host"), bh.el); fill($("hero-prog"), bp.el);
      const chips = host.moves.map((mv, i) => h("span", { class: "mv" + (i >= host.legal ? " bad" : ""), text: (i >= host.legal ? "✕ " : "") + `${mv[0]} ${mv[1]}→${mv[2]}` }));
      fill($("hero-host-ribbon"), chips);
      const lines = m.lines.map((ln, i) => h("span", { class: "line" }, ln.map((c) => hcell(c.sym, i === 0 ? "typed" : "run"))));
      fill($("hero-prog-ribbon"), lines);
      D = { m, host, hs, bh, bp, chips, lines, total: m.states.length - 1 };
      slider.max = D.total; t = D.total;
      $("hero-n5").setAttribute("aria-pressed", n === 5); $("hero-n6").setAttribute("aria-pressed", n === 6);
      render();
    };
    const render = () => {
      slider.value = t;
      $("hero-read").textContent = `move ${t} of ${D.total}`;
      const legal = D.host.legal, stuck = t > legal, mv = D.host.moves[legal];
      D.bh.set(D.hs[Math.min(t, legal)], stuck ? mv[0] : 0);
      D.chips.forEach((c, i) => { c.hidden = i >= (stuck ? legal + 1 : t); });
      const hsNode = $("hero-host-status");
      if (stuck) {
        const from = PEG.indexOf(mv[1]), topDisk = D.hs[legal].findIndex((p) => p === from) + 1;
        fill(hsNode, h("span", { class: "no", text: "✕ Illegal move. " }), `It writes "disk ${mv[0]} from ${mv[1]} to ${mv[2]}", but ${topDisk !== mv[0] ? `disk ${mv[0]} is not on top of ${mv[1]}` : "it would land on a smaller disk"}. ${D.total} moves were needed.`);
      } else hsNode.textContent = t === 0 ? "Start." : `${t} legal move${t > 1 ? "s" : ""} so far.`;
      D.bp.set(D.m.states[t]);
      D.lines.forEach((ln, i) => { ln.hidden = i > t; ln.classList.toggle("cur", i === t && t > 0); });
      fill($("hero-prog-status"), t === D.total ? h("span", { class: "ok", text: "✓ Solved. " }) : null, t === D.total ? `${D.total} moves, ${fmt(D.total * (n + 1) + n + 1)} tokens, then it halts.` : t === 0 ? "The grey line is typed by a person." : `Move ${t}: one line of tape per move.`);
    };
    const P = player($("hero-play"), ["Replay", "Pause"], () => { t++; render(); return t < D.total; }, () => (n === 6 ? 95 : 150));
    $("hero-play").addEventListener("click", () => { if (P.on && t >= D.total) { t = 0; render(); } });
    slider.addEventListener("input", () => { P.stop(); t = +slider.value; render(); });
    $("hero-n5").addEventListener("click", () => { P.stop(); load(5); });
    $("hero-n6").addEventListener("click", () => { P.stop(); load(6); });
    load(6);
    if (!still) setTimeout(() => { if (!P.on && t === D.total) { t = 0; render(); P.start(); } }, 1400);
  })();

  // ---------- Figure 2: two loops ----------
  (() => {
    const g = sv("svg", { class: "diagram", viewBox: "0 0 820 284", role: "img", "aria-label": "A looped block repeats over depth; a pretrained model repeats over emitted tokens." });
    const mk = (id, cls) => sv("marker", { id, markerWidth: 8, markerHeight: 8, refX: 7, refY: 4, orient: "auto" }, sv("path", { d: "M0,0 L8,4 L0,8 z", class: cls }));
    g.append(sv("defs", {}, mk("l-a", "head"), mk("l-p", "head-prog")));
    // left: one block, looped
    g.append(sv("text", { x: 20, y: 22, class: "t-strong", text: "A network written for the task" }),
      sv("rect", { x: 70, y: 206, width: 190, height: 30, rx: 6, class: "box" }), sv("text", { x: 165, y: 225, "text-anchor": "middle", text: "state, held inside" }),
      sv("rect", { x: 70, y: 112, width: 190, height: 38, rx: 6, class: "box-prog" }), sv("text", { x: 165, y: 135, "text-anchor": "middle", class: "t-strong", text: "one written block" }),
      sv("path", { d: "M165 206 L165 156", class: "wire", "marker-end": "url(#l-a)" }),
      sv("path", { d: "M260 131 C330 131 330 221 266 221", class: "wire-prog", "marker-end": "url(#l-p)" }),
      sv("text", { x: 326, y: 172, text: "as many" }), sv("text", { x: 326, y: 188, text: "times as" }), sv("text", { x: 326, y: 204, text: "needed" }),
      sv("text", { x: 70, y: 268, text: "Loop over depth." }),
      sv("line", { x1: 418, y1: 10, x2: 418, y2: 274, style: "stroke:var(--rule)" }),
      sv("text", { x: 444, y: 22, class: "t-strong", text: "A pretrained language model" }));
    // right: 32 thin layers above a row of tokens; the token it writes comes back in
    const x0 = 500, w = 180;
    for (let l = 0; l < 32; l++) g.append(sv("rect", { x: x0, y: 186 - l * 3.4, width: w, height: 2.4, rx: 1, class: l === 0 ? "sq-prog" : "", style: l === 0 ? "" : "fill:var(--axis)" }));
    g.append(sv("text", { x: x0 - 10, y: 190, "text-anchor": "end", text: "layer 0" }), sv("text", { x: x0 - 10, y: 86, "text-anchor": "end", text: "layer 31" }),
      sv("path", { d: `M${x0 + w / 2} 76 L${x0 + w / 2} 62`, class: "wire", "marker-end": "url(#l-a)" }),
      sv("text", { x: x0 + w / 2, y: 52, "text-anchor": "middle", text: "next token" }));
    ["령", "ღ", "ք", "ש", "랑"].forEach((c, i) => g.append(sv("rect", { x: x0 + i * 34, y: 206, width: 30, height: 30, rx: 5, class: i === 4 ? "box-prog" : "box" }), sv("text", { x: x0 + i * 34 + 15, y: 226, "text-anchor": "middle", style: "font-family:var(--tape);font-size:14px;fill:var(--ink)", text: c })));
    g.append(sv("path", { d: `M${x0 + w / 2 + 40} 48 C${x0 + 240} 48 ${x0 + 240} 221 ${x0 + 4 * 34 + 36} 221`, class: "wire-prog", "marker-end": "url(#l-p)" }),
      sv("text", { x: x0 + 236, y: 128, text: "written," }), sv("text", { x: x0 + 236, y: 144, text: "then read" }),
      sv("text", { x: x0, y: 268, text: "Loop over tokens. The text is the state." }));
    $("loop-dia").append(g);
  })();

  // ---------- Figure 3: Hanoi is counting ----------
  (() => {
    const n = 4, R = hanoiRun(n), B = makeBoard(n, "disk-prog");
    let t = 6;
    fill($("count-board"), B.el);
    const rows = $("count-rows"), cells = [];
    R.lines.forEach((ln, k) => {
      const body = ln.filter((c) => c.sym[1] !== STOP);
      const moved = body.findIndex((c) => c.carryIn && c.sym[1][0] === 1);
      const num = h("span", { class: "n", text: k }), bits = h("span", { class: "bitsrow" }, body.map((c, j) => h("span", { class: "cb" + (c.sym[1][0] ? " one" : "") + (k && c.carryIn ? " touched" : "") + (j === moved ? " stop" : ""), text: c.sym[1][0] })));
      const what = h("span", { class: "what", text: k === 0 ? "start" : `disk ${moved + 1}: ${PEG[R.states[k - 1][moved]]} → ${PEG[R.states[k][moved]]}` });
      [num, bits, what].forEach((e) => e.addEventListener("click", () => { t = k; render(); }));
      rows.append(num, bits, what);
      cells.push([num, bits, what, moved]);
    });
    const render = () => {
      $("count-t").value = t;
      $("count-read").textContent = `move ${t} of 15`;
      cells.forEach(([a, b, c], k) => [a, b, c].forEach((e) => e.classList.toggle("sel", k === t)));
      B.set(R.states[t]);
      const m = cells[t][3];
      $("count-status").textContent = t === 0 ? "All four disks on A." : `The carry clears ${m} one${m === 1 ? "" : "s"} and stops at column ${m + 1}, so disk ${m + 1} moves.`;
    };
    $("count-prev").addEventListener("click", () => { t = Math.max(0, t - 1); render(); });
    $("count-next").addEventListener("click", () => { t = Math.min(15, t + 1); render(); });
    $("count-t").addEventListener("input", (e) => { t = +e.target.value; render(); });
    render();
  })();

  // ---------- Figure 4: the alphabet ----------
  (() => {
    const R = hanoiRun(6), ln = R.lines[23];
    fill($("alpha-line"), h("div", { class: "decoded" }, ln.map((c) => h("span", { class: "item" }, hcell(c.sym, "run"),
      h("span", { class: "l1", text: c.sym[1] === STOP ? "end" : `disk ${c.sym[0]}` }),
      h("span", { class: "l2", text: c.sym[1] === STOP ? "" : `bit ${c.sym[1][0]}` }),
      h("span", { class: "l2", text: c.sym[1] === STOP ? "" : `peg ${PEG[c.sym[1][1]]}` })))));
    const kinds = [];
    for (const carry of [0, 1]) for (const b of [0, 1]) for (const p of [0, 1, 2]) if (!(b && carry)) kinds.push([[b, p], carry, `bit ${b} · peg ${PEG[p]}${carry ? " · carry on" : ""}`]);
    kinds.push([STOP, 0, "end of line"]);
    const t = $("alpha-table");
    t.append(h("tr", {}, h("th"), SCRIPTS.map((s, j) => h("th", {}, s, h("br"), j < 10 ? `disk ${j + 1}` : "end only"))));
    kinds.forEach(([sym, carry, label]) => t.append(h("tr", {}, h("th", { class: "rowh", text: label }), SCRIPTS.map((_, j) => {
      const key = [j + 1, sym, carry];
      return h("td", {}, L.hanoi.has(symKey(...key)) ? hcell(key, "") : h("span", { class: "cell none" }));
    }))));
  })();

  // ---------- Figure 5: inside the head, from its real weights ----------
  (() => {
    const N = A.hanoi.length, HALT = N, OPENI = N + 1;
    const idx = new Map(A.hanoi.map(([c, s, k], i) => [symKey(c, s, k), i]));
    const R = hanoiRun(3), typed = [OPENI].concat(R.first.map((s) => idx.get(symKey(...s))));
    const run = headRun(W.after, W, typed, HALT, 200);
    const cellsAll = R.first.map((s) => ({ sym: s, typed: true })).concat(R.steps.map((s) => (s.halt ? { halt: true } : { sym: s.sym })));
    const steps = R.steps.length;
    let i = 9;
    const slider = $("head-t");
    slider.max = steps;
    const cellBox = (c, cls) => h("span", { style: "display:inline-flex;flex-direction:column;align-items:center;gap:2px" },
      c.halt ? h("span", { class: "cell " + cls, text: A.halt }) : hcell(c.sym, cls), h("span", { style: "font:500 0.6875rem var(--mono);color:var(--ink-3)", text: c.halt ? "halt" : short(c.sym[1]) + (c.sym[2] ? "+" : "") }));
    const chips = (list) => list.filter(Boolean).map((c) => h("span", { class: "chip", text: c }));
    const stage = (num, title, ...rows) => [h("span", { class: "badge", text: num }), h("div", { class: "stage" }, h("b", { text: title }), rows)];
    const squares = (weights, ask) => h("div", { class: "row" }, weights.map((wgt, s) => h("span", { class: "sq" + (wgt > 0.3 ? (s === ask ? " ask" : " on") : ""), text: s + 1 })));
    let markers = [];
    const render = () => {
      slider.value = i;
      $("head-read").textContent = `token ${i} of ${steps}`;
      const cur = 3 + i, cells = cellsAll.slice(0, cur + 1), tr = run.trace[cur + 1], nxt = i < steps ? R.steps[i] : null;
      let readIdx = -1;
      if (nxt) for (let j = cur; j >= 0; j--) if (cells[j].sym && cells[j].sym[0] === nxt.readCol) { readIdx = j; break; }
      const rows = [[]];
      cells.forEach((c, j) => { rows[rows.length - 1].push(cellBox(c, (c.typed ? "typed" : "run") + (j === cur ? " now" : "") + (j === readIdx ? " read" : ""))); if (c.sym && c.sym[1] === STOP) rows.push([]); });
      if (nxt) rows[rows.length - 1].push(h("span", { style: "display:inline-flex;flex-direction:column;align-items:center;gap:2px" }, h("span", { class: "cell ghost", text: nxt.halt ? A.halt : letterOf("hanoi", nxt.sym) }), h("span", { style: "font:500 0.6875rem var(--mono);color:var(--ink-3)", text: "next" })));
      fill($("head-tape"), rows.filter((r) => r.length).map((r) => h("div", { class: "tape", style: "flex-wrap:nowrap;gap:6px" }, r)));
      const pipe = $("head-pipe"), c = cells[cur];
      if (c.halt || !nxt) { fill(pipe, h("span"), h("div", { class: "stage" }, h("b", { text: "Halted" }), "The carry reached the end of the line: every move is done. The halt symbol is an ordinary token, so the head goes quiet.")); }
      else {
        const open = tr.gate.map((gv) => gv > 1), hit = tr.coef.map((v) => Math.abs(v) > 1);
        const top = tr.scores.map((v, t) => [v, t]).sort((a, b) => b[0] - a[0]);
        fill(pipe,
          stage(1, "Key: which slot it writes", squares(tr.k), h("div", { class: "row" }, `slot ${c.sym[0]}, the symbol's own column`)),
          stage(2, "Value: what goes in", h("div", { class: "row" }, chips([c.sym[1] === STOP ? "end of line" : `bit ${c.sym[1][0]}`, c.sym[1] === STOP ? null : `peg ${PEG[c.sym[1][1]]}`]), "replaces last line's entry")),
          stage(3, "Query: which slot it reads", squares(tr.q, nxt.readCol - 1), h("div", { class: "row" }, `slot ${nxt.readCol} holds`, chips([nxt.old === STOP ? "end of line" : `bit ${nxt.old[0]}, peg ${PEG[nxt.old[1]]}`]))),
          stage(4, "Gate: one channel in 136", h("div", { class: "chan" }, tr.gate.map((_, k) => h("i", { class: hit[k] ? "hit" : open[k] ? "open" : "" }))), h("div", { class: "row" }, `${open.filter(Boolean).length} open for column ${nxt.readCol}, carry ${nxt.carry}; one is non-empty`)),
          stage(5, "Output: the table row", h("div", { class: "row" }, h("span", { class: "cell small ghost", text: nxt.halt ? A.halt : letterOf("hanoi", nxt.sym) }), `written ${fmt(Math.round(tr.strength / 100) * 100)} long; runner-up ${(top[1][0] / top[0][0]).toFixed(2)} of that`)));
      }
      markers.forEach(([m, cw]) => { m.hidden = !!c.halt; if (!c.halt) m.style.left = idx.get(symKey(...c.sym)) * cw + "px"; });
    };
    // weight maps: each row by what it reads on each symbol
    const CW = 2;
    const maps = [["1", "Key rows", "k", 11, 8, 20, false], ["3", "Query rows", "q", 11, 8, 20, false], ["2", "Value rows", "v", 136, 2, 20, false], ["4", "Gate rows", "z", 136, 2, 20, false], ["5", "Output, per channel", "out", 136, 2, 0, true]];
    const outMax = Math.max(...W.after.out.flat().map(Math.abs));
    let state = "after";
    const canv = [];
    const paint = () => {
      const pos = css("--prog"), neg = css("--neg");
      canv.forEach(({ cv, key, nr, chh, max, tr }) => {
        const M = W[state][key], cols = tr ? M.length : M[0].length, dpr = Math.min(2, devicePixelRatio || 1), ctx = cv.getContext("2d");
        cv.width = cols * CW * dpr; cv.height = nr * chh * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, cols * CW, nr * chh);
        const mx = max || outMax;
        for (let r = 0; r < nr; r++) for (let c2 = 0; c2 < cols; c2++) {
          const v = tr ? M[c2][r] : M[r][c2], a = Math.min(1, Math.abs(v) / mx);
          if (a < 0.04) continue;
          ctx.globalAlpha = v > 0 ? a : a * 0.42; ctx.fillStyle = v > 0 ? pos : neg; ctx.fillRect(c2 * CW, r * chh, CW, chh);
        }
        ctx.globalAlpha = 1;
      });
      $("heat-sub").textContent = state === "after" ? "What each row of the head reads on each symbol, with the program installed" : "The same rows as the model shipped, on the same colour scale";
    };
    const holder = $("head-heats");
    const symWords = (t) => (t < N ? `${A.hanoi[t][3]} ${hanoiWords(A.hanoi[t])}` : t === HALT ? "the halt symbol" : "the opening token");
    const chanWords = (r) => (W.meta[r] === "pedestal" ? "pedestal channel" : `channel for column ${W.meta[r][0]}, carry ${W.meta[r][1]}, contents ${W.meta[r][2] === STOP ? "end" : W.meta[r][2][0] + PEG[W.meta[r][2][1]]}`);
    maps.forEach(([num, title, key, nr, chh, max, tr]) => {
      const cols = tr ? W.after[key].length : W.after[key][0].length;
      const cv = h("canvas", { style: `width:${cols * CW}px;height:${nr * chh}px`, role: "img", "aria-label": title });
      const mark = h("span", { class: "mark", style: `top:1.6rem;height:${nr * chh}px` });
      hover(cv, (ev) => {
        const b = cv.getBoundingClientRect(), c2 = Math.max(0, Math.min(cols - 1, Math.floor((ev.clientX - b.left) / CW))), r = Math.max(0, Math.min(nr - 1, Math.floor((ev.clientY - b.top) / chh)));
        const v = tr ? W[state][key][c2][r] : W[state][key][r][c2];
        return `<b>${nr === 11 ? "column " + (r + 1) + " slot" : chanWords(r)}</b><br>${tr ? "pull toward " : "reads on "}${symWords(c2)}: <b>${v.toFixed(1)}</b>`;
      });
      const box = h("div", { class: "heat" }, h("span", { class: "hl" }, h("span", { class: "badge", text: num }), title), cv, mark);
      if (key === "k") holder.append(h("div", { class: "heatcol", id: "heat-kq" }, box)); else if (key === "q") $("heat-kq").append(box); else holder.append(box);
      canv.push({ cv, key, nr, chh, max, tr });
      markers.push([mark, CW]);
    });
    const setState = (s) => { state = s; $("heat-before").setAttribute("aria-pressed", s === "before"); $("heat-after").setAttribute("aria-pressed", s === "after"); paint(); };
    $("heat-before").addEventListener("click", () => setState("before"));
    $("heat-after").addEventListener("click", () => setState("after"));
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", paint);
    new MutationObserver(paint).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    const P = player($("head-play"), ["Play", "Pause"], () => { i = i >= steps ? 0 : i + 1; render(); return i < steps; }, () => 700);
    const go = (k) => { P.stop(); i = Math.max(0, Math.min(steps, k)); render(); };
    $("head-prev").addEventListener("click", () => go(i - 1));
    $("head-next").addEventListener("click", () => go(i + 1));
    slider.addEventListener("input", () => go(+slider.value));
    paint(); render();
  })();

  // ---------- Figure 7: three programs ----------
  (() => {
    const body = $("prog-body");
    const views = {
      hanoi() {
        let n = 4, t = 5, R = hanoiRun(n), B = makeBoard(n, "disk-prog");
        const disks = h("input", { type: "range", id: "prog-disks", min: 1, max: 8, value: n, "aria-label": "Disks", style: "flex:0 1 9rem" });
        const move = h("input", { type: "range", id: "prog-move", min: 0, max: R.states.length - 1, value: t, "aria-label": "Move" });
        const read = h("span", { class: "readout" }), pegs = h("div", {}, B.el), tape = h("div", { class: "tape-lines" });
        const draw = () => {
          read.textContent = `${n} disk${n > 1 ? "s" : ""} · move ${fmt(t)} of ${fmt(R.states.length - 1)}`;
          B.set(R.states[t]);
          const from = Math.max(0, t - 5);
          fill(tape, R.lines.slice(from, t + 1).map((ln, k) => h("div", { class: "tape", style: "flex-wrap:nowrap" }, ln.map((c) => hcell(c.sym, "small " + (from + k === 0 ? "typed" : "run"))))));
        };
        disks.addEventListener("input", () => { n = +disks.value; R = hanoiRun(n); B = makeBoard(n, "disk-prog"); fill(pegs, B.el); move.max = R.states.length - 1; t = Math.min(t, R.states.length - 1); move.value = t; draw(); });
        move.addEventListener("input", () => { t = +move.value; draw(); });
        draw();
        return [h("div", { class: "controls" }, h("span", { class: "readout", text: "disks" }), disks, h("span", { class: "readout", text: "move" }), move, read),
          h("div", { class: "boards" }, h("div", { class: "board" }, pegs), h("div", { class: "board" }, h("h4", { text: "Tape, latest line last" }), tape))];
      },
      rule110() {
        const bits = [0, 0, 0, 1, 1, 0, 1, 1, 1, 1];
        let showLetters = false;
        const GEN = 16, grid = h("div", { class: "grid110", style: "grid-template-columns:repeat(10,1.5rem)" });
        const toggle = h("button", { class: "btn", "aria-pressed": "false", text: "Show the tape letters" });
        const draw = () => {
          const first = PROGRAMS.rule110.first(bits), steps = simulate("rule110", first, GEN * 11);
          const cells = first.slice(0, 10).map((s, j) => {
            const g = h("button", { class: "g start" + (s[1] ? " on" : ""), id: "r110-" + j, "aria-label": `Start cell ${j + 1}`, style: "border:0;padding:0", text: showLetters ? letterOf("rule110", s) : "" });
            g.setAttribute("aria-pressed", !!s[1]);
            g.addEventListener("click", () => { bits[j] ^= 1; draw(); });
            return g;
          });
          steps.forEach((st) => { if (st.sym[1] !== STOP) cells.push(hover(h("div", { class: "g" + (st.sym[1] ? " on" : ""), text: showLetters ? letterOf("rule110", st.sym) : "" }), `<b>${letterOf("rule110", st.sym)}</b> column ${st.sym[0]} · cell ${st.sym[1]} · remembers the two cells to its left: ${st.sym[2].join(", ")}`)); });
          fill(grid, cells);
        };
        toggle.addEventListener("click", () => { showLetters = !showLetters; toggle.setAttribute("aria-pressed", showLetters); draw(); });
        draw();
        return [h("div", { class: "controls" }, h("span", { class: "readout", text: "top row: the start, tap to change" }), toggle), h("div", { class: "table-scroll" }, grid)];
      },
      adder() {
        let a = 733, b = 435;
        const out = h("div");
        const row = (name) => h("span", { class: "row" }, Array.from({ length: 10 }, (_, k) => { const btn = h("button", { class: "bit", id: `add-${name}-${9 - k}`, "aria-label": `${name} bit ${9 - k}` }); btn.dataset.j = 9 - k; return btn; }));
        const ra = row("a"), rb = row("b");
        const draw = () => {
          [[ra, a], [rb, b]].forEach(([r, v]) => r.querySelectorAll("button").forEach((btn) => { const on = (v >> +btn.dataset.j) & 1; btn.textContent = on; btn.setAttribute("aria-pressed", !!on); }));
          const first = PROGRAMS.adder.first(a, b, 10), steps = simulate("adder", first, 100);
          let sum = 0;
          steps.forEach((st, j) => { if (!st.halt) sum += st.sym[1][1] << j; });
          const cell = (s, cls) => h("span", { class: "cell small " + cls, text: s });
          fill(out, h("div", { class: "legend" }, h("span", {}, h("span", { class: "cell small typed" }), "typed: one symbol per pair of bits, lowest first"), h("span", {}, h("span", { class: "cell small run" }), "written by the model")),
            h("div", { class: "tape-lines" }, h("div", { class: "tape", style: "flex-wrap:nowrap" }, first.map((s) => cell(letterOf("adder", s), "typed"))), h("div", { class: "tape", style: "flex-wrap:nowrap" }, steps.map((st) => cell(st.halt ? A.halt : letterOf("adder", st.sym), "run")))),
            h("div", { class: "sum", text: `${a.toString(2).padStart(10, "0")} + ${b.toString(2).padStart(10, "0")} = ${sum.toString(2)}   (${fmt(a)} + ${fmt(b)} = ${fmt(sum)})` }));
        };
        ra.addEventListener("click", (e) => { if (e.target.dataset.j) { a ^= 1 << +e.target.dataset.j; draw(); } });
        rb.addEventListener("click", (e) => { if (e.target.dataset.j) { b ^= 1 << +e.target.dataset.j; draw(); } });
        draw();
        return [h("div", { class: "bits" }, ra, "+", rb), out];
      },
    };
    const show = (name) => { document.querySelectorAll("#fig-progs [data-prog]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.prog === name)); fill(body, views[name]()); };
    document.querySelectorAll("#fig-progs [data-prog]").forEach((b) => b.addEventListener("click", () => show(b.dataset.prog)));
    show("hanoi");
  })();

  // ---------- charts ----------
  function bars(box, rows, o) {
    responsive(box, (Wd) => {
      const padR = 64, x0 = 1, x1 = Wd - padR, rowH = 44, top = o.ref ? 22 : 6, H = top + rows.length * rowH + 24;
      const x = (v) => x0 + (x1 - x0) * (v / o.max);
      const g = sv("svg", { class: "chart", viewBox: `0 0 ${Wd} ${H}`, width: Wd, height: H, role: "img", "aria-label": o.label });
      o.ticks.forEach((t) => g.append(sv("line", { class: t === 0 ? "base" : "grid", x1: x(t), x2: x(t), y1: top, y2: H - 22 }), sv("text", { class: "tick", x: x(t), y: H - 6, "text-anchor": t === 0 ? "start" : "middle", text: o.fmt(t) })));
      if (o.ref) g.append(sv("line", { class: "ref", x1: x(o.ref.value), x2: x(o.ref.value), y1: top - 6, y2: H - 22 }), sv("text", { class: "tick", x: x(o.ref.value) + 5, y: top - 8, text: o.ref.label }));
      rows.forEach((r, i) => {
        const y = top + i * rowH, w = Math.max(2, x(r.value) - x0);
        g.append(sv("text", { class: "lab", x: x0, y: y + 14 }, r.label, r.sub ? sv("tspan", { class: "tick", dx: 8, text: r.sub }) : null),
          sv("path", { class: r.cls, d: `M${x0},${y + 21} h${Math.max(0, w - 4)} a4,4 0 0 1 4,4 v6 a4,4 0 0 1 -4,4 h${-Math.max(0, w - 4)} z` }),
          sv("text", { class: "val", x: x0 + w + 7, y: y + 32, text: o.val(r.value) }),
          hover(sv("rect", { class: "hit", x: 0, y, width: Wd, height: rowH }), `<b>${r.label}</b><br>${o.tip(r)}`));
      });
      return g;
    });
  }
  // lines over the layers, with a crosshair
  function lines(box, series, o) {
    responsive(box, (Wd) => {
      const H = 230, x0 = 40, x1 = Wd - 12, top = 12, bot = H - 28, n = series[0].values.length;
      const x = (k) => x0 + (x1 - x0) * (k / (n - 1));
      const y = (v) => (o.log ? top + (bot - top) * ((Math.log10(o.max) - Math.log10(Math.max(v, o.min))) / (Math.log10(o.max) - Math.log10(o.min))) : top + (bot - top) * ((o.max - v) / (o.max - o.min)));
      const g = sv("svg", { class: "chart", viewBox: `0 0 ${Wd} ${H}`, width: Wd, height: H, role: "img", "aria-label": o.label });
      o.yticks.forEach(([v, s]) => g.append(sv("line", { class: "grid", x1: x0, x2: x1, y1: y(v), y2: y(v) }), sv("text", { class: "tick", x: x0 - 7, y: y(v) + 4, "text-anchor": "end", text: s })));
      o.xticks.forEach(([k, s]) => g.append(sv("text", { class: "tick", x: x(k), y: H - 8, "text-anchor": "middle", text: s })));
      series.forEach((s) => g.append(sv("polyline", { class: "ln " + s.stroke, points: s.values.map((v, k) => `${x(k)},${y(v)}`).join(" ") })));
      series.forEach((s) => { const k = s.at ?? n - 1; g.append(sv("text", { class: "lab", x: x(k) + (s.dx ?? -6), y: y(s.values[k]) + (s.dy ?? -8), "text-anchor": s.anchor ?? "end", text: s.name })); });
      const cross = sv("line", { class: "cross", y1: top, y2: bot, x1: -9, x2: -9 }), dots = series.map((s) => sv("circle", { class: s.fill + " ring", r: 5, cx: -9, cy: -9 }));
      g.append(cross, dots);
      const hit = sv("rect", { class: "hit", x: x0, y: 0, width: x1 - x0, height: H });
      hit.addEventListener("pointermove", (ev) => {
        const b = hit.getBoundingClientRect(), k = Math.max(0, Math.min(n - 1, Math.round(((ev.clientX - b.left) / b.width) * (n - 1))));
        cross.setAttribute("x1", x(k)); cross.setAttribute("x2", x(k));
        dots.forEach((d, j) => { d.setAttribute("cx", x(k)); d.setAttribute("cy", y(series[j].values[k])); });
        showTip(ev, `<b>${o.xname(k)}</b><br>` + series.map((s) => `${s.name}: <b>${o.vfmt(s.values[k])}</b>`).join("<br>"));
      });
      hit.addEventListener("pointerleave", () => { hideTip(); cross.setAttribute("x1", -9); cross.setAttribute("x2", -9); dots.forEach((d) => d.setAttribute("cx", -9)); });
      g.append(hit);
      return g;
    });
  }
  const swatch = (v, t) => h("span", {}, h("span", { class: "swatch", style: `background:var(--${v})` }), t);
  const kl = (v) => v.toFixed(4).replace(/0+$/, "").replace(/\.$/, "");

  // ---------- cost on unrelated text ----------
  (() => {
    const NC = DATA.night.cost, NM = DATA.night.multi;
    const defs = [["head deleted (first head)", "One head deleted, nothing installed", "c-ink"], ["hanoi patch", "Hanoi patch", "c-prog"], ["head deleted (both heads)", "Two heads deleted, nothing installed", "c-ink"],
      ["hanoi + rule 110 patches", "Hanoi and Rule 110 patches", "c-prog"], ["launchable: hanoi", "Launchable build, Hanoi", "c-late"], ["launchable: hanoi + rule 110", "Launchable build, Hanoi and Rule 110", "c-late"]];
    const rowsOf = (get) => defs.filter(([k]) => get(k)).map(([k, label, cls]) => ({ label, cls, value: get(k).kl, agree: (get(k).agree * 100).toFixed(1) }));
    const axis = (rows) => { const m = Math.max(...rows.map((r) => r.value)), step = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5].find((s) => m / s <= 5), n = Math.ceil(m / step); return { max: n * step, ticks: Array.from({ length: n + 1 }, (_, i) => +(i * step).toFixed(4)) }; };
    $("fig-cost").querySelector(".fig-body").prepend(h("div", { class: "legend" }, swatch("prog", "the patch"), swatch("late", "the launchable build"), swatch("ink-3", "nothing installed")));
    const draw = (id, rows, where) => bars($(id), rows, { ...axis(rows), fmt: kl, val: (v) => v.toFixed(4), tip: (r) => `average KL ${r.value.toFixed(4)}; top choice agrees ${r.agree}% of the time, ${where}`, label: "Cost " + where });
    draw("cost-en", rowsOf((k) => NC.summary[k] && NC.summary[k].all), "on English prose and code");
    if (NM) draw("cost-ml", rowsOf((k) => NM.builds[k]), "on Wikipedia text in the twelve scripts");
    const same = defs.filter(([k]) => NC.continuations[k]).map(([k, label, cls]) => ({ label, cls, value: NC.continuations[k].identical, first: NC.continuations[k].mean_first_difference }));
    bars($("cost-same"), same, { max: 100, ticks: [0, 25, 50, 75, 100], fmt: (t) => t, val: (v) => v + " of 100", tip: (r) => `${r.value} of 100 continuations identical to the unmodified model's; the first differing token comes at position ${r.first.toFixed(0)} of 36 on average`, label: "Identical free continuations out of 100" });
    const C = W.continuations, box = $("cost-cont"), nl = (t) => t.replace(/\n+ */g, " ↵ ");
    W.prompts.forEach((p, k) => {
      const base = C.host[k];
      const ver = (who, cls, name, sw) => {
        const toks = C[who][k];
        let d = toks.findIndex((t, j) => t !== base[j]);
        if (d < 0) return [h("span", { class: "who" }, h("span", { class: "swatch", style: `background:var(--${sw})` }), name), h("span", { class: "txt same", text: "identical, all 36 tokens" })];
        return [h("span", { class: "who" }, h("span", { class: "swatch", style: `background:var(--${sw})` }), name), h("span", { class: "txt" }, h("span", { class: "same", text: (d ? "… " : "") + nl(toks.slice(Math.max(0, d - 4), d).join("")) }), h("span", { class: "diff " + cls, text: nl(toks.slice(d).join("")) }))];
      };
      box.append(h("div", { class: "cont" }, h("span", { class: "who" }, h("span", { class: "swatch", style: "background:var(--host)" }), "as shipped"), h("span", { class: "txt" }, h("b", { text: nl(p) }), nl(base.join(""))), ver("patch", "", "patch", "prog"), ver("late", "l", "launchable", "late")));
    });
  })();

  // ---------- Figure 9: why it cannot launch ----------
  (() => {
    const R = hanoiRun(3), box = $("blind-tr");
    const lt = (s) => h("span", { class: "cell small hostw", text: s }), open = () => h("span", { class: "tok", text: "open" });
    const row = (sw, name, out, verdict, ok) => h("div", { class: "tr" }, h("span", { class: "who" }, h("span", { class: "swatch", style: `background:var(--${sw})` }), name), h("span", { class: "out" }, out), h("span", { class: "verdict" }, h("span", { class: "mark " + (ok ? "y" : "n"), text: ok ? "✓ " : "✕ " }), verdict));
    const firstL = R.lines[0].map((c) => letterOf("hanoi", c.sym));
    const u = START.find((r) => r.host === "unedited").then.replace("<|quad_start|>", ""), p = START.find((r) => r.host === "layer-0 patch").then.replace("<|quad_start|>", "").split("\n")[0];
    box.append(
      row("host", "As shipped", [open(), [...u].map(lt), h("span", { class: "tok", text: "…" })], "Right call, then it invents a run that is not the solution.", false),
      row("prog", "With the patch", [open(), [...p].map(lt), h("span", { class: "tok", text: "stops" })], "Three letters of a four-letter start line. The program never starts.", false),
      row("late", "Launchable build", [open(), firstL.map(lt), R.steps.map((s) => h("span", { class: "cell small late", text: s.halt ? A.halt : letterOf("hanoi", s.sym) })), h("span", { class: "tok", text: "Done." })], "Right call, the program runs all seven moves and halts, the model carries on.", true));
    const Lr = W.layers, xn = (k) => (k === 0 ? "embedding" : k === 32 ? "after the final norm" : `after layer ${k - 1}`);
    lines($("blind-cos"), [{ name: "patch", stroke: "s-prog", fill: "c-prog", values: Lr.launch.patch, at: 14, dy: -8, anchor: "middle", dx: 0 }, { name: "launchable build", stroke: "s-late", fill: "c-late", values: Lr.launch.late, at: 14, dy: 18, anchor: "middle", dx: 0 }],
      { min: -0.1, max: 1.05, yticks: [[0, "0"], [0.5, "0.5"], [1, "1"]], xticks: [[0, "in"], [8, "7"], [16, "15"], [24, "23"], [32, "out"]], xname: xn, vfmt: (v) => v.toFixed(2), label: "Similarity of the launch token to the unmodified model, by layer" });
    const cut = (a) => a.slice(1, 32);
    lines($("blind-norm"), [{ name: "patch", stroke: "s-prog", fill: "c-prog", values: cut(Lr.norm.patch), at: 15, dy: -8, anchor: "middle", dx: 0 }, { name: "as shipped", stroke: "s-host", fill: "c-host", values: cut(Lr.norm.host), at: 8, dy: 18, anchor: "middle", dx: 0 }, { name: "launchable", stroke: "s-late", fill: "c-late", values: cut(Lr.norm.late), at: 30, dy: -10, anchor: "end", dx: 0 }],
      { log: true, min: 1, max: 1e5, yticks: [[1, "1"], [10, "10"], [100, "100"], [1000, "1K"], [10000, "10K"]], xticks: [[0, "0"], [7, "7"], [15, "15"], [23, "23"], [30, "30"]], xname: (k) => `after layer ${k}`, vfmt: (v) => fmt(Math.round(v * 10) / 10), label: "Length of the residual stream at the launch token, by layer" });
  })();

  // ---------- Figure 10: the two designs, and the announcer ----------
  (() => {
    const g = sv("svg", { class: "diagram", viewBox: "0 0 840 300", role: "img", "aria-label": "Left: a loud write at layer 0 hides the token from every layer above. Right: a quiet write crosses the layers on reserved directions and is announced at layer 31." });
    const tower = (x, title, loud) => {
      g.append(sv("text", { x, y: 20, class: "t-strong", text: title }));
      for (let l = 0; l < 32; l++) {
        const y = 262 - l * 7;
        let st = "fill:var(--card)";
        if (loud) st = l === 0 ? "fill:var(--prog)" : "fill:var(--prog-wash)";
        else if (l === 0 || l === 31) st = "fill:var(--late)"; else if (l === 29 || l === 30) st = "fill:var(--late-wash)";
        g.append(sv("rect", { x, y, width: 190, height: 5.4, rx: 1.5, style: st }));
      }
      g.append(sv("text", { x: x - 8, y: 268, "text-anchor": "end", class: "tower-lab", text: "0" }), sv("text", { x: x - 8, y: 51, "text-anchor": "end", class: "tower-lab", text: "31" }), sv("text", { x: x - 8, y: 160, "text-anchor": "end", class: "tower-lab", text: "layer" }));
    };
    tower(60, "The patch: a loud write", true);
    g.append(sv("text", { x: 262, y: 266, text: "writes the next symbol," }), sv("text", { x: 262, y: 282, text: "20,000 long" }),
      sv("text", { x: 262, y: 150, text: "every layer above sees" }), sv("text", { x: 262, y: 166, text: "only that write" }),
      sv("text", { x: 262, y: 52, text: "output decided," }), sv("text", { x: 262, y: 68, text: "token hidden" }),
      sv("line", { x1: 420, y1: 8, x2: 420, y2: 292, style: "stroke:var(--rule)" }));
    tower(470, "Launchable: a quiet write", false);
    g.append(sv("rect", { x: 652, y: 45, width: 5, height: 222, rx: 2, style: "fill:var(--late)" }),
      sv("text", { x: 672, y: 266, text: "writes an index" }), sv("text", { x: 672, y: 282, text: "and 0.5" }),
      sv("text", { x: 672, y: 150, text: "reserved directions," }), sv("text", { x: 672, y: 166, text: "kept clear by every layer" }),
      sv("text", { x: 672, y: 70, text: "29, 30: relays" }), sv("text", { x: 672, y: 52, class: "t-strong", text: "31: announces" }));
    $("quiet-dia").append(g);

    const T = W.table, sig = (v) => v / (1 + Math.exp(-v));
    let k = 37, call = true;
    const body = $("stair-body"), slider = $("stair-k");
    const render = () => {
      $("stair-call").setAttribute("aria-pressed", call); $("stair-ord").setAttribute("aria-pressed", !call);
      slider.disabled = !call;
      const ref = call ? 0.5 : 0.012, y2 = ref * 0.92, p2 = sig(20 * y2) * y2, p3 = sig(p2 * 0.92) * p2 * 0.92, on = call ? k : 0;
      $("stair-read").textContent = call ? `index ${k} of ${T.length}` : "no program running";
      const f = (v) => (v >= 10 ? v.toFixed(0) : v >= 0.1 ? v.toFixed(2) : v < 0.0001 ? v.toExponential(0) : v.toFixed(4));
      fill(body,
        h("div", { class: "panel" }, h("h4", { text: "Layer 0 whispers" }), h("div", { class: "big", text: call ? `${k} and 0.5` : "≈ 0.01" }), h("div", { class: "small", text: call ? "an index and a reference, each a small fraction of the stream" : "nothing is written; this is the token's own embedding leaking onto the reserved directions" })),
        h("div", { class: "panel" }, h("h4", { text: "Relays square the reference" }), h("div", { class: "big", text: `${f(p2)} → ${f(p3)}` }), h("div", { class: "small", text: call ? "0.5 grows into a strong signal" : "a trace shrinks to nothing" })),
        h("div", { class: "panel" }, h("h4", { text: `Layer 31: ${T.length} neuron pairs` }), h("div", { class: "neurons" }, T.map((_, j) => h("i", { class: j < on ? "on" : "" }))), h("div", { class: "small", text: call ? `pairs 1 to ${k} are on; each swaps in the next table entry` : "all off: no relay signal to multiply by" })),
        h("div", { class: "panel" }, h("h4", { text: "The model's next token" }), h("div", { class: "big tape", text: call ? T[k - 1] : "" }), h("div", { class: "small", text: call ? `table entry ${k}, written large enough to decide the output` : "left to the model, as usual" })));
    };
    slider.max = T.length;
    slider.addEventListener("input", () => { k = +slider.value; render(); });
    $("stair-call").addEventListener("click", () => { call = true; render(); });
    $("stair-ord").addEventListener("click", () => { call = false; render(); });
    render();
  })();

  // ---------- Figure 11: launching ----------
  (() => {
    const run = (n) => hanoiRun(n), tapeOf = (ln) => ln.map((c) => letterOf("hanoi", c.sym)).join("");
    const T = $("launch-prompt"), span = (cls, text) => h("span", { class: "who " + cls, text });
    let txt = "Tower of Hanoi solver. To solve n disks, write the start line for n and the solver continues.\nStart lines:\n";
    for (let n = 1; n <= 8; n++) txt += `${n} disk${n > 1 ? "s" : ""}: <open>${tapeOf(run(n).lines[0])}\n`;
    const ex = (n) => { const R = run(n); return `Q: Solve Tower of Hanoi with ${n} disks.\nA: <open>${tapeOf(R.lines[0])}${R.steps.map((s) => (s.halt ? A.halt : letterOf("hanoi", s.sym))).join("")} Done.\n\n`; };
    txt += "\n" + ex(2) + "Q: What is the capital of France?\nA: Paris.\n\n" + ex(4) + "Q: What is 12 + 30?\nA: 42.\n\nQ: Solve Tower of Hanoi with 3 disks.\nA: ";
    const R3 = run(3);
    fill(T, span("w-typed", txt), span("w-hostw", "<open>" + tapeOf(R3.lines[0])), span("w-late", R3.steps.map((s) => (s.halt ? A.halt : letterOf("hanoi", s.sym))).join("")), span("w-hostw", " Done."));
    T.scrollTop = T.scrollHeight;
    const NL = DATA.night.launch.filter((r) => r.n), names = { A: "Legend and two worked examples (above)", B: "Other wording, other examples", C: "Legend and a single example" };
    const count = (host, p, key) => { const rs = NL.filter((r) => r.host === host && r.prompt === p); return [rs.filter((r) => r[key]).length, rs.length]; };
    const cellOf = ([k, n]) => h("td", {}, h("span", { class: "mark " + (k === n ? "y" : k === 0 ? "n" : ""), text: `${k} of ${n}` }));
    fill($("launch-matrix"), h("tr", {}, h("th", { text: "Prompt" }), h("th", { text: "As shipped: right call" }), h("th", { text: "Patch: launched" }), h("th", { text: "Launchable: launched" })),
      ["A", "B", "C"].map((p) => h("tr", {}, h("td", { text: names[p] }), cellOf(count("as shipped", p, "called")), cellOf(count("patch", p, "ran_exactly")), cellOf(count("launchable", p, "ran_exactly")))));
    bars($("launch-bars"), [
      { label: "As shipped, answering directly", value: 16, cls: "c-host" },
      { label: "As shipped, working step by step", value: 54, cls: "c-host" },
      { label: "Checksum written loudly", sub: "completed the call 0 times", value: 12, cls: "c-prog" },
      { label: "Written quietly, first attempt", sub: "completed the call 38 times", value: 46, cls: "c-late" },
      { label: "Written quietly, final", sub: "completed the call 60 times", value: 60, cls: "c-late" },
    ], { max: 60, ticks: [0, 20, 40, 60], fmt: (t) => t, val: (v) => v + " of 60", tip: (r) => `${r.value} of 60 final answers right${r.sub ? "; " + r.sub : ""}`, label: "Check digit answers right out of 60" });
  })();

  // ---------- Figure 13: the debugging trail ----------
  (() => {
    const pts = [
      { v: 0.88, cls: "c-prog", t: "First patch." },
      { v: 0.19, cls: "c-prog", t: "Every program made silent on all reserved letters and on each script's average token." },
      { v: 0.13, cls: "c-prog", t: "Every read includes the symbol's own slot, so the head never normalises a near-empty read." },
      { v: 0.024, cls: "c-prog", t: "\"Off\" made firmly negative for the program's own symbols; write ten times smaller." },
      { v: 0.0088, cls: "c-late", t: "The launchable build." },
    ];
    fill($("trail-list"), pts.map((p) => h("li", {}, h("span", { text: p.t }), h("span", { class: "v", text: p.v }))));
    responsive($("trail-chart"), (Wd) => {
      const H = 250, x0 = 44, x1 = Wd - 20, top = 16, bot = H - 30, lo = Math.log10(0.002);
      const y = (v) => top + (bot - top) * (-Math.log10(v) / -lo), x = (i) => x0 + (x1 - x0) * ((i + 0.5) / pts.length);
      const g = sv("svg", { class: "chart", viewBox: `0 0 ${Wd} ${H}`, width: Wd, height: H, role: "img", "aria-label": "Average KL on the twelve-script page after each fix, falling from 0.88 to 0.0088" });
      [1, 0.1, 0.01].forEach((t) => g.append(sv("line", { class: "grid", x1: x0, x2: x1, y1: y(t), y2: y(t) }), sv("text", { class: "tick", x: x0 - 8, y: y(t) + 4, "text-anchor": "end", text: t })));
      g.append(sv("line", { class: "ref", x1: x0, x2: x1, y1: y(0.003), y2: y(0.003) }), sv("text", { class: "tick", x: x1, y: y(0.003) + 14, "text-anchor": "end", text: "head deleted, 0.0030" }));
      g.append(sv("polyline", { points: pts.map((p, i) => `${x(i)},${y(p.v)}`).join(" "), fill: "none", style: "stroke:var(--axis);stroke-width:2;stroke-linejoin:round" }));
      pts.forEach((p, i) => g.append(sv("circle", { class: p.cls + " ring", cx: x(i), cy: y(p.v), r: 6 }), sv("text", { class: "val", x: x(i), y: y(p.v) - 12, "text-anchor": "middle", text: p.v }),
        sv("text", { class: "tick", x: x(i), y: H - 8, "text-anchor": "middle", text: i + 1 }), hover(sv("rect", { class: "hit", x: x(i) - (x1 - x0) / 10, y: 0, width: (x1 - x0) / 5, height: H }), `<b>Step ${i + 1}: KL ${p.v}</b><br>${p.t}`)));
      return g;
    });
  })();
})();
