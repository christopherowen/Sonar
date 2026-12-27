"use strict";
(() => {
  const data = window.SONAR;
  const NS = "http://www.w3.org/2000/svg";
  const $ = (id) => document.getElementById(id);
  const engines = [...data.engines].sort((a, b) => a.slot - b.slot);
  const byId = new Map(engines.map((e) => [e.id, e]));
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  // An engine keeps its colour everywhere; past eight, the colours come back with a diamond for a dot.
  const colour = (id) => `var(--s${(byId.get(id).slot - 1) % 8 + 1})`;
  const diamond = (id) => byId.get(id).slot > 8;
  // Versions of one engine share its colour. The newest has a full line and a full mark; older ones are broken and hollow.
  const DASH = [null, "9 4", "7 5", "2 5", "9 4 2 4"], dash = (item) => DASH[Math.min(item.age, DASH.length - 1)];
  const key = (item) => `${item.engine}@${item.version}`;
  const hidden = { results: new Set(), passes: new Set() };  // older versions wait to be asked for
  for (const record of data.lineups.flatMap((l) => l.records)) if (record.age) hidden.results.add(key(record));
  for (const trace of data.traces) if (trace.age) hidden.passes.add(key(trace));
  const wanted = location.hash.slice(1);
  let shape = (data.shapes.find((s) => s.id === wanted) || data.shapes.find((s) => s.id === (data.lineups[0] || {}).shape) || data.shapes[0]).id;
  const sessions = () => data.lineups.filter((l) => l.shape === shape);
  let lineup = sessions()[0] || null;

  // Names and reasons come from data files: they only ever enter the page as text.
  function el(tag, attrs = {}, ...children) {
    const node = tag.startsWith("svg:") ? document.createElementNS(NS, tag.slice(4)) : document.createElement(tag);
    for (const [key, value] of Object.entries(attrs)) {
      if (value === null || value === undefined || value === false) continue;
      if (key === "text") node.textContent = value;
      else if (key === "style") node.style.cssText = value;
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? "" : value);
    }
    node.append(...children.filter((c) => c !== null && c !== undefined));
    return node;
  }
  const link = (href, text) => /^https:\/\//.test(href || "") ? el("a", { href, text }) : document.createTextNode(text);
  const day = (iso) => new Date(`${iso}T00:00:00Z`).toLocaleDateString("en-GB",
    { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
  const number = (value, digits = 0) => value.toLocaleString("en-US",
    { minimumFractionDigits: digits, maximumFractionDigits: digits });
  const dot = (item, x, y, size = 4) => {
    const paint = { fill: item.age ? "var(--surface)" : colour(item.engine), stroke: item.age ? colour(item.engine) : "var(--surface)", "stroke-width": 2 };
    return diamond(item.engine) ? el("svg:path", { d: `M${x} ${y - size - 1.500}l${size + 1.500} ${size + 1.500}l${-size - 1.500} ${size + 1.500}l${-size - 1.500} ${-size - 1.500}z`, ...paint })
      : el("svg:circle", { cx: x, cy: y, r: size, ...paint });
  };
  // The mark an engine's version has on every chart, for legends, buttons and tables.
  const mark = (item, line = true) => el("svg:svg", { class: "mark", width: line ? 24 : 12, height: 12, viewBox: line ? "0 0 24 12" : "6 0 12 12", "aria-hidden": "true" },
    line ? el("svg:path", { d: "M0 6H24", stroke: colour(item.engine), "stroke-width": 2, "stroke-dasharray": dash(item) }) : null, dot(item, 12, 6));

  const STATES = {
    current: ["Current version", "var(--good)", "M3.5 8.5l3 3 6-7"],
    behind: ["Newer version out", "var(--warning)", "M8 3.500v5.500M8 12.200v.1"],
    unreleased: ["Pre-release build", "var(--ink-2)", "M4 8h8"],
    unmeasured: ["Not measured yet", "var(--ink-2)", "M4 8h8"],
  };
  function state(name) {
    const [text, tone, path] = STATES[name];
    const icon = el("svg:svg", { viewBox: "0 0 16 16", width: 16, height: 16, "aria-hidden": "true" },
      el("svg:circle", { cx: 8, cy: 8, r: 7.2, fill: "none", stroke: tone, "stroke-width": 1.6 }),
      el("svg:path", { d: path, fill: "none", stroke: "currentColor", "stroke-width": 1.8, "stroke-linecap": "round", "stroke-linejoin": "round" }));
    return el("span", { class: "state small" }, icon, text);
  }

  function table(head, rows) {
    const cell = (tag, content, h) => {
      const node = el(tag, { class: h.n ? "n" : h.c, scope: tag === "th" ? "row" : null, "data-h": tag === "td" ? h.t : null });
      node.append(...[].concat(content));
      return node;
    };
    return el("table", {},
      el("thead", {}, el("tr", {}, ...head.map((h) => el("th", { scope: "col", class: h.n ? "n" : null, text: h.t })))),
      el("tbody", {}, ...rows.map((row) => el("tr", {},
        ...row.map((c, i) => cell(i ? "td" : "th", c, head[i]))))));
  }

  // --- tooltip ---------------------------------------------------------------------------
  const tip = $("tip");
  function showTip(title, rows, x, y) {
    tip.replaceChildren(el("p", { text: title }), ...rows.map((r) => el("div", {},
      r.mark || el("i", { style: `background:${r.colour}` }), el("b", { text: r.value }), el("span", { text: r.name }),
      r.note ? el("small", { text: r.note }) : null)));
    tip.hidden = false;
    const box = tip.getBoundingClientRect();
    tip.style.left = `${Math.max(8, x + 16 + box.width > innerWidth - 8 ? x - box.width - 16 : x + 16)}px`;
    tip.style.top = `${Math.max(8, Math.min(y - box.height / 2, innerHeight - box.height - 8))}px`;
  }
  const hideTip = () => { tip.hidden = true; };
  addEventListener("scroll", hideTip, { passive: true });

  // --- what the charts draw ----------------------------------------------------------------
  const inOrder = (items) => [...items].sort((a, b) => byId.get(a.engine).slot - byId.get(b.engine).slot || a.age - b.age);
  const shown = () => inOrder(lineup.records.filter((r) => !hidden.results.has(key(r))));
  const version = (item) => item.version.replace(/^spark-ds41f-/, "").replace(/,.*$/, "");
  const label = (item) => `${byId.get(item.engine).name} ${version(item)}`;
  // On a chart the name is enough, until two versions of an engine are on it.
  const named = (item, all) => all.filter((other) => other.engine === item.engine).length > 1 ? label(item) : byId.get(item.engine).name;
  const tokens = (n) => n >= 1e6 ? `${number(n % 1048576 ? n / 1e6 : n / 1048576)}M` : n >= 1024 ? `${n / 1024}K` : String(n);
  const range = (v, digits) => Array.isArray(v) ? `${number(v[1], digits)} to ${number(v[2], digits)}` : null;
  const mid = (v) => Array.isArray(v) ? v[0] : v;

  // Protocol 5 sessions record no setup; their charts keep the fixed descriptions.
  const names = (rs, value, among = rs) => rs.map((r) => `${named(r, among)} ${value(r)}`).join(", ");
  // panels: [field, title, scale shared with the panels of the same name, unit if not the chart's]
  const CHARTS = [
    { kind: "bars", metric: "agents", title: "Office jobs with tools",
      sub: (s) => `${s.jobs} small jobs, ${s.together} at a time: refund the right order, book the first free slot, change a setting in the right files, move stock, find a fault, add up receipts. A job counts only when the records end up exactly right.`,
      digits: 0, panels: [["done_pct", "Jobs done right (higher is better)", null, "%"], ["seconds", "Time for a finished job (lower is better)", null, "s"]],
      extra: (rs) => `Tool calls that made no sense: ${names(rs, (r) => `${r.metrics.agents.bad_calls} of ${number(r.metrics.agents.calls)}`)}.` },
    { kind: "bars", metric: "computer", title: "Working a computer from screenshots",
      sub: (s) => `Finding a named button on ${s.found} drawn screens, and filling in a form over up to eight screens with clicks and typing. How many it finds depends mostly on the model, so small differences say little about the engine.`,
      digits: 0, panels: [["found_pct", "Buttons found (higher is better)", "share", "%"], ["done_pct", "Forms finished (higher is better)", "share", "%"],
        ["seconds", "Time for a finished form (lower is better)", null, "s"], ["pictures_per_s", "Screenshots answered per second (higher is better)", null, "/s"]] },
    { kind: "lines", metric: "mixed", title: "Everyday traffic, from quiet to busy", single: "Everyday traffic",
      sub: (s, at) => `Requests arrive at random moments whether or not the engine keeps up${at ? `, ${number(60 * at)} a minute on average` : ""}. ${number(100 * s.long_share)}% of them bring a ${tokens(s.long_tokens)}-token document.${at ? "" : " Where a line bends, the engine has reached its limit."}`,
      x: "Requests arriving per second", tick: (k) => k, panels: [
        ["first_p50_s", "First word of a short request: half wait longer", "first", "s"], ["first_p95_s", "First word of a short request: 1 in 20 waits longer", "first", "s"],
        ["token_p50_ms", "Time for each token after that: half are slower", "token", "ms"], ["token_p90_ms", "Time for each token after that: 1 in 10 is slower", "token", "ms"],
        ["met_pct", "Requests that met every target (higher is better)", "share", "%"], ["turned_away_pct", "Requests turned away because the engine was full", "share", "%"],
        ["paused_pct", "Answers that stopped for over half a second", "share", "%"], ["fairness", "How evenly speed was shared (1 is perfectly even)", null, ""]],
      extra: (rs, s) => `Targets: first word within ${s.ttft_s} seconds, or ${s.long_ttft_s} with a document, and hardly any pause over ${number(s.gap_ms / 1000, 1)} seconds. A request that was turned away met none.` },
    { kind: "bars", metric: "interrupt", title: "A long prompt arrives while others are writing",
      sub: (s) => `${s.streams} answers are being written when ${s.probes} short questions arrive, first by themselves and then together with a new ${tokens(s.tokens)}-token prompt. The difference is what the long prompt costs everyone else. Lower is better.`,
      unit: "s", digits: 1, panels: [["pause_before_s", "Longest pause, without the long prompt", "pause"], ["pause_s", "Longest pause, with it", "pause"],
        ["first_before_s", "Short question’s first token, without it", "first"], ["first_s", "Short question’s first token, with it", "first"]] },
    { kind: "bars", metric: "arrivals", title: "Long prompts arriving one after another",
      sub: "Four 16K-token prompts arrive one second apart, and each gets a 400-token answer. Lower is better.",
      unit: "s", digits: 1, panels: [["wall_s", "Time until all four are done"], ["pause_s", "Longest pause in the text"]] },
    { kind: "lines", metric: "steady", title: "A steady stream of requests",
      sub: (s) => `A new request starts as soon as one ends, and each answer has up to ${number(s.max_tokens)} tokens. Higher is better.`,
      x: "Requests running at once", unit: "tok/s", tick: (k) => k, panels: [["group", "Tokens per second for everyone together"], ["each", "Tokens per second for each person"]],
      extra: (rs) => `Requests each engine was set up to run at once: ${names(rs, (r) => r.seats)}. The rest wait in a queue or are turned away.` },
    { kind: "lines", metric: "burst", title: "Many requests at once",
      sub: "Tokens per second for the whole group, when 1 to 64 coding requests of 256 tokens start together. Higher is better.",
      x: "Requests started together", unit: "tok/s", tick: (k) => k,
      extra: (rs) => `Requests each engine was set up to run at once: ${names(rs, (r) => r.seats)}. The rest wait in a queue or are turned away.` },
    { kind: "bars", metric: "decode", title: "One request at a time",
      sub: "Writing speed after the first token, in tokens per second. Higher is better.",
      unit: "tok/s", digits: 0, panels: [["code", "Code"], ["prose", "Prose"], ["structured", "Structured data"]] },
    { kind: "bars", metric: "rewrite", title: "Changing a file you sent",
      sub: "Writing speed after the first token, for a new file and for a file from the prompt with a few small changes. Engines that guess ahead can copy the unchanged parts. Higher is better.",
      unit: "tok/s", digits: 0, panels: [["new", "A new file", "speed"], ["edited", "The same file with small changes", "speed"]] },
    { kind: "bars", metric: "sessions", title: "Many long conversations at once",
      sub: (s) => `Every conversation opens with its own ${tokens(s.tokens)}-token document and has ${s.turns} turns. The first turn shows how the engine reads them all; the later ones, whether it still has them.`,
      digits: 1, panels: (s) => [["tps", "tokens per second (higher is better)", "tok/s"], ["first_s", "first turn’s first token (lower is better)", "s"], ["later_s", "later turns’ first token (lower is better)", "s"]]
        .flatMap(([field, title, unit]) => s.levels.map((level) => [`${field}_${level}`, `${level} conversations: ${title}`, field, unit])) },
    { kind: "lines", metric: "prefill", title: "Reading a new prompt",
      sub: (s) => s && s.grows ? "One conversation grows to each length. New tokens read per second, counted by the time until the first word of the answer. Higher is better."
        : "Prompt tokens read per second, for prompts the engine has not seen before. Higher is better.",
      x: "Prompt length in tokens", unit: "tok/s", tick: (k) => tokens(+k) },
    { kind: "lines", metric: "recall", title: "Finding facts in a long prompt",
      sub: (s) => `Each answer needs two notes from different places in the text, among many that look alike. ${s.asked} questions at each length, asked about facts from the start to the end. Higher is better.`,
      x: "Prompt length in tokens", unit: "%", tick: (k) => tokens(+k), top: 100 },
    { kind: "bars", metric: "returning", title: "Coming back to a long conversation",
      sub: (s) => `Seconds until the first token of a long prompt (${s ? `${tokens(s.tokens)} tokens` : "about 170,000 tokens"}): the first time, and again after ${!s ? "191 other prompts like it" : s.conversations ? `${s.conversations} different prompts like it have been read` : "the conversation has grown to the engine’s limit and something else was asked in between. The second time brings a new question"}. Lower is better.`,
      extra: (rs) => { const far = rs.filter((r) => r.reach && r.reach.again_s != null); return far.length ? `At each engine’s longest: ${names(far, (r) => `${number(r.reach.tokens)} tokens, read in ${number(r.reach.first_s)} s and back in ${number(r.reach.again_s, 1)} s`)}.` : ""; },
      unit: "s", digits: 1, panels: [["first_s", "First time"], ["again_s", "Coming back"]] },
    { kind: "bars", metric: "startup", title: "Starting the engine",
      sub: (s) => `Seconds from the start command to the first token of a short answer, ${s.restarted ? "right after the machine was restarted, with nothing left in memory" : "on a machine that may still have had files in memory"}. Work that is needed only once, such as converting the weights, was done before. Lower is better.`,
      unit: "s", digits: 0, panels: [["listed_s", "Until the server lists its model", "start"], ["first_token_s", "Until the first token of its first answer", "start"]] },
    { kind: "lines", metric: "energy", title: "Energy for the text written",
      sub: "Joules for every 1,000 tokens written during the steady stream of requests, for all machines together. Lower is better.",
      x: "Requests running at once", unit: "J", tick: (k) => k,
      extra: (rs) => rs.some((r) => r.heat) ? `Hottest GPU: ${names(rs.filter((r) => r.heat), (r) => `${number(r.heat.max_gpu_c)} °C${r.heat.slowed_s ? ` (slowed by heat for ${number(r.heat.slowed_s, 1)} s of one test)` : ""}`)}.` : "" },
  ];
  const UNITS = { s: "seconds", ms: "milliseconds", "tok/s": "tokens per second", J: "joules per 1,000 tokens", "%": "percent", "/s": "each second", "": "a share of 1" };
  const setup = (records, metric) => ((records.find((r) => (r.setup || {})[metric]) || {}).setup || {})[metric];
  const panels = (spec, records) => typeof spec.panels === "function" ? spec.panels(setup(records, spec.metric)) : spec.panels;
  const values = (r, spec, field) => {
    const found = field ? r.metrics[spec.metric][field] : r.metrics[spec.metric];
    return spec.at && found ? found[spec.at] : found;
  };
  // Lines measured at a single point say nothing as lines: they become bars.
  const asDrawn = (spec, records) => {
    const keys = spec.kind === "lines" && spec.panels && records.length ? [...new Set(panels(spec, records).flatMap(([field]) => keysOf(spec, records, field)))] : [];
    return keys.length === 1 ? { ...spec, kind: "bars", at: keys[0], digits: 1, title: spec.single || spec.title } : spec;
  };

  const nice = (max) => {
    const step = 10 ** Math.floor(Math.log10(max / 4));
    const size = [1, 2, 2.5, 5, 10].map((m) => m * step).find((s) => max / s <= 5);
    return { size, top: Math.ceil(max / size - 1e-9) * size };
  };
  const axisText = (value, top) => top >= 10000 ? (value ? `${number(value / 1000)}K` : "0") : number(value, value && top < 1 ? 2 : value && top < 5 ? 1 : 0);
  const keysOf = (spec, records, field) => [...new Set(records.flatMap((r) => Object.keys(values(r, spec, field) || {})))].sort((a, b) => a - b);
  // Panels to be compared with each other (their third item is the same) share one scale.
  const together = (all, field) => {
    const group = field && (all.find(([name]) => name === field) || [])[2];
    return group ? all.filter((p) => p[2] === group).map(([name]) => name) : [field];
  };

  function lines(spec, records, field, title, unit, width) {
    const keys = keysOf(spec, records, field), of = (r) => values(r, spec, field) || {};
    const wide = width >= 620 && !field;
    const m = { l: 44, r: wide ? Math.max(150, 34 + 7 * Math.max(...records.map((r) => named(r, records).length))) : 14, t: 12, b: 44 };
    const h = field ? 230 : 320, w = width - m.l - m.r, ph = h - m.t - m.b;
    const { size, top } = nice(spec.top || Math.max(1e-9, ...together(spec.panels || [], field).flatMap((f) => records.flatMap((r) => Object.values(values(r, spec, f) || {}).map(mid)))));
    const digits = top < 5 ? 2 : top < 100 ? 1 : 0;
    const X = (i) => m.l + (keys.length === 1 ? w / 2 : (i * w) / (keys.length - 1));
    const Y = (v) => m.t + ph * (1 - v / top);
    const svg = el("svg:svg", { class: "chart", viewBox: `0 0 ${width} ${h}`, height: h, tabindex: 0, role: "img",
      "aria-label": `${title}. Use the left and right arrow keys to read values, or open the table below.` });
    for (let v = 0; v <= top + size / 2; v += size) {
      svg.append(el("svg:line", { x1: m.l, x2: m.l + w, y1: Y(v), y2: Y(v), stroke: v ? "var(--grid)" : "var(--axis)" }),
        el("svg:text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end", text: axisText(v, top) }));
    }
    keys.forEach((k, i) => svg.append(el("svg:text", { x: X(i), y: h - m.b + 20, "text-anchor": "middle", text: spec.tick(k) })));
    svg.append(el("svg:text", { x: m.l + w / 2, y: h - 4, "text-anchor": "middle", text: spec.x }));
    const cross = el("svg:line", { y1: m.t, y2: m.t + ph, stroke: "var(--axis)", visibility: "hidden" });
    svg.append(cross);
    const ends = [];
    for (const r of records) {
      const points = keys.map((k, i) => [i, of(r)[k]]).filter((p) => p[1] !== undefined);
      if (!points.length) continue;
      const series = el("svg:g", { class: "series", "data-key": key(r) });
      svg.append(series);
      series.append(el("svg:path", { d: points.map(([i, v], n) => `${n ? "L" : "M"}${X(i)} ${Y(mid(v))}`).join(""),
        fill: "none", stroke: colour(r.engine), "stroke-width": 2, "stroke-dasharray": dash(r), "stroke-linejoin": "round", "stroke-linecap": "round" }));
      for (const [i, v] of points) series.append(dot(r, X(i), Y(mid(v))));
      const [i, v] = points[points.length - 1];
      ends.push({ x: X(i), y: Y(mid(v)), at: Y(mid(v)), name: named(r, records) });
    }
    if (wide) {
      ends.sort((a, b) => a.y - b.y);
      ends.forEach((e, i) => { if (i) e.at = Math.max(e.at, ends[i - 1].at + 17); });
      const over = Math.max(0, ends[ends.length - 1].at - (m.t + ph));
      for (let i = ends.length - 1; over && i >= 0; i--) ends[i].at = Math.min(ends[i].at, i === ends.length - 1 ? m.t + ph : ends[i + 1].at - 17);
      for (const e of ends) {
        svg.append(el("svg:path", { d: `M${e.x + 7} ${e.y}L${e.x + 20} ${e.at}`, stroke: "var(--axis)", fill: "none" }),
          el("svg:text", { class: "name", x: e.x + 24, y: e.at + 4, text: e.name }));
      }
    }
    let at = -1;
    const read = (i, clientX, clientY) => {
      at = i;
      cross.setAttribute("x1", X(i)); cross.setAttribute("x2", X(i)); cross.setAttribute("visibility", "visible");
      const rows = records.filter((r) => of(r)[keys[i]] !== undefined)
        .sort((a, b) => mid(of(b)[keys[i]]) - mid(of(a)[keys[i]]))
        .map((r) => ({ mark: mark(r), name: named(r, records),
          value: number(mid(of(r)[keys[i]]), digits), note: range(of(r)[keys[i]], digits) }));
      const box = svg.getBoundingClientRect();
      showTip(`${spec.x}: ${spec.tick(keys[i])} (${unit})`, rows, clientX ?? box.left + X(i), clientY ?? box.top + h / 2);
    };
    const leave = () => { at = -1; cross.setAttribute("visibility", "hidden"); hideTip(); };
    svg.addEventListener("pointermove", (event) => {
      const x = event.clientX - svg.getBoundingClientRect().left;
      read(keys.reduce((best, _, i) => Math.abs(X(i) - x) < Math.abs(X(best) - x) ? i : best, 0), event.clientX, event.clientY);
    });
    svg.addEventListener("pointerleave", leave);
    svg.addEventListener("blur", leave);
    svg.addEventListener("keydown", (event) => {
      const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
      if (!step) return;
      event.preventDefault();
      read(Math.max(0, Math.min(keys.length - 1, at < 0 ? 0 : at + step)));
    });
    return svg;
  }

  function bars(spec, records, field, title, unit, width) {
    records = records.filter((r) => values(r, spec, field) !== undefined);
    const rowH = 30, left = Math.max(112, 16 + Math.round(6.4 * Math.max(0, ...records.map((r) => named(r, records).length)))), right = 56, h = records.length * rowH + 4;
    const every = together(panels(spec, records), field).flatMap((f) => records.map((r) => values(r, spec, f))).filter((v) => v !== undefined);
    const max = unit === "%" ? 100 : Math.max(...every.map((v) => Array.isArray(v) ? v[2] : v), 1e-9);
    const digits = max < 10 ? 2 : spec.digits;
    const W = (v) => Math.max(v ? 1 : 0, (v / max) * (width - left - right));
    const svg = el("svg:svg", { class: "chart", viewBox: `0 0 ${width} ${h}`, height: h, role: "group", "aria-label": `${spec.title}: ${title}` });
    records.forEach((r, i) => {
      const v = values(r, spec, field), y = i * rowH + 2, wide = W(mid(v)), c = Math.min(4, wide), name = named(r, records);
      const text = `${number(mid(v), digits)}${unit === "%" || unit === "/s" ? "" : " "}${unit}`;
      const row = el("svg:g", { class: "row", tabindex: 0, role: "img", "aria-label": `${name}: ${text}` },
        el("svg:rect", { class: "hit", x: 0, y, width, height: rowH - 2 }),
        el("svg:text", { class: "name", x: 0, y: y + 18, text: name }),
        el("svg:path", { class: "bar", fill: colour(r.engine), "fill-opacity": [1, .7, .5, .35, .2][Math.min(r.age, 4)],
          d: `M${left} ${y + 6}h${wide - c}q${c} 0 ${c} ${c}v${16 - 2 * c}q0 ${c} ${-c} ${c}h${-(wide - c)}z` }));
      let tail = wide;
      if (Array.isArray(v) && W(v[2]) - W(v[1]) > 3) {
        tail = Math.max(wide, W(v[2]));
        row.append(el("svg:path", { d: `M${left + W(v[1])} ${y + 14}H${left + W(v[2])}M${left + W(v[1])} ${y + 10}v8M${left + W(v[2])} ${y + 10}v8`,
          stroke: "var(--ink)", "stroke-width": 1.2, fill: "none", opacity: .7 }));
      }
      row.append(el("svg:text", { class: "val", x: left + tail + 7, y: y + 18, text: number(mid(v), digits) }));
      const tipRow = () => [{ mark: mark(r), value: text, name: label(r), note: range(v, digits) }];
      row.addEventListener("pointermove", (event) => showTip(title, tipRow(), event.clientX, event.clientY));
      row.addEventListener("pointerleave", hideTip);
      row.addEventListener("focus", () => { const b = row.getBoundingClientRect(); showTip(title, tipRow(), b.left + left, b.top + 14); });
      row.addEventListener("blur", hideTip);
      svg.append(row);
    });
    return svg;
  }

  function numbers(spec, records) {
    const show = (v) => v === undefined ? "–" : ((digits) => `${number(mid(v), digits)}${Array.isArray(v) ? ` (${range(v, digits)})` : ""}`)(mid(v) < 10 ? 2 : mid(v) < 100 ? 1 : 0);
    const all = spec.panels && panels(spec, records), unit = (p) => (p && p[3]) || spec.unit;
    const units = [...new Set((all || [null]).map(unit))];
    const title = (p) => units.length > 1 ? `${p[1]}, ${UNITS[unit(p)]}` : p[1];
    let head, rows;
    if (spec.kind === "bars") {
      head = all.map((p) => ({ t: title(p), n: true }));
      rows = records.map((r) => [label(r), ...all.map(([field]) => show(values(r, spec, field)))]);
    } else if (all) {  // several figures at each point: a row for each point
      const keys = keysOf(spec, records, all[0][0]);
      head = [{ t: spec.x, n: true }, ...all.map((p) => ({ t: title(p), n: true }))];
      rows = records.flatMap((r) => keys.map((k) => [label(r), spec.tick(k), ...all.map(([field]) => show((values(r, spec, field) || {})[k]))]));
    } else {
      const keys = keysOf(spec, records);
      head = keys.map((k) => ({ t: spec.tick(k), n: true }));
      rows = records.map((r) => [label(r), ...keys.map((k) => show(values(r, spec)[k]))]);
    }
    const repeats = JSON.stringify(records.map((r) => r.metrics[spec.metric])).includes(":[");
    const caption = `Table of values${units.length > 1 ? "" : ` in ${UNITS[units[0]]}`}${repeats ? ", with the lowest and highest repeat" : ""}`;
    return el("details", {}, el("summary", { text: caption }), el("div", { class: "scroll" }, table([{ t: "Engine" }, ...head], rows)));
  }

  const missing = (records, metric) => records.filter((r) => !r.metrics[metric])
    .map((r) => el("p", { class: "gaps" }, el("b", { text: `No result for ${label(r)}. ` }), r.missing[metric]));

  function card(spec) {
    const all = shown(), records = all.filter((r) => r.metrics[spec.metric]);
    const about = setup(records, spec.metric);
    spec = asDrawn(spec, records);
    const node = el("article", { class: "card" }, el("h4", { text: spec.title }),
      el("p", { class: "sub", text: typeof spec.sub === "function" ? (records.length ? spec.sub(about, spec.at) : "") : spec.sub }));
    if (records.length) {
      const inner = $("charts").clientWidth - (innerWidth <= 600 ? 34 : 50);
      if (spec.kind === "lines" && records.length > 1) node.append(el("ul", { class: "legend" }, ...records.map((r) => {
        // Pointing at a name brings its line forward.
        const focus = (on) => () => node.querySelectorAll(".series").forEach((line) => line.classList.toggle("dim", on && line.dataset.key !== key(r)));
        return el("li", { onpointerenter: focus(true), onpointerleave: focus(false) }, mark(r), label(r));
      })));
      if (!spec.panels) node.append(lines(spec, records, null, spec.title, spec.unit, inner));
      else {
        const shownPanels = panels(spec, records), draw = spec.kind === "lines" ? lines : bars;
        const fit = Math.min(shownPanels.length, Math.max(1, Math.floor((inner + 32) / 312)));
        // No panel left alone on a row, and pairs that share a scale side by side.
        const columns = fit === 3 && shownPanels.length % 2 === 0 ? 2 : fit;
        node.append(el("div", { class: "panels", style: `grid-template-columns:repeat(${columns},minmax(0,1fr))` },
          ...shownPanels.map(([field, title, , unit]) => el("div", { class: "panel" }, el("h5", {}, title, (spec.kind === "lines" || spec.at) && unit && unit !== spec.unit ? el("span", { class: "unit", text: `, ${UNITS[unit]}` }) : null),
            draw(spec, records, field, title, unit || spec.unit, (inner - 32 * (columns - 1)) / columns)))));
      }
      const extra = spec.extra && spec.extra(records, about);
      if (extra) node.append(el("p", { class: "gaps", text: extra }));
      const refusing = records.filter((r) => ((r.limits || {})[spec.metric] || []).length);
      const lengths = ["prefill", "recall"].includes(spec.metric);
      if (refusing.length) node.append(el("p", { class: "gaps", text: `${lengths ? "Too long for the engine as it was set up" : spec.metric === "mixed" ? "Not run, because the engine fell far behind at a lower rate (requests a second)" : "Turned requests away at this many at once"}: ${
        names(refusing, (r) => r.limits[spec.metric].map(lengths ? tokens : String).join(", ").replace(/, ([^,]*)$/, " and $1"), records)}.` }));
      const waiting = spec.metric === "steady" ? records.filter((r) => ((r.limits || {}).waiting || []).length) : [];
      if (waiting.length) node.append(el("p", { class: "gaps", text: `Not run, because the engine was already full with fewer streams: ${names(waiting, (r) => r.limits.waiting.join(" and "), records)}.` }));
      const slow = lengths ? records.filter((r) => (r.reach || {}).too_long_s) : [];
      if (slow.length) node.append(el("p", { class: "gaps", text: `Left out, because it would take too long at the speed measured: ${
        names(slow, (r) => Object.entries(r.reach.too_long_s).map(([size, s]) => `${tokens(+size)} (about ${number(s / 60)} more minutes)`).join(", "), records)}.` }));
    }
    node.append(...missing(all, spec.metric));
    if (records.length) node.append(numbers(spec, records));
    return node;
  }

  const FEATURES = { chat: "plain chat", text: "plain chat", system_message: "system messages", conversation: "remembering the conversation",
    streaming: "streaming", stop_sequence: "stop sequences", output_limit: "output limits", tools: "tool calls", tools_streamed: "streamed tool calls",
    json_schema: "JSON to a schema", reasoning: "separate reasoning", reasoning_off: "reasoning switched off", images: "images",
    text_completions: "plain text completions", cached_tokens: "reporting reused tokens", cached_token_counts: "reporting reused tokens",
    long_context: "a long prompt" };

  // The tests with an outcome instead of a speed: one table for each part of the page.
  const small = (text) => el("span", { class: "small", text });
  const OUTCOMES = [
    { metric: "nll", head: "Prompt score (nats per token)", n: true, cell: (m) => number(m.mean, 4), about: (rs) => scoring(rs, "nll") },
    { metric: "score", head: "Prompt score (nats per token)", n: true, cell: (m) => number(m.mean, 4), about: (rs) => scoring(rs, "score") },
    { metric: "repeat", head: "Same question, same answer", cell: (m) => `${m.same} of ${m.cases}${m.unverified ? `; ${m.unverified} not judged` : ""}`,
      about: () => "Same question, same answer: at temperature 0 an answer should not depend on whether it is asked alone, beside other requests, or after a prompt that was read before. Where an engine doesn’t say whether it reused that prompt, the answer isn’t judged." },
    { metric: "check", head: (s) => s ? s.title : "Model check", cell: (m) => `${number(m.passed)} of ${number(m.total)}`, about: (rs, s) => s ? `${s.title}: ${s.note}` : "" },
    { metric: "api", head: "API features that work", cell: (m) => `${m.passed} of ${m.total}${m.failed.length ? `; not ${m.failed.map((f) => FEATURES[f] || f).join(", ")}` : ""}`,
      about: () => "Each feature is tried once on each start of the engine, and works only if it worked every time." },
  ];
  function scoring(records, metric) {
    const every = records.filter((r) => r.metrics[metric]), older = every.filter((r) => r.weights);
    const scored = every.filter((r) => !r.weights).map((r) => r.metrics[metric].mean);
    return "Prompt score: how well each engine predicts every next token of the same text. The same weights and arithmetic should give the same score."
      + (scored.length > 1 ? ` These differ by ${number(Math.max(...scored) - Math.min(...scored), 4)} at most.` : "")
      + (older.length ? ` ${names(older, (r) => `serves ${r.weights}`)}: other weights, so another score.` : "")
      + " We don’t have a score from DeepSeek’s own code yet, so this shows that the engines agree, not that they are exact.";
  }
  function outcomes(wanted) {
    const records = shown(), tests = OUTCOMES.filter((t) => wanted.includes(t.metric));
    const about = tests.map((t) => t.about(records, setup(records, t.metric))).filter(Boolean);
    return el("article", { class: "card" }, ...about.map((text) => el("p", { class: "sub", text })),
      el("div", { class: "scroll" }, table(
        [{ t: "Engine" }, ...tests.map((t) => ({ t: typeof t.head === "function" ? t.head(setup(records, t.metric)) : t.head, n: t.n }))],
        records.map((r) => [[mark(r, false), label(r)], ...tests.map((t) => r.metrics[t.metric] ? t.cell(r.metrics[t.metric]) : small(r.missing[t.metric]))]))));
  }

  // --- the parts of the page: a question, then the tests that answer it --------------------
  const asked = () => data.categories.map((c) => ({ ...c, tests: c.metrics.filter((m) => lineup.metrics.includes(m)) }));
  function overview() {
    const parts = asked(), tested = parts.filter((c) => c.tests.length), not = parts.filter((c) => !c.tests.length);
    const heads = [{ t: "Engine" }, ...tested.map((c) => ({ t: c.name }))];
    return el("article", { class: "card" }, el("h3", { text: "What each engine completed" }),
      el("p", { class: "sub", text: "The number of tests that gave a result. It says how complete the picture is, not how good the engine is." }),
      el("div", { class: "scroll" }, table(heads, shown().map((r) => [[mark(r, false), label(r)],
        ...tested.map((c) => { const done = c.tests.filter((m) => r.metrics[m]).length;
          return done === c.tests.length ? `${done} of ${c.tests.length}` : el("b", { text: `${done} of ${c.tests.length}` }); })]))),
      not.length ? el("p", { class: "gaps" }, el("b", { text: "Not tested in this session: " }), `${not.map((c) => c.name.toLowerCase().replace("api", "API")).join(", ")}.`) : null);
  }
  // What each engine's Sparks were: figures from another kernel or driver may differ for that alone.
  const several = (values) => [...new Set(values)].filter((v) => v !== undefined);
  function machine(item, field) {
    const found = several((item.machines || []).map((m) => m[field]));
    return found.length ? found.join(", ") : null;
  }
  const model = (item) => {
    const kinds = several((item.machines || []).map((m) => m.model));
    return kinds.length ? kinds.map((name) => `${item.machines.filter((m) => m.model === name).length} × ${name}`).join(", ") : null;
  };
  const pages = (item) => { const size = several((item.machines || []).map((m) => m.page_size)); return size.length ? `${size.map((s) => s / 1024).join(" and ")} KB memory pages` : null; };
  function bench() {
    const records = shown(), unknown = records.filter((r) => !r.machines), known = records.filter((r) => r.machines);
    const mixed = ["model", "kernel", "driver"].filter((field) => several(known.map((r) => machine(r, field))).length > 1);
    const say = (text, more) => text ? [text, more ? small(more) : null].filter(Boolean) : small("Not recorded");
    return el("article", { class: "card" }, el("h4", { text: "What they were measured on" }),
      el("p", { class: "sub", text: "A new kernel or driver can change an engine’s speed by itself, so these belong to every result." }),
      el("div", { class: "scroll stack" }, table([{ t: "Engine" }, { t: "Spark" }, { t: "Kernel" }, { t: "NVIDIA driver" }, { t: "DGX OS" }, { t: "Requests at once", n: true }],
        records.map((r) => [[mark(r, false), label(r)], say(model(r)), say(machine(r, "kernel"), pages(r)), say(machine(r, "driver")), say(machine(r, "dgx_os")), String(r.seats)]))),
      mixed.length ? el("p", { class: "gaps" }, el("b", { text: "Not the same on every run: " }), `${mixed.map((f) => ({ model: "the Spark", kernel: "the kernel", driver: "the driver" })[f]).join(" and ")}. Part of a difference can come from that.`) : null,
      unknown.length ? el("p", { class: "gaps", text: "“Not recorded” means the tool that measured it didn’t save this. Sonar saves it with every run." }) : null);
  }
  function part(category) {
    const charts = CHARTS.filter((c) => category.tests.includes(c.metric)), table = OUTCOMES.some((t) => category.tests.includes(t.metric));
    return el("section", { class: "part", id: category.id }, el("h3", { text: category.name }), el("p", { text: category.question }),
      table ? outcomes(category.tests) : null, ...charts.map(card));
  }

  const jump = () => el("nav", { class: "jump", "aria-label": "Categories" }, ...asked().filter((c) => c.tests.length).map((c) => el("a", { href: `#${c.id}`, text: c.name })));

  function draw() {
    hideTip();
    const open = [...$("charts").querySelectorAll("details")].map((d) => d.open);
    $("charts").replaceChildren(...(!lineup ? [] : shown().length ? [jump(), bench(), overview(), ...asked().filter((c) => c.tests.length).map(part)] : [el("p", { text: "Choose at least one engine." })]));
    $("charts").querySelectorAll("details").forEach((d, i) => { d.open = Boolean(open[i]); });
  }

  // One button for each engine; one with several versions here gets a button for each of them.
  function choices(items, off, redraw) {
    const button = (item, ...content) => el("button", { class: "chip", type: "button", "aria-pressed": String(!off.has(key(item))),
      onclick: (event) => {
        if (!off.delete(key(item))) off.add(key(item));
        event.currentTarget.setAttribute("aria-pressed", String(!off.has(key(item))));
        redraw();
      } }, mark(item), ...content);
    const byEngine = new Map();
    for (const item of inOrder(items)) (byEngine.get(item.engine) || byEngine.set(item.engine, []).get(item.engine)).push(item);
    return [...byEngine].map(([id, all]) => all.length === 1 ? button(all[0], byId.get(id).name, el("span", { class: "ver", text: version(all[0]) }))
      : el("span", { class: "group", role: "group", "aria-label": `Versions of ${byId.get(id).name}` }, el("span", { text: byId.get(id).name }), ...all.map((item) => button(item, version(item)))));
  }

  function controls() {
    const nodes = [];
    if (sessions().length > 1) {
      nodes.push(el("select", { "aria-label": "Session", onchange: (event) => { lineup = sessions()[event.target.value]; session(); } },
        ...sessions().map((l, i) => el("option", { value: i, text: l.title, selected: l === lineup }))));
    }
    nodes.push(...choices(lineup ? lineup.records : [], hidden.results, draw));
    $("controls").replaceChildren(...nodes);
  }

  function session() {
    const setup = data.shapes.find((s) => s.id === shape);
    $("lineup-sub").textContent = lineup ? `${setup.about}. Measured on ${day(lineup.date)}. ${lineup.hardware}. ${lineup.client}.`
      : `${setup.about}. Nothing is measured on this setup yet.`;
    $("notes-part").hidden = !lineup;
    const special = (key, says) => (lineup ? lineup.records : []).filter((r) => r[key]).map((r) => `${label(r)} ${says(r)}`);
    $("notes").replaceChildren(...(lineup ? lineup.notes : []).concat(
      special("weights", (r) => `serves ${r.weights} and not the model this page is about. Its speed compares; its answers and its score don’t.`),
      special("continued", () => "did its last tests after a second start, because the first run was cut short.")).map((text) => el("li", {}, el("span", { text }))) );
    tests();
    picture(setup);
    glance(setup);
    versions(setup);
    controls();
    draw();
    passes();
  }

  // --- inside one forward pass: what every Spark's GPU ran, on one clock --------------------
  const KINDS = { experts: ["Experts", "--s1"], network: ["Waiting for and combining the Sparks’ results", "--s2"], attention: ["Attention", "--s3"],
    mixing: ["Mixing between layers", "--s4"], drafting: ["Guessing ahead", "--s5"], output: ["Choosing the token", "--s6"], memory: ["Memory lookup", "--s7"],
    copies: ["Copying", "--other"], other: ["Other work", "--other"], idle: ["Nothing running", "--wash"] };
  const kindOf = (group) => KINDS[group] || KINDS.other;
  const recorded = () => data.traces.filter((t) => t.shape === shape);
  const ms = (us) => us >= 100000 ? `${number(us / 1e6, 2)} s` : us >= 100 ? `${number(us / 1000, us >= 10000 ? 1 : 2)} ms` : `${number(us, 1)} µs`;
  const passName = (t) => t.what === "write" ? `Writing, ${t.streams === 1 ? "one request" : `${t.streams} requests at once`}` : `Reading a ${tokens(t.tokens)}-token prompt`;
  let kind = null, view = null, whole = 0, painters = [], drawn = 0;
  const unpacked = new Map();
  function unpack(trace) {
    if (!unpacked.has(trace)) {
      const bytes = Uint8Array.from(atob(trace.kernels), (c) => c.charCodeAt(0));
      unpacked.set(trace, new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).json());
    }
    return unpacked.get(trace);
  }
  // Every pass on show has the same time scale, so a shorter one looks shorter. Times are in tenths of a microsecond.
  function look(from, to) {
    const span = Math.min(whole, Math.max(200, to - from)), start = Math.max(0, Math.min(whole - span, from));
    view = [start, start + span];
    hideTip();
    requestAnimationFrame(() => painters.forEach((paint) => paint()));
  }
  const zoom = (factor, at = (view[0] + view[1]) / 2) => look(at - (at - view[0]) * factor, at + (view[1] - at) * factor);

  const micro = (us) => `${number(us, us < 100 ? 1 : 0)} µs`;
  const marked = (made) => made.layers?.length ? made.layers[0].kernels : [];
  function timeline(trace, made, pick) {
    const rows = Math.max(...made.sparks.map((s) => s.rows)), rowH = rows > 5 ? 6 : 9, lane = rows * rowH + 10, left = 54, top = 20;
    const height = top + made.sparks.length * lane + 18;
    const canvas = el("canvas", { class: "timeline", tabindex: 0, role: "img", style: `height:${height}px`,
      "aria-label": `${passName(trace)} on ${label(trace)}: kernels on each Spark over time. Arrow keys move, plus and minus zoom. The tables below give the times.` });
    let width = 0;
    const X = (t) => left + ((t - view[0]) / (view[1] - view[0])) * (width - left);
    const T = (x) => view[0] + ((x - left) / (width - left)) * (view[1] - view[0]);
    const paint = () => {
      width = canvas.clientWidth;
      if (!width) return;
      const scale = devicePixelRatio || 1, style = getComputedStyle(document.documentElement), ink = (name) => style.getPropertyValue(name);
      const fills = made.names.map(([, group]) => ink(kindOf(group)[1]));
      canvas.width = Math.round(width * scale); canvas.height = Math.round(height * scale);
      const c = canvas.getContext("2d");
      c.scale(scale, scale);
      c.font = `12px ${ink("--mono")}`;
      const span = view[1] - view[0], { size } = nice(span / 10000), digits = Math.max(0, -Math.floor(Math.log10(size) + 1e-9));
      c.textAlign = "center";
      for (let v = Math.ceil(view[0] / 10000 / size) * size; v <= view[1] / 10000 + 1e-9; v += size) {
        c.fillStyle = ink("--grid"); c.fillRect(X(v * 10000), top, 1, height - top - 18);
        c.fillStyle = ink("--ink-2"); c.fillText(number(v, digits), Math.max(left + 8, Math.min(width - 26, X(v * 10000))), height - 4);
      }
      c.textAlign = "right"; c.fillText("ms", width, height - 4); c.textAlign = "left";
      made.sparks.forEach((spark, s) => {
        const y = top + s * lane + 4;
        c.fillStyle = ink("--ink"); c.fillText(`Spark ${s + 1}`, 0, y + (rows * rowH) / 2 + 4);
        c.fillStyle = ink("--wash"); c.fillRect(left, y, Math.max(0, Math.min(width, X(spark.end)) - left), rows * rowH);
        // Kernels thinner than a pixel share it: the kind with the most time in it gives its colour.
        const thin = new Map();
        for (const [start, length, name, row, part] of spark.events) {
          if (start + length < view[0] || start > view[1]) continue;
          const a = Math.max(left, X(start)), b = Math.min(width, X(start + length));
          if (b - a >= 1.5) {
            c.fillStyle = fills[name]; c.fillRect(a, y + row * rowH, b - a - (b - a > 4 ? .5 : 0), rowH - 1);
            if (part !== undefined && b - a >= 8) { c.fillStyle = ink("--ink"); c.fillRect(a, y + row * rowH + rowH - 3, b - a - .5, 2); }
            continue;
          }
          const spot = Math.floor(a) * 64 + row, there = thin.get(spot) || thin.set(spot, new Map()).get(spot);
          there.set(fills[name], (there.get(fills[name]) || 0) + b - a);
        }
        for (const [spot, there] of thin) {
          const [fill, most] = [...there].reduce((x, y) => y[1] > x[1] ? y : x);
          c.globalAlpha = Math.max(.35, Math.min(1, most * 1.5)); c.fillStyle = fill;
          c.fillRect(Math.floor(spot / 64), y + (spot % 64) * rowH, 1, rowH - 1);
        }
        c.globalAlpha = 1;
      });
      let free = left;
      (made.phases.length > 1 ? made.phases : []).forEach(([text, start]) => {
        const x = X(start), wide = c.measureText(text).width;
        if (x < left || x > width) return;
        c.fillStyle = ink("--ink"); c.fillRect(x, 4, 1, height - 22);
        const at = x + 5 + wide > width ? x - wide - 5 : x + 5;
        if (at >= free) { c.fillText(text, at, 13); free = at + wide + 8; }
      });
    };
    const point = (event) => { const box = canvas.getBoundingClientRect(); return [event.clientX - box.left, event.clientY - box.top]; };
    const under = (event) => {
      const [x, y] = point(event), s = Math.floor((y - top) / lane), row = Math.floor((y - top - s * lane - 4) / rowH), spark = made.sparks[s];
      if (!spark || x < left) return null;
      const a = T(x - 2), b = T(x + 2);
      let best = null, most = -1;
      for (const event of spark.events) {
        if (event[0] > b) break;
        const shared = Math.min(b, event[0] + event[1]) - Math.max(a, event[0]);
        if (event[3] === row && shared > most) { best = event; most = shared; }
      }
      return best && most >= 0 ? [best, s] : null;
    };
    const read = (event) => {
      const [best, s] = under(event) || [];
      if (!best) return hideTip();
      const [name, group] = made.names[best[2]];
      showTip(`Spark ${s + 1}, ${number(best[0] / 10000, 3)} ms into the pass`, [{ colour: `var(${kindOf(group)[1]})`, value: ms(best[1] / 10), name: kindOf(group)[0], note: "" }, { colour: "transparent", value: "", name },
        ...(best[4] === undefined ? [] : [{ colour: "transparent", value: "", name: "Select it to see inside" }])], event.clientX, event.clientY);
    };
    let held = null;
    canvas.addEventListener("pointerdown", (event) => { held = [event.clientX, ...view]; canvas.setPointerCapture(event.pointerId); });
    canvas.addEventListener("pointermove", (event) => {
      if (!held) return read(event);
      const by = ((held[0] - event.clientX) / (width - left)) * (held[2] - held[1]);
      if (Math.abs(held[0] - event.clientX) > 2) look(held[1] + by, held[2] + by);
    });
    canvas.addEventListener("pointerup", (event) => {
      const still = held && Math.abs(held[0] - event.clientX) <= 2, [best] = (still && under(event)) || [];
      if (best && best[4] !== undefined) pick(best[4]);
      held = null;
    });
    canvas.addEventListener("pointercancel", () => { held = null; });
    canvas.addEventListener("pointerleave", hideTip);
    canvas.addEventListener("dblclick", (event) => zoom(.4, T(point(event)[0])));
    canvas.addEventListener("wheel", (event) => {  // pinching on a trackpad arrives as a wheel with Ctrl held
      if (!event.ctrlKey && !event.metaKey) return;
      event.preventDefault();
      zoom(Math.exp(event.deltaY / 150), T(point(event)[0]));
    }, { passive: false });
    canvas.addEventListener("keydown", (event) => {
      const step = (view[1] - view[0]) / 5, act = { ArrowLeft: () => look(view[0] - step, view[1] - step), ArrowRight: () => look(view[0] + step, view[1] + step),
        "+": () => zoom(.5), "=": () => zoom(.5), "-": () => zoom(2), 0: () => look(0, whole) }[event.key];
      if (act && !event.ctrlKey && !event.metaKey) { event.preventDefault(); act(); }
    });
    return [canvas, paint];
  }

  // The optional layer: how the kernels with marks inside them spend their time. The marks come from
  // another recording, so a kernel here stands for all its launches and has no place on the clock.
  function insides(made) {
    const kernels = marked(made);
    if (!kernels.length) return null;
    const ran = kernels.map((kernel, index) => ({ ...kernel, index, runs: 0, us: 0, name: "" }));
    for (const spark of made.sparks) for (const [, length, name, , part] of spark.events) {
      if (part !== undefined) { ran[part].runs += 1; ran[part].us += length / 10; ran[part].name = made.names[name][0]; }
    }
    const order = ran.filter((k) => k.runs).sort((a, b) => b.us - a.us);
    if (!order.length) return null;
    const twice = new Set(order.map((k) => k.name).filter((name, i, all) => all.indexOf(name) !== i));
    const body = el("div", {}), node = el("section", { class: "inside" });
    const show = (index) => {
      const k = ran[index], cells = k.parts[0][2].length, unmarked = k.parts.length - 1;
      choice.value = String(index);
      body.replaceChildren(
        el("div", { class: "parts", role: "table", "aria-label": `Parts of ${k.name}` }, ...k.parts.map(([name, share, slices], i) => el("div", { role: "row", class: i === unmarked ? "un" : null },
          el("span", { role: "rowheader", text: { "not marked": "Not marked", "other marks": "Other marks" }[name] || name }),
          el("svg:svg", { class: "strip", viewBox: `0 0 ${cells} 1`, preserveAspectRatio: "none", "shape-rendering": "crispEdges", "aria-hidden": "true", onpointerleave: hideTip, onpointermove: (event) => {
            const box = event.currentTarget.getBoundingClientRect(), at = Math.max(0, Math.min(cells - 1, Math.floor((event.clientX - box.left) / box.width * cells)));
            showTip(`${number(100 * at / cells)} to ${number(100 * (at + 1) / cells)}% of the way through`, [{ colour: "transparent", value: `${slices[at]}%`, name: `of its running threads: ${name}` }], event.clientX, event.clientY);
          } }, ...slices.map((value, x) => el("svg:rect", { x, width: 1, height: 1, "fill-opacity": value / 100 }))),
          el("b", { role: "cell", text: `${number(share, share < 10 ? 1 : 0)}%` })))),
        el("p", { class: "gaps", text: `From the kernel’s start on the left to its end on the right. The darker, the more of the threads running then are in that part. An average of ${number(k.launches)} launches, matched by the kernel’s name and size. With the marks being recorded it took ${micro(k.length_us)}; in this pass it took ${micro(k.us / k.runs)} on average.` }));
    };
    const choice = el("select", { "aria-label": "Kernel", onchange: (event) => show(Number(event.target.value)) },
      ...order.map((k) => el("option", { value: k.index, text: twice.has(k.name) ? `${k.name} (${k.size})` : k.name })));
    node.append(el("h5", { text: "Inside a kernel" }),
      el("p", { class: "sub", text: `This engine marks the parts of ${order.length === 1 ? "one of its kernels" : `${order.length} of its kernels`} for NVIDIA’s IKET, which was recorded in another run of the same build. ${order.length === 1 ? "It is" : "They are"} underlined above.` }), choice, body);
    show(order[0].index);
    return { node, show };
  }

  function passCard(trace, made) {
    const n = made.sparks.length, mean = (f) => made.sparks.reduce((sum, s) => sum + f(s), 0) / n;
    const all = mean((s) => s.share_us.all), groups = [...new Set(made.sparks.flatMap((s) => Object.keys(s.share_us)))].filter((g) => g !== "all");
    const time = (g) => mean((s) => s.share_us[g] || 0);
    const order = Object.keys(KINDS), used = groups.sort((a, b) => order.indexOf(a) - order.indexOf(b));
    for (const spark of made.sparks) spark.end = spark.events.reduce((most, [start, length]) => Math.max(most, start + length), 0);
    const deeper = insides(made), [canvas, paint] = timeline(trace, made, (index) => deeper?.show(index));
    const gap = trace.gap_ms, slower = gap ? 100 * (gap.recording / gap.otherwise - 1) : null;
    const totals = new Map();
    for (const spark of made.sparks) for (const [, length, name] of spark.events) { const t = totals.get(name) || totals.set(name, [0, 0]).get(name); t[0] += 1; t[1] += length / 10; }
    const top = [...totals].sort((a, b) => b[1][1] - a[1][1]).slice(0, 25);
    const facts = [`${ms(trace.length_us)} from start to end`,
      trace.step_tokens ? `about ${number(trace.step_tokens, 1)} tokens ${trace.streams === 1 ? "" : "for each request "}at this speed` : null,
      `${number(mean((s) => s.events.length))} kernels and copies on ${n === 1 ? "the" : "each"} Spark`,
      `two or more running at once for ${number(100 * mean((s) => s.together_us) / all)}% of the time`].filter(Boolean);
    const on = trace.machines ? `Recorded on ${model(trace)}, kernel ${machine(trace, "kernel")}, NVIDIA driver ${machine(trace, "driver")}.` : "The kernel and driver were not recorded.";
    const card = el("article", { class: "card" }, el("h4", { text: label(trace) }),
      el("p", { class: "sub", text: `${facts.join(", ")}. ${on}` }),
      trace.note ? el("p", { class: "gaps" }, el("b", { text: trace.note })) : null,
      el("ul", { class: "legend kinds" }, ...used.map((g) => el("li", {}, el("span", { style: `background:var(${kindOf(g)[1]})` }), `${kindOf(g)[0]} `, el("b", { text: `${number(100 * time(g) / all, time(g) / all < .1 ? 1 : 0)}%` })))),
      canvas,
      el("p", { class: "gaps", text: [n > 1 ? `The Sparks’ clocks were matched to within ${number(trace.clock_error_us)} µs.` : "",
        slower === null ? "" : slower < 3 ? "Recording did not slow the engine measurably." : `Recording slowed the engine by about ${number(slower)}%.`].filter(Boolean).join(" ") }),
      deeper && deeper.node,
      el("details", {}, el("summary", { text: "Where the time goes on each Spark, in milliseconds" }), el("div", { class: "scroll" }, table(
        [{ t: "Kind of work" }, ...made.sparks.map((_, i) => ({ t: `Spark ${i + 1}`, n: true }))],
        [...used, "all"].map((g) => [g === "all" ? "Whole pass" : kindOf(g)[0], ...made.sparks.map((s) => number((s.share_us[g] || 0) / 1000, 2))])))),
      el("details", {}, el("summary", { text: `The ${top.length} kernels that take the most time, on average on a Spark` }), el("div", { class: "scroll" }, table(
        [{ t: "Kernel" }, { t: "Kind of work" }, { t: "Runs", n: true }, { t: "Milliseconds in all", n: true }],
        top.map(([name, [runs, us]]) => [made.names[name][0], kindOf(made.names[name][1])[0], number(runs / n), number(us / n / 1000, 2)])))));
    return [card, paint];
  }

  async function passes(fresh = true) {
    const turn = ++drawn, here = recorded(), kinds = [...new Map(here.map((t) => [t.kind, t])).values()];
    if (!kinds.some((t) => t.kind === kind)) kind = kinds.length ? kinds[0].kind : null;
    const chosen = here.filter((t) => t.kind === kind);
    const drawnNow = inOrder(chosen.filter((t) => !hidden.passes.has(key(t))));
    $("passes-sub").textContent = here.length ? "Every kernel each GPU ran, from left to right, on one clock. All engines have the same time scale. The recorder sees the GPUs and not the network cards, so a transfer shows as the kernel that waits for it."
      : "No engine has been recorded on this setup yet.";
    const button = (text, act) => el("button", { class: "chip", type: "button", text, onclick: act });
    $("passes-controls").replaceChildren(...kinds.map((t) => el("button", { class: "chip pick", type: "button", "aria-pressed": String(t.kind === kind), text: passName(t),
      onclick: () => { kind = t.kind; passes(); } })), ...(chosen.length > 1 ? choices(chosen, hidden.passes, () => passes(false)) : []), ...(drawnNow.length ? [el("span", { class: "zoom" }, button("Zoom in", () => zoom(.5)), button("Zoom out", () => zoom(2)), button("Whole pass", () => look(0, whole)))] : []));
    const made = await Promise.all(drawnNow.map(unpack));
    if (turn !== drawn) return;  // another setup or pass was chosen meanwhile
    whole = Math.max(200, ...drawnNow.map((t) => t.length_us * 10));
    if (fresh || !view) view = [0, whole];
    const cards = drawnNow.map((trace, i) => passCard(trace, made[i]));
    painters = cards.map(([, paint]) => paint);
    $("passes").replaceChildren(...cards.map(([card]) => card));
    look(...view);
  }

  // --- the setups, and each engine's version on the one chosen ------------------------------
  function choose(id) {
    shape = id;
    lineup = sessions()[0] || null;
    history.replaceState(null, "", `#${id}`);
    for (const tab of $("shapes").children) tab.setAttribute("aria-pressed", String(tab.dataset.shape === id));
    session();
  }
  // Which form of each test the figures came from. Only figures from the same form share a chart.
  function tests() {
    const rows = lineup ? lineup.metrics.map((metric) => {
      const spec = CHARTS.find((c) => c.metric === metric), outcome = OUTCOMES.find((t) => t.metric === metric);
      const found = new Set(lineup.records.flatMap((r) => Object.values(r.metrics[metric] ? r.tests[metric] : {}).map((id) => id.replace(/ [0-9a-f]{8}(?= |$)/, ""))));
      const about = outcome && setup(lineup.records, metric);
      return [spec ? spec.title : typeof outcome.head === "function" ? outcome.head(about) : outcome.head, [...found].join(", ") || "No results"];
    }) : [];
    const tools = [...new Set((lineup ? lineup.records : []).map((r) => r.sonar && `Sonar ${r.sonar}`).filter(Boolean))].join(", ");
    $("tests").replaceChildren(...(lineup ? [el("summary", { text: "The version of each test" }),
      el("p", { class: "gaps", text: `Measured with ${tools || lineup.tool}. When a change to a test could change its result, the test gets a new version, and a chart only shows engines measured with the same one.` }),
      el("div", { class: "scroll" }, table([{ t: "Test" }, { t: "Version" }], rows))] : []));
  }
  const here = () => engines.filter((e) => e.on[shape]);
  function versions(setup) {
    const listed = here(), measured = listed.filter((e) => e.on[shape].results.length).length;
    $("engines-sub").textContent = `${listed.length === 1 ? "One engine runs" : `${listed.length} engines run`} DeepSeek’s published weights with its own arithmetic on ${setup.name}, by their own code or documents. ${measured ? `${measured} of them ${measured === 1 ? "has" : "have"} results here.` : "None has results here yet."}`;
    const proof = (part) => [`${part.text} `, link(part.source, "source")];
    $("engines").replaceChildren(table(
      [{ t: "Engine" }, { t: "Current version" }, { t: "Results here" }, { t: "Weights", c: "proof" }, { t: "Math", c: "proof" }, { t: "Runs on" }],
      listed.map((e) => {
        const on = e.on[shape];
        return [
          [mark({ engine: e.id, age: 0 }, false), link(e.url, e.name), e.mode ? el("span", { class: "small", text: `Listed ${e.mode}` }) : null].filter(Boolean),
          [el("span", { class: "ver" }, link(e.current.url, version({ version: e.current.version }))),
            el("span", { class: "small", text: e.current.version.includes(",") ? e.current.version.replace(/^[^,]*, /, "").replace(/^./, (c) => c.toUpperCase()) : e.current.published ? day(e.current.published) : "" }),
            e.reviewed && e.reviewed !== e.current.version ? el("span", { class: "small", text: `Weights, math and setups checked at ${e.reviewed}` }) : null].filter(Boolean),
          on.results.length ? on.results.map((r) => el("div", { class: "result" }, el("span", { class: "ver", text: version(r) }), state(r.state)))
            : [state("unmeasured"), e.waiting?.[shape] ? el("span", { class: "small", text: e.waiting[shape] }) : null].filter(Boolean),
          proof(e.weights), proof(e.math),
          el("div", { class: "tags" }, ...data.shapes.filter((s) => e.setups[s.id]).map((s) => el("a", { href: e.setups[s.id], class: s.id === shape ? "here" : null, title: `Where ${e.name} says so`, text: s.name }))),
        ];
      })));
  }

  const switched = (id) => id.endsWith("-switched");
  function glance(setup) {
    const listed = here(), measured = listed.filter((e) => e.on[shape].results.length), runs = new Set(sessions().flatMap((l) => l.records.map(key)));
    const tile = (k, v, d) => el("div", { class: "tile" }, el("div", { class: "k", text: k }), el("div", { class: "v", text: v }), el("div", { class: "d", text: d }));
    const records = lineup ? lineup.records : [], known = records.filter((r) => r.machines);
    const fact = (k, read, note) => {
      const found = several(known.map(read).filter(Boolean));
      return tile(k, found.join(", ") || "Not recorded", known.length < records.length ? `Not recorded for ${records.length - known.length} of ${records.length} results` : note);
    };
    $("live-name").textContent = setup.name;
    $("live-src").textContent = setup.about;
    document.querySelector(".live-box").classList.toggle("empty", !lineup);
    $("tiles").replaceChildren(tile("Engines", String(listed.length), `${listed.length === 1 ? "runs" : "run"} on this setup`),
      tile("Measured", String(measured.length), runs.size > measured.length ? `engines, in ${runs.size} versions` : measured.length === 1 ? "engine has results" : "engines have results"),
      tile("Last measured", lineup ? new Date(`${lineup.date}T00:00:00Z`).toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" }) : "–", lineup ? lineup.date.slice(0, 4) : "nothing on this setup yet"));
    $("machine-tiles").hidden = !known.length;
    $("machine-none").hidden = !lineup || Boolean(known.length);
    $("machine-tiles").replaceChildren(fact("Spark", model, "every Spark’s exact model"), fact("Kernel", (r) => machine(r, "kernel"), "on every Spark"), fact("NVIDIA driver", (r) => machine(r, "driver"), "on every Spark"));
  }

  // The Sparks and their cables, drawn as on switchle.ss. Everything in it is a number from this file.
  function picture(setup) {
    const n = setup.sparks, hub = switched(setup.id), cx = 220, cy = 200, R = n > 6 ? 150 : 142, k = n === 1 ? 2.2 : n <= 4 ? 1.6 : n <= 6 ? 1.34 : 1.08;
    const turn = hub ? -90 : n % 2 ? -90 : -90 - 180 / n;
    const at = n === 1 ? [[cx, cy]] : Array.from({ length: n }, (_, i) => { const a = (turn + i * 360 / n) * Math.PI / 180; return [cx + R * Math.cos(a), cy + R * Math.sin(a)]; });
    const cables = hub ? at.map(([x, y]) => `M${x},${y} L${cx},${cy}`) : n === 1 ? [] : n === 2 ? [`M${at[0]} L${at[1]}`]
      : at.map((p, i) => n === 3 ? `M${p} L${at[(i + 1) % n]}` : `M${p} A${R},${R} 0 0 1 ${at[(i + 1) % n]}`);
    const svg = $("fabric-svg"), text = (cls, x, y, words) => el("svg:text", { class: cls, x, y, text: words });
    const pattern = el("svg:pattern", { id: "foam", width: 2.6, height: 2.6, patternUnits: "userSpaceOnUse", patternTransform: "matrix(1 -0.5 0 1 0 0)" },
      el("svg:circle", { cx: .7, cy: .7, r: .42 }), el("svg:circle", { cx: 2, cy: 1.9, r: .36 }));
    svg.replaceChildren(el("svg:defs", {}, pattern), el("svg:circle", { cx, cy, r: R, fill: "none", stroke: "var(--line)", "stroke-dasharray": "1 7" }));
    cables.forEach((d, i) => svg.append(el("svg:path", { class: "cable-glow", d }), el("svg:path", { class: "cable", d, style: `animation-delay:${i * 70}ms` })));
    if (!still) cables.forEach((path, i) => {
      const dur = (hub ? 1.5 : 2.3) + (i % 3) * .17;
      for (const [begin, more] of [[i * .31, {}], [i * .31 + dur / 2, { keyPoints: "1;0", keyTimes: "0;1", calcMode: "linear" }]]) {
        svg.append(el("svg:circle", { class: "pulse", r: 2.6 }, el("svg:animateMotion", { dur: `${dur}s`, begin: `-${begin.toFixed(2)}s`, repeatCount: "indefinite", path, ...more })));
      }
    });
    if (hub) svg.append(el("svg:g", { class: "hub" }, el("svg:rect", { x: cx - 37, y: cy - 17, width: 74, height: 34, rx: 17 }), text("", cx, cy + 4, "switch")));
    else if (n > 2) svg.append(el("svg:circle", { class: "hub-ghost", cx, cy, r: 48 }), text("hub-label", cx, cy + 4, "no switch"));
    else svg.append(text("hub-label", cx, n === 1 ? cy + 96 : cy + 30, n === 1 ? "no switch, no cables" : "one cable"));
    at.forEach(([x, y], i) => {
      const poly = (cls, points) => el("svg:polygon", { class: cls, points: points.map(([a, b]) => `${(x + a * k).toFixed(1)},${(y + b * k).toFixed(1)}`).join(" ") });
      const face = (u0, u1, v0, v1) => [[u0, v0], [u1, v0], [u1, v1], [u0, v1]].map(([u, v]) => [26 * u, 7.5 - 13 * u + 11 * v]);
      svg.append(el("svg:g", { class: "node", style: `transform-origin:${x}px ${y}px;animation-delay:${i * 60}ms` },
        poly("shade", [[0, -3], [29, 11.5], [0, 26], [-29, 11.5]]), poly("flank", [[-26, -5.5], [0, 7.5], [0, 18.5], [-26, 5.5]]),
        poly("face", face(0, 1, 0, 1)), poly("foam", face(.25, .75, .1, .9)), poly("grip", face(.07, .2, .2, .8)), poly("grip", face(.8, .93, .2, .8)),
        poly("lid", [[0, -18.5], [26, -5.5], [0, 7.5], [-26, -5.5]]),
        el("svg:text", { x, y: y - 2.2 * k, style: `font-size:${(8.4 * k).toFixed(1)}px`, text: String(i + 1) })));
    });
    $("fabric-name").textContent = setup.name;
    $("fabric-how").textContent = setup.about;
    const kinds = [["switchless", data.shapes.filter((s) => !switched(s.id))], ["switched", data.shapes.filter((s) => switched(s.id))]];
    const pick = (text, on, id, name) => el("button", { type: "button", "aria-pressed": String(on), "aria-label": name, text, onclick: () => choose(id) });
    $("fabric").replaceChildren(...kinds.map(([name, all]) => pick(name, all.includes(setup), (all.includes(setup) ? setup : name === "switched" ? all[0] : all[all.length - 1]).id)));
    $("sparks").replaceChildren(el("span", { text: "Sparks" }), ...kinds.find(([, all]) => all.includes(setup))[1].map((s) => pick(String(s.sparks), s === setup, s.id, s.about)));
  }

  // --- the parts that do not change --------------------------------------------------------
  $("model").textContent = data.model.name;
  $("private").hidden = !data.private;
  $("shapes").append(...data.shapes.map((s) => el("button", { class: "tab", type: "button", "data-shape": s.id, "aria-pressed": String(s.id === shape), title: s.about, onclick: () => choose(s.id) },
    s.name, el("span", { text: String(engines.filter((e) => e.on[s.id]).length) }))));
  // "Weights: the values …" reads as a name and what it asks.
  $("rules").append(...data.rules.map((text) => { const [, name, rest] = /^([^:.]{1,60}): (.*)$/.exec(text) || [null, null, text];
    return el("li", {}, el("div", {}, name ? el("b", { text: name }) : null, name ? rest.replace(/^./, (c) => c.toUpperCase()) : rest)); }));
  const newest = data.lineups[0];
  $("foot").append(`Built on ${day(data.built)}. Current versions checked on ${day(engines.map((e) => e.current.checked).sort()[0])}.`,
    ...(newest ? [` Measured with ${newest.tool}; `, link(newest.source, "the raw records are public"), "."] : []));
  session();
  $("theme").addEventListener("click", () => {
    const theme = document.documentElement.dataset.theme === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem("sonar-theme", theme); } catch { /* it lasts for this visit */ }
    painters.forEach((paint) => paint());
  });
  let last = innerWidth;
  addEventListener("resize", () => { if (innerWidth !== last) { last = innerWidth; draw(); painters.forEach((paint) => paint()); } });
  document.fonts?.ready.then(() => painters.forEach((paint) => paint()));
})();
