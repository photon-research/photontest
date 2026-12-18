// PhotonTest share service: one Cloudflare Worker and one D1 database (schema.sql).
//   POST   /api/share        store a page, answer {id, url, token}
//   GET    /api/share/<id>   the page data (JSON)
//   PUT    /api/share/<id>   replace it (Authorization: Bearer <token>)
//   DELETE /api/share/<id>   delete it (same token)
//   GET    /r/<id>           the page;  GET /r/terms  the share terms
//   GET    /r/<id>/card.png  the link preview picture (drawn by the client, 1200x630 PNG)
//   GET    /r/<id>/badge.svg a badge for READMEs and posts
// The page data is what `photontest share` showed its user before upload (photontest/share.py, build_payload).
// The page is plain HTML and SVG drawn here: no JavaScript, every user string escaped.

export const LIMITS = {
  requestBytes: 480000, bodyBytes: 256000, cardBytes: 150000, scriptBytes: 100000, title: 100, label: 40, value: 120, points: 1500, years: 80,
  strategies: 50, settings: 30, top: 10, dataFiles: 20, perHour: 20, updateSeconds: 60,
};
const SITE = "https://photonresearch.dev";
const GITHUB = "https://github.com/photon-research/photontest";
const CONTACT = "photonresearchhq@gmail.com";
const INSTALL = `git clone ${GITHUB}.git
cd photontest
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[data,research]"
python -m pip install ./rust_core
photontest quickstart`;
const ID = "[0-9A-Za-z]{10}";

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const path = url.pathname.replace(/\/+$/, "") || "/";
    const method = request.method;
    try {
      if (path === "/api/share") {
        return method === "POST" ? await create(request, env, url) : json(405, { error: "use POST" });
      }
      let match = path.match(new RegExp(`^/api/share/(${ID})$`));
      if (match) {
        if (method === "GET") return await read(env, match[1]);
        if (method === "PUT") return await replace(request, env, url, match[1]);
        if (method === "DELETE") return await remove(request, env, match[1]);
        return json(405, { error: "use GET, PUT or DELETE" });
      }
      if (path.startsWith("/api/")) return json(404, { error: "not found" });
      if (method !== "GET" && method !== "HEAD") return json(405, { error: "use GET" });
      if (path === "/r/terms") return html(200, termsPage(), { index: true });
      match = path.match(new RegExp(`^/r/(${ID})$`));
      if (match) return await page(env, url, match[1]);
      match = path.match(new RegExp(`^/r/(${ID})/(card\\.png|badge\\.svg)$`));
      if (match) return await (match[2] === "card.png" ? card(env, match[1]) : badge(env, match[1]));
      return html(404, missingPage("This page does not exist."));
    } catch (error) {
      if (error instanceof Refusal) return json(error.status, { error: error.message });
      console.error(error);
      return json(503, { error: "the share service is busy or full right now; try again later" });
    }
  },
};

class Refusal extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

// --- API --------------------------------------------------------------------------------------------------------------

async function create(request, env, url) {
  const { body, picture } = await readPayload(request);
  const ipHour = await sha256(`${env.SALT || ""}|${request.headers.get("CF-Connecting-IP") || ""}|`
    + new Date().toISOString().slice(0, 13));
  const sent = await env.DB.prepare("SELECT COUNT(*) AS n FROM shares WHERE ip_hour = ?").bind(ipHour).first();
  if (sent && sent.n >= LIMITS.perHour) {
    throw new Refusal(429, `at most ${LIMITS.perHour} new pages an hour from one place; try again later`);
  }
  const id = randomId();
  const token = randomToken();
  const now = new Date().toISOString();
  const text = JSON.stringify(body);
  await env.DB.prepare("INSERT INTO shares (id, token_hash, ip_hour, kind, public, deleted, title, created, updated, "
    + "size, body, card) VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?)")
    .bind(id, await sha256(token), ipHour, body.kind, body.public ? 1 : 0, body.title, now, now, bytes(text), text,
      picture).run();
  return json(201, { id, url: `${url.origin}/r/${id}`, token });
}

async function read(env, id) {
  const row = await env.DB.prepare("SELECT deleted, body FROM shares WHERE id = ?").bind(id).first();
  if (!row) return json(404, { error: "no such share" });
  if (row.deleted) return json(410, { error: "deleted by the person who shared it" });
  return new Response(row.body, { headers: { "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store" } });
}

async function replace(request, env, url, id) {
  const row = await owned(request, env, id);
  if (Date.now() - Date.parse(row.updated) < LIMITS.updateSeconds * 1000) {
    throw new Refusal(429, `a page can change at most once a minute; try again in a minute`);
  }
  const { body, picture } = await readPayload(request);
  const text = JSON.stringify(body);
  await env.DB.prepare("UPDATE shares SET kind = ?, public = ?, title = ?, updated = ?, size = ?, body = ?, card = ? "
    + "WHERE id = ?")
    .bind(body.kind, body.public ? 1 : 0, body.title, new Date().toISOString(), bytes(text), text, picture, id).run();
  return json(200, { id, url: `${url.origin}/r/${id}` });
}

async function remove(request, env, id) {
  await owned(request, env, id);
  // The row stays (so the hourly limit still counts it); everything the user sent goes.
  await env.DB.prepare("UPDATE shares SET deleted = 1, title = '', body = '', card = NULL, size = 0, updated = ? "
    + "WHERE id = ?")
    .bind(new Date().toISOString(), id).run();
  return new Response(null, { status: 204 });
}

async function owned(request, env, id) {
  const row = await env.DB.prepare("SELECT token_hash, deleted, updated FROM shares WHERE id = ?").bind(id).first();
  if (!row) throw new Refusal(404, "no such share");
  if (row.deleted) throw new Refusal(410, "this page was deleted");
  const token = (request.headers.get("Authorization") || "").replace(/^Bearer\s+/i, "");
  if (!token || await sha256(token) !== row.token_hash) throw new Refusal(403, "wrong token for this page");
  return row;
}

// The request is the page data plus, optionally, `card`: the link preview picture as base64 PNG.
async function readPayload(request) {
  if (Number(request.headers.get("Content-Length") || 0) > LIMITS.requestBytes) throw tooBig();
  const text = await request.text();
  if (bytes(text) > LIMITS.requestBytes) throw tooBig();
  let body;
  try {
    body = JSON.parse(text);
  } catch {
    throw new Refusal(400, "the page data is not JSON");
  }
  let picture = null;
  if (isObject(body) && "card" in body) {
    picture = readCard(body.card);
    delete body.card;
  }
  const problem = validate(body);
  if (problem) throw new Refusal(400, problem);
  if (bytes(JSON.stringify(body)) > LIMITS.bodyBytes) throw tooBig();
  return { body, picture };
}

const tooBig = () => new Refusal(413, `the page data is over ${LIMITS.bodyBytes / 1000} KB`);

export function readCard(value) {
  let raw;
  try {
    raw = Uint8Array.from(atob(String(value)), (c) => c.charCodeAt(0));
  } catch {
    throw new Refusal(400, "the link picture is not base64");
  }
  const png = [137, 80, 78, 71, 13, 10, 26, 10];
  const view = new DataView(raw.buffer);
  if (raw.length > LIMITS.cardBytes) throw new Refusal(413, `the link picture is over ${LIMITS.cardBytes / 1000} KB`);
  if (raw.length < 24 || !png.every((n, i) => raw[i] === n) || view.getUint32(16) !== 1200
    || view.getUint32(20) !== 630) throw new Refusal(400, "the link picture must be a 1200x630 PNG");
  return raw;
}

// --- the page data: exactly the fields photontest/share.py sends -------------------------------------------------------

const DATE = /^\d{4}-\d{2}-\d{2}( \d{2}:\d{2})?$/;
const METRICS = ["annual_return", "max_drawdown", "sharpe", "sortino", "underwater_days", "total_return", "trades",
  "win_rate", "correlation", "beta"];
const TOP = ["v", "kind", "title", "made_with", "period", "metrics", "equity", "benchmark", "years", "strategies",
  "trades", "settings", "script", "public", "theme"];
const THEMES = ["paper", "dark"];
const TRADES = ["count", "long", "short", "per_year", "win_rate", "profit_factor", "avg_trade", "avg_trade_net",
  "avg_hold_days",
  "symbols", "top"];
const isObject = (x) => x !== null && typeof x === "object" && !Array.isArray(x);
const isNumber = (x) => typeof x === "number" && Number.isFinite(x);
const numberOrNull = (x) => x === null || isNumber(x);
const text = (x, max) => typeof x === "string" && x.length <= max;
const pair = (x, a, b) => Array.isArray(x) && x.length === 2 && text(x[0], a) && text(x[1], b);
const fields = (x, allowed, required = allowed) => isObject(x)
  && Object.keys(x).every((k) => allowed.includes(k)) && required.every((k) => k in x);
const metricsOk = (x) => fields(x, METRICS, []) && Object.values(x).every(numberOrNull);
const curve = (x, length) => Array.isArray(x) && x.length === length && x.every((v) => isNumber(v) && v > 0);

export function validate(p) {
  const bad = (name) => `the page data has a bad "${name}" field; update PhotonTest and share again`;
  if (!fields(p, TOP, TOP.filter((k) => k !== "theme"))) return "the page data has unknown or missing fields; update PhotonTest and share again";
  if (p.v !== 1) return "this page format is not supported; update PhotonTest and share again";
  if (p.kind !== "backtest") return "only backtests can be shared for now";
  if (!text(p.title, LIMITS.title)) return bad("title");
  const made = p.made_with;
  if (!fields(made, ["photontest", "core"], ["photontest"]) || !text(made.photontest, 30)
    || (made.core !== undefined && !text(made.core, 20))) return bad("made_with");
  const period = p.period;
  if (!fields(period, ["first", "last", "bars"]) || !DATE.test(period.first) || !DATE.test(period.last)
    || !text(period.bars, 20)) return bad("period");
  if (!metricsOk(p.metrics)) return bad("metrics");
  const equity = p.equity;
  if (!fields(equity, ["t", "v"]) || !Array.isArray(equity.t) || equity.t.length < 2
    || equity.t.length > LIMITS.points || !equity.t.every((t) => typeof t === "string" && DATE.test(t))
    || !curve(equity.v, equity.t.length)) return bad("equity");
  const benchmark = p.benchmark;
  if (benchmark !== null && (!fields(benchmark, ["name", "v", "metrics"]) || !text(benchmark.name, LIMITS.label)
    || !curve(benchmark.v, equity.t.length) || !metricsOk(benchmark.metrics))) return bad("benchmark");
  if (!Array.isArray(p.years) || p.years.length > LIMITS.years || !p.years.every((y) =>
    fields(y, ["y", "r", "b", "m", "part"], ["y", "r"]) && Number.isInteger(y.y) && numberOrNull(y.r)
    && (y.b === undefined || numberOrNull(y.b)) && (y.part === undefined || y.part === true)
    && (y.m === undefined || (Array.isArray(y.m) && y.m.length === 12 && y.m.every(numberOrNull))))) return bad("years");
  if (!Array.isArray(p.strategies) || p.strategies.length > LIMITS.strategies || !p.strategies.every((s) =>
    fields(s, ["name", "trades", "annual_return", "max_drawdown", "sharpe"]) && text(s.name, LIMITS.label)
    && ["trades", "annual_return", "max_drawdown", "sharpe"].every((k) => numberOrNull(s[k])))) {
    return bad("strategies");
  }
  const trades = p.trades;
  if (trades !== null && (!fields(trades, TRADES, ["count", "top"])
    || !Object.entries(trades).every(([k, v]) => k === "top" || numberOrNull(v))
    || !Array.isArray(trades.top) || trades.top.length > LIMITS.top
    || !trades.top.every((r) => Array.isArray(r) && r.length === 2 && text(r[0], LIMITS.label)
      && Number.isInteger(r[1])))) return bad("trades");
  if (!Array.isArray(p.settings) || p.settings.length > LIMITS.settings
    || !p.settings.every((r) => pair(r, LIMITS.label, LIMITS.value))) return bad("settings");
  const script = p.script;
  if (script !== null && (!fields(script, ["name", "text", "data_files"]) || !text(script.name, LIMITS.label)
    || typeof script.text !== "string" || bytes(script.text) > LIMITS.scriptBytes
    || !Array.isArray(script.data_files) || script.data_files.length > LIMITS.dataFiles
    || !script.data_files.every((f) => text(f, LIMITS.value)))) return bad("script");
  if (typeof p.public !== "boolean") return bad("public");
  if (p.theme !== undefined && !THEMES.includes(p.theme)) return bad("theme");
  return null;
}

// --- pages -----------------------------------------------------------------------------------------------------------

async function page(env, url, id) {
  const row = await env.DB.prepare("SELECT deleted, public, created, updated, body, card IS NOT NULL AS has_card "
    + "FROM shares WHERE id = ?").bind(id).first();
  if (!row) return html(404, missingPage("This page does not exist."));
  if (row.deleted) return html(410, missingPage("The person who shared this page deleted it."));
  const p = JSON.parse(row.body);
  return html(200, sharePage(p, id, `${url.origin}/r/${id}`, row), { index: Boolean(row.public) });
}

async function card(env, id) {
  const row = await env.DB.prepare("SELECT deleted, public, card FROM shares WHERE id = ?").bind(id).first();
  if (!row || row.deleted || !row.card) return json(row && row.deleted ? 410 : 404, { error: "no picture" });
  const headers = { "Content-Type": "image/png", "Cache-Control": "public, max-age=300",
    "X-Content-Type-Options": "nosniff" };
  if (!row.public) headers["X-Robots-Tag"] = "noindex";
  return new Response(new Uint8Array(row.card), { headers });
}

// A badge in the usual README style: "PhotonTest" on the left, the page's two key numbers on the right.
async function badge(env, id) {
  const row = await env.DB.prepare("SELECT deleted, body FROM shares WHERE id = ?").bind(id).first();
  if (!row || row.deleted) return json(row ? 410 : 404, { error: "no such share" });
  const p = JSON.parse(row.body);
  const left = "PhotonTest";
  const right = `${pct(p.metrics.annual_return)}/yr · Sharpe ${fixed(p.metrics.sharpe)}`;
  const size = (s) => Math.round([...s].reduce((sum, c) => sum + (/[il.:·|' ]/.test(c) ? 4 : c === "%" ? 11
    : /[mwMW]/.test(c) ? 10 : /[A-Z]/.test(c) ? 7.5 : 6.8), 0) + 12);
  const a = size(left);
  const b = size(right);
  const label = `PhotonTest backtest: ${p.title}: ${right}`;
  const c = p.theme === "dark" ? { left: "#0B0F1A", leftText: "#E8EDF5", right: "#FFD166", rightText: "#0B0F1A" }
    : { left: "#1C1B19", leftText: "#F6F2E9", right: "#B3361F", rightText: "#FBF8F2" };
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${a + b}" height="20" role="img" aria-label="${esc(label)}">
<title>${esc(label)}</title><clipPath id="r"><rect width="${a + b}" height="20" rx="3"/></clipPath>
<g clip-path="url(#r)"><rect width="${a}" height="20" fill="${c.left}"/><rect x="${a}" width="${b}" height="20" fill="${c.right}"/></g>
<g text-anchor="middle" font-family="Verdana,Geneva,DejaVu Sans,sans-serif" font-size="11">
<text x="${a / 2}" y="14" fill="${c.leftText}">${left}</text><text x="${a + b / 2}" y="14" fill="${c.rightText}">${esc(right)}</text></g></svg>`;
  return new Response(svg, { headers: { "Content-Type": "image/svg+xml; charset=utf-8",
    "Cache-Control": "public, max-age=300", "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'" } });
}

function sharePage(p, id, pageUrl, row) {
  const m = p.metrics;
  const b = p.benchmark;
  const years = `${p.period.first.slice(0, 4)}-${p.period.last.slice(0, 4)}`;
  const describe = `${pct(m.annual_return)} a year, worst drop ${pct(m.max_drawdown)}, Sharpe ${fixed(m.sharpe)}, `
    + `${years}. A user-submitted backtest made with PhotonTest.`;
  const shared = row.created.slice(0, 10);
  const updated = row.updated.slice(0, 10) !== shared ? `, updated ${row.updated.slice(0, 10)}` : "";
  const symbols = p.trades && p.trades.symbols ? ` · ${p.trades.symbols} symbol${p.trades.symbols === 1 ? "" : "s"}`
    : "";
  const t = p.trades || {};
  const growth = p.equity.v[p.equity.v.length - 1];
  const benchGrowth = b ? b.v[b.v.length - 1] : null;
  // The benchmark's number, then how the strategy compares in a coloured tag.
  const vs = (mine, theirs, format, compare) => {
    if (!b || !isNumber(theirs)) return "";
    const tag = isNumber(mine) ? compare(mine, theirs) : null;
    return `<small>${esc(b.name)} ${format(theirs)}</small>`
      + (tag ? `<small class="tag ${tag[1] ? "up" : "down"}">${tag[0]}</small>` : "");
  };
  const diff = (digits, scale = 1, unit = "") => (mine, theirs) => {
    const d = (mine - theirs) * scale;
    return Math.abs(d) < 0.5 * 10 ** -digits ? null : [`${d > 0 ? "+" : ""}${d.toFixed(digits)}${unit}`, d > 0];
  };
  const smaller = (mine, theirs) => (mine > 0 && theirs > 0 && Math.abs(theirs / mine - 1) >= 0.1
    ? (theirs > mine ? [`${(theirs / mine).toFixed(1)}x smaller`, true] : [`${(mine / theirs).toFixed(1)}x larger`, false])
    : null);
  const shorter = (mine, theirs) => (Math.abs(mine - theirs) >= 31
    ? [`${months(Math.abs(mine - theirs))} ${mine < theirs ? "shorter" : "longer"}`, mine < theirs] : null);
  const bm = b ? b.metrics : {};
  const tiles = [
    ["Annual return", pct(m.annual_return), vs(m.annual_return, bm.annual_return, pct, diff(1, 100, " pts"))],
    ["Worst drop", pct(m.max_drawdown), vs(m.max_drawdown, bm.max_drawdown, pct, smaller)],
    ["Sharpe ratio", fixed(m.sharpe), vs(m.sharpe, bm.sharpe, fixed, diff(2))],
    ["Sortino ratio", fixed(m.sortino), vs(m.sortino, bm.sortino, fixed, diff(2))],
    ["100 became", whole(growth), vs(growth, benchGrowth, whole, (x, y) => (x === y ? null : [x > y ? "ahead" : "behind", x > y]))],
    ["Longest drop", months(m.underwater_days), vs(m.underwater_days, bm.underwater_days, months, shorter)],
    [b ? `Moves with ${esc(b.name)}` : "Moves with market", fixed(m.correlation),
      isNumber(m.beta) ? `<small>correlation</small><small>beta ${fixed(m.beta)}</small>` : ""],
    ["Trades", isNumber(m.trades) ? whole(m.trades) : "n/a", isNumber(t.per_year) ? `<small>${fixed(t.per_year, 0)} a year</small>` : ""],
    ["Win rate", pct(m.win_rate), ""],
    ["Profit factor", fixed(t.profit_factor), ""],
    ["Average trade", isNumber(t.avg_trade_net) ? signed(t.avg_trade_net, 2) : "n/a", isNumber(t.avg_trade_net) ? "<small>after costs</small>" : ""],
    ["Average hold", isNumber(t.avg_hold_days) ? `${fixed(t.avg_hold_days, 1)} d` : "n/a", ""],
  ].filter(([, value]) => value !== "n/a")
    .map(([label, value, small]) => `<div class="tile"><span>${label}</span><b>${value}</b>${small}</div>`).join("");
  return shell({
    title: `${p.title} · PhotonTest backtest`,
    description: describe,
    pageUrl,
    ogTitle: `${p.title}: ${pct(m.annual_return)} a year, Sharpe ${fixed(m.sharpe)}`,
    image: row.has_card ? { url: `${pageUrl}/card.png`, width: 1200, height: 630 } : null,
    theme: p.theme,
    index: p.public,
    body: `
<p class="eyebrow">Backtest · user-submitted</p>
<h1>${esc(p.title)}</h1>
<p class="lead">${summaryLine(p)}</p>
<p class="sub">${esc(p.period.first)} to ${esc(p.period.last)} · ${esc(p.period.bars)} bars${symbols}`
      + ` · shared ${shared}${updated}</p>
<div class="tiles">${tiles}</div>
<p class="note">User-submitted. Photon Research has not checked these numbers. Backtested results are hypothetical.</p>
<figure class="chart">${chart(p)}
<figcaption><i class="key gold"></i>${esc(p.title)}${b ? ` <i class="key grey"></i>${esc(b.name)}` : ""}`
      + ` <i class="key red"></i>drawdown · growth of 100${logScale(p) ? ", log scale" : ""}</figcaption></figure>
${yearsSection(p)}${strategiesSection(p)}${tradesSection(p)}${settingsSection(p)}${scriptSection(p, id)}
${advert()}
<p class="fine">The person who shared this page can delete it: <code>photontest share delete ${id}</code>.
<a href="mailto:${CONTACT}?subject=${encodeURIComponent(`Report /r/${id}`)}">Report this page</a>.</p>`,
  });
}

// One plain sentence built only from the numbers on the page.
function summaryLine(p) {
  const m = p.metrics;
  const b = p.benchmark;
  const parts = [];
  if (b && isNumber(m.annual_return) && isNumber(b.metrics.annual_return)) {
    const d = (m.annual_return - b.metrics.annual_return) * 100;
    parts.push(Math.abs(d) < 0.05 ? `Matched ${esc(b.name)}'s return`
      : `${d > 0 ? "Beat" : "Trailed"} ${esc(b.name)} by ${Math.abs(d).toFixed(1)} pts a year`);
    if (isNumber(m.max_drawdown) && isNumber(b.metrics.max_drawdown) && m.max_drawdown > 0 && b.metrics.max_drawdown > 0) {
      const r = b.metrics.max_drawdown / m.max_drawdown;
      parts.push(r >= 1.1 ? `with a worst drop ${r.toFixed(1)}x smaller` : r <= 1 / 1.1
        ? `with a worst drop ${(1 / r).toFixed(1)}x larger` : "with a similar worst drop");
    }
  } else {
    parts.push(`${pct(m.annual_return)} a year, worst drop ${pct(m.max_drawdown)}`);
  }
  const full = p.years.filter((y) => !y.part && isNumber(y.r));
  const tail = full.length >= 2 ? ` Up in ${full.filter((y) => y.r > 0).length} of ${full.length} full years.` : "";
  return `${parts.join(" ")}.${tail}`;
}

function heat(value) {
  if (!isNumber(value)) return "";
  const a = (0.12 + Math.min(Math.abs(value) / 0.06, 1) * 0.6).toFixed(2);
  return ` style="background:rgba(var(${value >= 0 ? "--heat-up" : "--heat-down"}),${a})"`;
}

function yearsSection(p) {
  if (!p.years.length) return "";
  if (p.years.some((y) => Array.isArray(y.m))) return monthsSection(p);
  const b = p.benchmark;
  const cells = p.years.map((y) => `<div class="year"><span>${y.y}${y.part ? "*" : ""}</span>`
    + `<b class="${tone(y.r)}">${signed(y.r)}</b>`
    + (b && y.b !== undefined ? `<small>${esc(b.name)} ${signed(y.b)}</small>` : "") + "</div>").join("");
  const partial = p.years.some((y) => y.part) ? '<p class="small">* part of a year.</p>' : "";
  return `<section><h2>Year by year</h2><div class="years">${cells}</div>${partial}</section>`;
}

function monthsSection(p) {
  const b = p.benchmark;
  const names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const cell = (v) => `<td${heat(v)}>${isNumber(v) ? (v * 100).toFixed(1).replace(/^-0\.0$/, "0.0") : ""}</td>`;
  const rows = p.years.slice().reverse().map((y) => `<tr><td>${y.y}${y.part ? "*" : ""}</td>`
    + (y.m || Array(12).fill(null)).map(cell).join("")
    + `<td class="total"${heat(isNumber(y.r) ? y.r / 3 : null)}>${signed(y.r)}</td>`
    + (b ? `<td class="bench">${y.b === undefined ? "" : signed(y.b)}</td>` : "") + "</tr>").join("");
  const months = p.years.flatMap((y) => (y.m || []).filter(isNumber));
  const facts = months.length ? `Up months ${pct(months.filter((v) => v > 0).length / months.length, 0)}`
    + ` · best ${signed(Math.max(...months))} · worst ${signed(Math.min(...months))}. ` : "";
  const partial = p.years.some((y) => y.part) ? "* part of a year. " : "";
  return `<section><h2>Month by month</h2><div class="scroll"><table class="heat"><thead><tr><th>%</th>`
    + names.map((n) => `<th>${n}</th>`).join("") + "<th>Year</th>" + (b ? `<th>${esc(b.name)}</th>` : "")
    + `</tr></thead><tbody>${rows}</tbody></table></div><p class="small">${facts}${partial}</p></section>`;
}

function strategiesSection(p) {
  if (!p.strategies.length) return "";
  const rows = p.strategies.map((s) => `<tr><td>${esc(s.name)}</td><td>${s.trades === null ? "n/a" : whole(s.trades)}`
    + `</td><td>${pct(s.annual_return)}</td><td>${pct(s.max_drawdown)}</td><td>${fixed(s.sharpe)}</td></tr>`).join("");
  return `<section><h2>Strategies in this book</h2><div class="scroll"><table><thead><tr><th>Strategy</th><th>Trades</th>`
    + `<th>Annual return</th><th>Worst drop</th><th>Sharpe</th></tr></thead><tbody>${rows}</tbody></table></div>`
    + `<p class="small">Each strategy's own numbers inside the shared account.</p></section>`;
}

function tradesSection(p) {
  const t = p.trades;
  if (!t) return "";
  const items = [
    ["Trades", `${whole(t.count)}${isNumber(t.per_year) ? ` (${fixed(t.per_year, 0)} a year)` : ""}`],
    ["Long / short", isNumber(t.long) ? `${whole(t.long)} / ${whole(t.short)}` : null],
    ["Win rate", isNumber(t.win_rate) ? pct(t.win_rate) : null],
    isNumber(t.avg_trade_net) ? ["Average trade", `${signed(t.avg_trade_net, 2)} after costs`]
      : ["Average price move", isNumber(t.avg_trade) ? `${signed(t.avg_trade, 2)} a trade, before costs` : null],
    ["Average hold", isNumber(t.avg_hold_days) ? `${fixed(t.avg_hold_days, 1)} days` : null],
    ["Profit factor", isNumber(t.profit_factor) ? fixed(t.profit_factor) : null],
    ["Symbols traded", isNumber(t.symbols) ? whole(t.symbols) : null],
    ["Most traded", t.top.length ? t.top.map(([name, n]) => `${esc(name)} (${whole(n)})`).join(", ") : null],
  ].filter(([, value]) => value !== null);
  return `<section><h2>Trades</h2>${list(items)}</section>`;
}

function settingsSection(p) {
  const made = [["PhotonTest", `${esc(p.made_with.photontest)}${p.made_with.core ? `, ${esc(p.made_with.core)} core`
    : ""}`]];
  const items = p.settings.map(([k, v]) => [esc(k), esc(v)]).concat(made);
  return `<section><h2>Settings</h2>${list(items)}</section>`;
}

function scriptSection(p, id) {
  const s = p.script;
  if (!s) return "";
  const lines = s.text.split("\n").length;
  const data = s.data_files.length ? `<p>It reads ${s.data_files.map((f) => `<code>${esc(f)}</code>`).join(", ")}, `
    + "which are not shared. The rerun command says how to get them.</p>" : "";
  return `<section><h2>Run it yourself</h2>
<p>The script is shared too. With PhotonTest installed (below), one command downloads it into
<code>~/PhotonTest/shared/${id}</code> and runs it on your computer:</p>
<pre>photontest share rerun ${id}</pre>${data}
<details><summary>Show the script: ${esc(s.name)} (${lines} lines)</summary><pre class="script">${esc(s.text)}</pre>
</details></section>`;
}

function advert() {
  return `<section class="advert"><p class="eyebrow">Made with PhotonTest</p>
<h2>Backtest your own idea in two minutes</h2>
<p>PhotonTest is a free, open-source backtester (MIT): a fast Rust core, RealTest-style <code>.rts</code> scripts or
Python, a desktop app, and an MCP server for AI agents. Test several strategies in one account, with costs, then share
the result with one command: <code>photontest share</code>.</p>
<pre>${esc(INSTALL)}</pre>
<p class="small">Linux x86-64, Python 3.12, a C compiler and Rust.</p>
<p class="actions"><a class="btn" href="${SITE}/photontest">Get PhotonTest</a>
<a class="btn ghost" href="${GITHUB}">Source on GitHub</a></p></section>`;
}

function termsPage() {
  return shell({
    title: "Share terms · PhotonTest",
    description: "How shared PhotonTest pages work: what is stored, who can see it, how to delete it.",
    pageUrl: `${SITE}/r/terms`,
    ogTitle: "Share terms · PhotonTest",
    index: true,
    body: `<h1>Share terms</h1>
<ul class="terms">
<li>You make a page with <code>photontest share</code>, the Share button in PhotonDesk, or an AI agent you allowed
to. Before anything is uploaded you see exactly what goes on the page.</li>
<li>Share only results and scripts you have the right to share. Do not put personal data on a page.</li>
<li>Anyone with the link can see a page. We ask search engines to leave it out, unless it was shared with
<code>--public</code>.</li>
<li>You can delete your page at any time with <code>photontest share delete &lt;id&gt;</code>. That uses the private
token saved on the computer that shared it; we cannot tell who made a page.</li>
<li>We store the page data you saw, when it was made and changed, and a salted hash of your IP address and the hour,
to limit how many pages one place makes. No account, no cookies, no tracking.</li>
<li>We may remove any page, for example after a report, and we may end the service. Pages are not guaranteed to stay
online.</li>
<li>Results on these pages are made by users. Photon Research has not checked them. Backtested and simulated
results are hypothetical and do not predict future results. Nothing here is investment advice.</li>
<li>Report a page: <a href="mailto:${CONTACT}">${CONTACT}</a>.</li>
</ul>${advert()}`,
  });
}

function missingPage(message) {
  return shell({ title: "PhotonTest", description: message, pageUrl: SITE, ogTitle: "PhotonTest", index: false,
    body: `<h1>${esc(message)}</h1><p><a href="${SITE}/photontest">PhotonTest</a> makes pages like this one.</p>${advert()}` });
}

function shell({ title, description, pageUrl, ogTitle, index, body, image = null, theme = "paper" }) {
  const dark = theme === "dark";
  const picture = image || { url: `${SITE}/og-photontest.png`, width: 1280, height: 640 };
  return `<!doctype html>
<html lang="en"${dark ? ' class="dark"' : ""}><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>${esc(title)}</title>
<meta name="description" content="${esc(description)}">
${index ? "" : '<meta name="robots" content="noindex">\n'}<meta name="theme-color" content="${dark ? "#0B0F1A" : "#F6F2E9"}">
<link rel="icon" href="${SITE}/favicon-32.png" sizes="32x32" type="image/png">
<link rel="apple-touch-icon" href="${SITE}/apple-touch-icon.png">
<meta property="og:type" content="article">
<meta property="og:site_name" content="PhotonTest by Photon Research">
<meta property="og:url" content="${esc(pageUrl)}">
<meta property="og:title" content="${esc(ogTitle)}">
<meta property="og:description" content="${esc(description)}">
<meta property="og:image" content="${esc(picture.url)}">
<meta property="og:image:width" content="${picture.width}"><meta property="og:image:height" content="${picture.height}">
<meta name="twitter:card" content="summary_large_image"><meta name="twitter:site" content="@photonresearchx">
<meta name="twitter:image" content="${esc(picture.url)}">
<style>${STYLE}</style>
</head><body><div class="wrap">
<header><a class="brand" href="${SITE}/photontest"><img src="${SITE}/logo-192.png" alt="" width="30" height="30">
<span>PhotonTest</span></a><span class="made">Made with PhotonTest</span>
<a class="btn" href="${SITE}/photontest">Get PhotonTest, free</a></header>
<main>${body}</main>
<footer><p>Backtested and simulated results are hypothetical and do not predict future results. Not investment advice.
Pages are made by PhotonTest users; Photon Research has not checked them.</p>
<p>Get PhotonTest release news and new research by email: <a href="${SITE}/photontest#subscribe">sign up</a>.</p>
<p><a href="/r/terms">Share terms</a> · <a href="${SITE}">Photon Research</a> · <a href="${GITHUB}">GitHub</a></p>
</footer></div></body></html>`;
}

const STYLE = `
@font-face{font-family:"Source Serif 4";font-weight:400;font-display:swap;src:url(${SITE}/fonts/SourceSerif4-normal-400.woff2) format("woff2")}
@font-face{font-family:"IBM Plex Mono";font-weight:400;font-display:swap;src:url(${SITE}/fonts/IBMPlexMono-normal-400.woff2) format("woff2")}
:root{--bg:#F6F2E9;--panel:#FBF8F2;--panel2:#FBF8F2;--line:#D6CDBB;--text:#1C1B19;--muted:#5F5A50;--gold:#B3361F;
--green:#2E7D4F;--red:#B3361F;--line-own:#1C1B19;--bench:#B4AA95;--dd-fill:rgba(179,54,31,.22);--btn:#1C1B19;--btn-text:#F6F2E9;
--heat-up:46,125,79;--heat-down:179,54,31;--mono:"IBM Plex Mono",ui-monospace,Menlo,Consolas,monospace;
--sans:"Source Serif 4",Georgia,"Times New Roman",serif}
html.dark{--bg:#0B0F1A;--panel:#121829;--panel2:#0f1424;--line:#222b42;--text:#E8EDF5;--muted:#8A94A8;--gold:#FFD166;
--green:#3DDC97;--red:#FF6B6B;--line-own:#FFD166;--bench:#8A94A8;--dd-fill:rgba(255,107,107,.28);--btn:#FFD166;
--btn-text:#0B0F1A;--heat-up:61,220,151;--heat-down:255,107,107;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
--sans:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
*{box-sizing:border-box}html{background:var(--bg)}
body{margin:0;background:var(--bg);color:var(--text);font:16px/1.6 var(--sans);font-variant-numeric:tabular-nums}
.wrap{max-width:960px;margin:0 auto;padding:0 18px}
header{display:flex;align-items:center;gap:14px;padding:16px 0;border-bottom:1px solid var(--line)}
.brand{display:flex;align-items:center;gap:10px;color:var(--text);font-weight:700;font-size:18px}
.brand img{border-radius:6px}.made{color:var(--muted);font:12px var(--mono);letter-spacing:.06em;text-transform:uppercase}
header .btn{margin-left:auto}
a{color:var(--gold);text-decoration:none}a:hover{text-decoration:underline}
:root:not(.dark) h1,:root:not(.dark) h2{font-weight:400}:root:not(.dark) .tile b{font-weight:600}
.btn{display:inline-block;padding:8px 14px;border-radius:6px;background:var(--btn);color:var(--btn-text);font-weight:600}
.btn:hover{text-decoration:none;opacity:.92}.btn.ghost{background:none;color:var(--text);border:1px solid var(--line)}
.eyebrow{font:600 12px/1 var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--gold);margin:34px 0 12px}
h1{font:700 clamp(28px,5vw,42px)/1.15 var(--sans);letter-spacing:-.02em;margin:0 0 10px;overflow-wrap:anywhere}
h2{font:700 22px/1.25 var(--sans);margin:0 0 14px}
.sub,.small,.note,.fine,figcaption{color:var(--muted)}.sub{margin:0 0 22px}.small{font-size:14px}
.note{font-size:14px;margin:12px 0 8px}
.tiles{display:grid;grid-template-columns:repeat(6,1fr);gap:10px}
.tile{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.tile span{display:block;color:var(--muted);font-size:13px}.tile b{display:block;font-size:24px;line-height:1.3}
.tile small,.year small{display:block;color:var(--muted);font-size:12px}
.chart{margin:18px 0 8px;background:var(--panel2);border:1px solid var(--line);border-radius:8px;padding:10px}
.chart svg{display:block;width:100%;height:auto}figcaption{font-size:13px;padding:6px 4px 0}
.key{display:inline-block;width:12px;height:3px;margin:0 6px 3px 10px;vertical-align:middle}
.key.gold{background:var(--line-own)}.key.grey{background:var(--bench)}.key.red{background:var(--red)}
section{padding:30px 0 6px;border-top:1px solid var(--line);margin-top:26px}
.years{display:grid;grid-template-columns:repeat(auto-fill,minmax(92px,1fr));gap:8px}
.year{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:8px 10px}
.year span{color:var(--muted);font-size:13px}.year b{display:block;font-size:17px}
.up{color:var(--green)}.down{color:var(--red)}.tile small.tag{font-weight:600}.tile small.tag.up{color:var(--green)}.tile small.tag.down{color:var(--red)}
.lead{font-size:18px;margin:0 0 6px}
table.heat{font-size:12.5px}table.heat th,table.heat td{padding:4px 5px;text-align:center;border-bottom:1px solid var(--bg)}
table.heat td:first-child{color:var(--muted)}table.heat td.total{font-weight:700}table.heat td.bench{color:var(--muted)}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:15px}
th,td{text-align:right;padding:7px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-weight:600;font-size:13px}
dl{display:grid;grid-template-columns:minmax(140px,max-content) 1fr;gap:6px 18px;margin:0}
dt{color:var(--muted)}dd{margin:0;overflow-wrap:anywhere}
code,pre{font-family:var(--mono)}code{font-size:13.5px;background:var(--panel2);border:1px solid var(--line);
border-radius:4px;padding:1px 6px;overflow-wrap:anywhere}
pre{background:var(--panel2);border:1px solid var(--line);border-radius:8px;padding:14px 16px;overflow-x:auto;
font-size:13.5px;line-height:1.55;margin:0 0 14px;white-space:pre}
details summary{cursor:pointer;color:var(--gold);margin:6px 0 12px}pre.script{max-height:520px;overflow:auto}
.advert{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:4px 22px 18px;margin-top:34px}
.advert .eyebrow{margin-top:22px}.actions{display:flex;gap:12px;flex-wrap:wrap}
.terms li{margin:0 0 10px}
footer{border-top:1px solid var(--line);margin-top:34px;padding:18px 0 40px;color:var(--muted);font-size:13px}
footer a{color:var(--muted)}
@media (max-width:760px){.tiles{grid-template-columns:repeat(2,1fr)}.made{display:none}header .btn{padding:7px 10px;
font-size:14px}dl{grid-template-columns:1fr}dt{margin-top:6px}}
`;

// --- the chart: equity (growth of 100), the benchmark, and the drawdown below -------------------------------------------

const W = 900;
const LEFT = 54;
const RIGHT = 12;
const TOP_Y = 10;
const EQ_H = 250;
const GAP = 22;
const DD_H = 78;
const H = TOP_Y + EQ_H + GAP + DD_H + 24;

function logScale(p) {
  const all = p.equity.v.concat(p.benchmark ? p.benchmark.v : []);
  return Math.max(...all) / Math.min(...all) > 5;
}

function chart(p) {
  const times = p.equity.t.map(parseTime);
  const t0 = times[0];
  const t1 = times[times.length - 1] > t0 ? times[times.length - 1] : t0 + 1;
  const x = (t) => LEFT + ((t - t0) / (t1 - t0)) * (W - LEFT - RIGHT);
  const values = p.equity.v.concat(p.benchmark ? p.benchmark.v : []);
  const log = logScale(p);
  const f = log ? Math.log : (v) => v;
  let lo = Math.min(...values);
  let hi = Math.max(...values);
  if (hi === lo) { hi *= 1.01; lo *= 0.99; }
  const pad = (f(hi) - f(lo)) * 0.04;
  const y0 = f(lo) - pad;
  const y1 = f(hi) + pad;
  const y = (v) => TOP_Y + EQ_H - ((f(v) - y0) / (y1 - y0)) * EQ_H;
  const ticks = log ? logTicks(lo, hi) : niceTicks(lo, hi);
  const peak = [];
  let top = -Infinity;
  for (const v of p.equity.v) { top = Math.max(top, v); peak.push(v / top - 1); }
  const deepest = Math.min(...peak, -0.0001);
  const ddTop = TOP_Y + EQ_H + GAP;
  const yd = (d) => ddTop + (d / deepest) * DD_H;
  const line = (vs, fy) => vs.map((v, i) => `${i ? "L" : "M"}${x(times[i]).toFixed(1)},${fy(v).toFixed(1)}`).join("");
  const grid = ticks.map((v) => `<line x1="${LEFT}" x2="${W - RIGHT}" y1="${y(v).toFixed(1)}" y2="${y(v).toFixed(1)}" `
    + `class="g"/><text x="${LEFT - 6}" y="${(y(v) + 4).toFixed(1)}" text-anchor="end">${whole(v)}</text>`).join("");
  const xTicks = timeTicks(t0, t1).map(([t, label]) => `<line x1="${x(t).toFixed(1)}" x2="${x(t).toFixed(1)}" `
    + `y1="${TOP_Y}" y2="${ddTop + DD_H}" class="g"/><text x="${x(t).toFixed(1)}" y="${H - 6}" text-anchor="middle">`
    + `${label}</text>`).join("");
  const dd = `${line(peak, yd)}L${x(times[times.length - 1]).toFixed(1)},${ddTop}L${x(t0).toFixed(1)},${ddTop}Z`;
  const label = `Growth of 100: ${esc(p.title)} ends at ${whole(p.equity.v[p.equity.v.length - 1])}`;
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${label}" xmlns="http://www.w3.org/2000/svg">
<style>text{font:11px var(--mono);fill:var(--muted)}.g{stroke:var(--line);stroke-width:1}</style>
${grid}${xTicks}
<line x1="${LEFT}" x2="${W - RIGHT}" y1="${ddTop}" y2="${ddTop}" class="g"/>
<text x="${LEFT - 6}" y="${ddTop + 4}" text-anchor="end">0%</text>
<text x="${LEFT - 6}" y="${(ddTop + DD_H + 4).toFixed(1)}" text-anchor="end">${pct(-deepest, 0).replace(/^/, "-")}</text>
<path d="${dd}" style="fill:var(--dd-fill);stroke:var(--red)" stroke-width="1"/>
${p.benchmark ? `<path d="${line(p.benchmark.v, y)}" fill="none" style="stroke:var(--bench)" stroke-width="1.3"/>` : ""}
<path d="${line(p.equity.v, y)}" fill="none" style="stroke:var(--line-own)" stroke-width="2"/>
</svg>`;
}

function parseTime(stamp) {
  return Date.parse(stamp.length > 10 ? `${stamp.replace(" ", "T")}:00Z` : `${stamp}T00:00:00Z`);
}

function niceTicks(lo, hi) {
  const span = hi - lo;
  const raw = span / 5;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => span / s <= 6);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(Math.round(v * 1e6) / 1e6);
  return out;
}

function logTicks(lo, hi) {
  const out = [];
  for (let power = Math.floor(Math.log10(lo)); power <= Math.ceil(Math.log10(hi)); power += 1) {
    for (const m of [1, 2, 5]) {
      const v = m * 10 ** power;
      if (v >= lo && v <= hi) out.push(v);
    }
  }
  return out.length >= 2 ? out : niceTicks(lo, hi);
}

function timeTicks(t0, t1) {
  const start = new Date(t0);
  const end = new Date(t1);
  const years = end.getUTCFullYear() - start.getUTCFullYear();
  const out = [];
  if (years >= 2) {
    const step = [1, 2, 5, 10, 20].find((s) => years / s <= 8);
    for (let year = start.getUTCFullYear() + 1; year <= end.getUTCFullYear(); year += 1) {
      if (year % step === 0) out.push([Date.UTC(year, 0, 1), String(year)]);
    }
  } else {
    const months = (end.getUTCFullYear() - start.getUTCFullYear()) * 12 + end.getUTCMonth() - start.getUTCMonth();
    const step = [1, 2, 3, 6].find((s) => months / s <= 8) || 6;
    for (let k = 1; k <= months; k += 1) {
      const d = new Date(Date.UTC(start.getUTCFullYear(), start.getUTCMonth() + k, 1));
      if (d.getUTCMonth() % step === 0) out.push([d.getTime(), d.toISOString().slice(0, 7)]);
    }
  }
  return out.filter(([t]) => t > t0 && t < t1);
}

// --- small helpers ----------------------------------------------------------------------------------------------------

function html(status, body, { index = false } = {}) {
  const headers = {
    "Content-Type": "text/html; charset=utf-8",
    "Content-Security-Policy": `default-src 'none'; script-src 'none'; style-src 'unsafe-inline'; font-src ${SITE}; `
      + `img-src ${SITE} data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'`,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "public, max-age=60",
  };
  if (!index) headers["X-Robots-Tag"] = "noindex";
  return new Response(body, { status, headers });
}

function json(status, body) {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store" } });
}

function list(items) {
  return `<dl>${items.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>`;
}

function esc(value) {
  return String(value).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;",
    "'": "&#39;" })[c]);
}

function pct(value, digits = 1) {
  return isNumber(value) ? `${(value * 100).toFixed(digits)}%` : "n/a";
}

function signed(value, digits = 1) {
  return isNumber(value) ? `${value > 0 ? "+" : ""}${(value * 100).toFixed(digits)}%` : "n/a";
}

function tone(value) {
  return isNumber(value) ? (value >= 0 ? "up" : "down") : "";
}

function fixed(value, digits = 2) {
  return isNumber(value) ? value.toFixed(digits) : "n/a";
}

function months(days) {
  return isNumber(days) ? (days < 61 ? `${Math.round(days)} d` : `${Math.round(days / 30.44)} mo`) : "n/a";
}

function whole(value) {
  return isNumber(value) ? Math.round(value).toLocaleString("en-US") : "n/a";
}

function bytes(value) {
  return new TextEncoder().encode(value).length;
}

function randomId() {
  const alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
  const out = [];
  while (out.length < 10) {
    for (const n of crypto.getRandomValues(new Uint8Array(16))) {
      if (n < 248 && out.length < 10) out.push(alphabet[n % 62]); // 248 = 4 * 62: no bias
    }
  }
  return out.join("");
}

function randomToken() {
  const raw = crypto.getRandomValues(new Uint8Array(32));
  return btoa(String.fromCharCode(...raw)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

async function sha256(value) {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(value));
  return [...new Uint8Array(digest)].map((n) => n.toString(16).padStart(2, "0")).join("");
}
