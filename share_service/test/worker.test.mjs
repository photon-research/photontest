// The share Worker against a D1 stand-in on node:sqlite. Run: node --test share_service/test
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import worker, { LIMITS } from "../worker.js";
import { samplePayload } from "./sample.mjs";

const here = new URL(".", import.meta.url);
const sample = samplePayload();

function d1() {
  const db = new DatabaseSync(":memory:");
  db.exec(readFileSync(new URL("../schema.sql", here), "utf8"));
  const statement = (sql, args = []) => ({
    bind: (...values) => statement(sql, values),
    first: async () => db.prepare(sql).get(...args) ?? null,
    run: async () => ({ meta: { changes: db.prepare(sql).run(...args).changes } }),
    all: async () => ({ results: db.prepare(sql).all(...args) }),
  });
  return { prepare: (sql) => statement(sql), raw: db };
}

function service() {
  const env = { DB: d1(), SALT: "test-salt" };
  const call = (method, path, { body, token, ip = "198.51.100.7" } = {}) => {
    const headers = { "CF-Connecting-IP": ip };
    if (body !== undefined) headers["Content-Type"] = "application/json";
    if (token) headers.Authorization = `Bearer ${token}`;
    const text = body === undefined ? undefined : typeof body === "string" ? body : JSON.stringify(body);
    return worker.fetch(new Request(`https://share.example${path}`, { method, headers, body: text }), env);
  };
  return { env, call };
}

const copy = (extra = {}) => ({ ...structuredClone(sample), ...extra });

test("create, read, page, update, delete", async () => {
  const { call, env } = service();
  const made = await call("POST", "/api/share", { body: copy() });
  assert.equal(made.status, 201);
  const { id, url, token } = await made.json();
  assert.match(id, /^[0-9A-Za-z]{10}$/);
  assert.equal(url, `https://share.example/r/${id}`);
  assert.ok(token.length >= 40);

  const back = await call("GET", `/api/share/${id}`);
  assert.equal(back.status, 200);
  assert.deepEqual(await back.json(), copy());

  const page = await call("GET", `/r/${id}`);
  assert.equal(page.status, 200);
  assert.match(page.headers.get("Content-Type"), /text\/html/);
  const html = await page.text();
  assert.ok(html.includes(sample.title));
  assert.ok(html.includes("Made with PhotonTest"));
  assert.ok(html.includes("not investment advice") || html.includes("Not investment advice"));
  assert.ok(html.includes("User-submitted"));
  assert.ok(html.includes("<svg"));

  assert.equal((await call("PUT", `/api/share/${id}`, { body: copy({ title: "Day 2" }), token: "wrong" })).status, 403);
  env.DB.raw.prepare("UPDATE shares SET updated = '2000-01-01T00:00:00.000Z' WHERE id = ?").run(id);
  const changed = await call("PUT", `/api/share/${id}`, { body: copy({ title: "Day 2" }), token });
  assert.equal(changed.status, 200);
  assert.equal((await (await call("GET", `/api/share/${id}`)).json()).title, "Day 2");

  assert.equal((await call("DELETE", `/api/share/${id}`, { token: "wrong" })).status, 403);
  assert.equal((await call("DELETE", `/api/share/${id}`, { token })).status, 204);
  assert.equal((await call("GET", `/api/share/${id}`)).status, 410);
  const gone = await call("GET", `/r/${id}`);
  assert.equal(gone.status, 410);
  assert.ok(!(await gone.text()).includes(sample.title));
});

test("a deleted page keeps nothing the user sent", async () => {
  const { call, env } = service();
  const { id, token } = await (await call("POST", "/api/share", { body: copy() })).json();
  await call("DELETE", `/api/share/${id}`, { token });
  const row = env.DB.raw.prepare("SELECT * FROM shares WHERE id = ?").get(id);
  assert.equal(row.body, "");
  assert.equal(row.title, "");
  assert.equal(row.deleted, 1);
  assert.equal(row.card, null);
  assert.equal(row.size, 0);
  // Only bookkeeping is left: the id, times, a hash of the token and a salted hash of the sender's hour.
  for (const kept of Object.keys(row)) {
    assert.ok(["id", "token_hash", "ip_hour", "kind", "public", "deleted", "title", "created", "updated", "size",
               "body", "card"].includes(kept), kept);
  }
  for (const path of [`/r/${id}`, `/r/${id}/card.png`, `/r/${id}/badge.svg`, `/api/share/${id}`]) {
    assert.equal((await call("GET", path)).status, 410, path);
  }
});

test("the server keeps a hash of the token, never the token", async () => {
  const { call, env } = service();
  const { id, token } = await (await call("POST", "/api/share", { body: copy() })).json();
  const row = env.DB.raw.prepare("SELECT * FROM shares WHERE id = ?").get(id);
  assert.ok(!JSON.stringify(row).includes(token));
  assert.ok(!JSON.stringify(row).includes("198.51.100.7"));
});

test("noindex unless public", async () => {
  const { call } = service();
  const quiet = await (await call("POST", "/api/share", { body: copy() })).json();
  const open = await (await call("POST", "/api/share", { body: copy({ public: true }) })).json();
  const quietPage = await call("GET", `/r/${quiet.id}`);
  assert.equal(quietPage.headers.get("X-Robots-Tag"), "noindex");
  assert.ok((await quietPage.text()).includes('<meta name="robots" content="noindex">'));
  const openPage = await call("GET", `/r/${open.id}`);
  assert.equal(openPage.headers.get("X-Robots-Tag"), null);
  assert.ok(!(await openPage.text()).includes("noindex"));
});

test("every user string is escaped and the page runs no script", async () => {
  const { call } = service();
  const evil = '<script>alert(1)</script>"><img src=x onerror=alert(2)>';
  const body = copy({ title: evil.slice(0, 90) });
  body.strategies = [{ name: evil.slice(0, 40), trades: 1, annual_return: 0.1, max_drawdown: 0.1, sharpe: 1 }];
  body.settings = [[evil.slice(0, 40), evil.slice(0, 120)]];
  body.trades.top = [[evil.slice(0, 40), 3]];
  body.benchmark.name = evil.slice(0, 40);
  body.script = { name: evil.slice(0, 40), text: `// ${evil}\n</pre><script>alert(3)</script>`, data_files: [evil] };
  const made = await call("POST", "/api/share", { body });
  assert.equal(made.status, 201, await made.clone().text());
  const page = await call("GET", `/r/${(await made.json()).id}`);
  const html = await page.text();
  assert.ok(!/<script/i.test(html), "no script tag at all");
  assert.ok(!html.includes("<img src=x"));
  assert.ok(html.includes("&lt;script&gt;"));
  assert.match(page.headers.get("Content-Security-Policy"), /script-src 'none'/);
});

test("refuses what does not fit the schema", async () => {
  const { call } = service();
  const bad = [
    "not json",
    copy({ v: 2 }),
    copy({ kind: "live" }),
    copy({ extra: 1 }),
    copy({ title: "x".repeat(LIMITS.title + 1) }),
    copy({ public: "yes" }),
    copy({ metrics: { ...sample.metrics, sharpe: "1" } }),
    copy({ metrics: { ...sample.metrics, made_up: 1 } }),
    copy({ equity: { t: ["2020-01-01"], v: [100] } }),
    copy({ equity: { t: sample.equity.t, v: sample.equity.v.slice(1) } }),
    copy({ equity: { t: sample.equity.t.map(() => "yesterday"), v: sample.equity.v } }),
    copy({ settings: [["a", "b", "c"]] }),
    copy({ script: { name: "x.rts", text: "x".repeat(LIMITS.scriptBytes + 1), data_files: [] } }),
  ];
  for (const body of bad) {
    const answer = await call("POST", "/api/share", { body });
    assert.equal(answer.status, 400, JSON.stringify(body).slice(0, 80));
    assert.ok((await answer.json()).error);
  }
  const huge = copy({ settings: Array.from({ length: 30 }, () => ["k", "v".repeat(120)]) });
  huge.script = { name: "x.rts", text: '"'.repeat(LIMITS.scriptBytes), data_files: [] }; // each " is 2 bytes in JSON
  huge.equity = { t: Array(1500).fill("2020-01-01 10:00"), v: Array(1500).fill(123456.123456) };
  huge.benchmark.v = huge.equity.v;
  const tooBig = await call("POST", "/api/share", { body: huge });
  assert.equal(tooBig.status, 413);
});

test("twenty new pages an hour per sender, deletes included", async () => {
  const { call } = service();
  for (let i = 0; i < LIMITS.perHour; i += 1) {
    const made = await call("POST", "/api/share", { body: copy() });
    assert.equal(made.status, 201);
    if (i === 0) {
      const { id, token } = await made.json();
      await call("DELETE", `/api/share/${id}`, { token });
    }
  }
  assert.equal((await call("POST", "/api/share", { body: copy() })).status, 429);
  assert.equal((await call("POST", "/api/share", { body: copy(), ip: "203.0.113.9" })).status, 201);
});

test("an update at most once a minute", async () => {
  const { call, env } = service();
  const { id, token } = await (await call("POST", "/api/share", { body: copy() })).json();
  env.DB.raw.prepare("UPDATE shares SET updated = '2000-01-01T00:00:00.000Z' WHERE id = ?").run(id);
  assert.equal((await call("PUT", `/api/share/${id}`, { body: copy(), token })).status, 200);
  assert.equal((await call("PUT", `/api/share/${id}`, { body: copy(), token })).status, 429);
});

test("unknown pages, terms and other paths", async () => {
  const { call } = service();
  const missing = await call("GET", "/r/AAAAAAAAAA");
  assert.equal(missing.status, 404);
  assert.ok((await missing.text()).includes("noindex"));
  assert.equal((await call("GET", "/api/share/AAAAAAAAAA")).status, 404);
  const terms = await call("GET", "/r/terms");
  assert.equal(terms.status, 200);
  const termsHtml = await terms.text();
  assert.ok(termsHtml.includes("delete"));
  assert.ok(termsHtml.includes("https://photonresearch.dev/photontest#subscribe"));
  assert.equal((await call("PATCH", "/api/share/AAAAAAAAAA")).status, 405);
  assert.equal((await call("GET", "/elsewhere")).status, 404);
});

test("the page shows the numbers, the benchmark, the years and the script", async () => {
  const { call } = service();
  const body = copy();
  body.script = { name: "book.rts", text: "Settings:\n    BarSize: Daily\n", data_files: ["etfs.parquet"] };
  const { id } = await (await call("POST", "/api/share", { body })).json();
  const html = await (await call("GET", `/r/${id}`)).text();
  assert.ok(html.includes("11.0%"), "annual return");
  assert.ok(html.includes("1.19"), "Sharpe");
  assert.ok(html.includes(sample.benchmark.name));
  assert.ok(html.includes(String(sample.years[1].y)));
  assert.ok(html.includes(`photontest share rerun ${id}`));
  assert.ok(html.includes("etfs.parquet"));
  assert.ok(html.includes("git clone https://github.com/photon-research/photontest.git"));
  assert.ok(html.includes('property="og:title"'));
  // Without a script: no rerun command.
  const plain = await (await call("POST", "/api/share", { body: copy() })).json();
  assert.ok(!(await (await call("GET", `/r/${plain.id}`)).text()).includes("share rerun"));
});

test("months make a heatmap with the benchmark year; older pages keep the year tiles", async () => {
  const { call } = service();
  const body = copy();
  body.years = body.years.map((y, i) => ({ ...y, m: Array.from({ length: 12 }, (_, k) => (k === 11 && i === 0 ? null : 0.01)) }));
  body.metrics = { ...body.metrics, sortino: 1.6, underwater_days: 400, correlation: 0.4, beta: 0.3 };
  body.benchmark.metrics = { ...body.benchmark.metrics, sortino: 0.8, underwater_days: 900 };
  body.trades = { ...body.trades, avg_trade_net: 0.0042 };
  const { id } = await (await call("POST", "/api/share", { body })).json();
  const html = await (await call("GET", `/r/${id}`)).text();
  assert.ok(html.includes("Month by month") && !html.includes("Year by year"));
  assert.ok(html.includes(`<th>${sample.benchmark.name}</th>`), "a benchmark column next to the year");
  assert.ok(/(Beat|Trailed|Matched) /.test(html) && html.includes("full years."), "the one-line summary");
  assert.ok(html.includes("Sortino ratio") && html.includes("13 mo") && html.includes("16 mo shorter"));
  assert.ok(html.includes("+0.42%") && html.includes("after costs"));
  assert.ok(html.includes("correlation") && html.includes("beta 0.30"));
  const old = await (await call("POST", "/api/share", { body: copy() })).json();
  const oldHtml = await (await call("GET", `/r/${old.id}`)).text();
  assert.ok(oldHtml.includes("Year by year") && !oldHtml.includes("Sortino"));
  body.years[0].m = [0.01];
  assert.equal((await call("POST", "/api/share", { body })).status, 400);
});

test("the paper look is the default, dark is the sharer's choice, and nothing else is taken", async () => {
  const { call } = service();
  const paper = await (await call("POST", "/api/share", { body: copy() })).json();
  const paperHtml = await (await call("GET", `/r/${paper.id}`)).text();
  assert.ok(paperHtml.startsWith("<!doctype html>\n<html lang=\"en\"><head>") && paperHtml.includes("#F6F2E9"));
  assert.ok((await (await call("GET", `/r/${paper.id}/badge.svg`)).text()).includes("#B3361F"));
  const dark = await (await call("POST", "/api/share", { body: copy({ theme: "dark" }) })).json();
  const darkHtml = await (await call("GET", `/r/${dark.id}`)).text();
  assert.ok(darkHtml.includes('<html lang="en" class="dark">') && darkHtml.includes('content="#0B0F1A"'));
  assert.ok((await (await call("GET", `/r/${dark.id}/badge.svg`)).text()).includes("#FFD166"));
  assert.equal((await call("POST", "/api/share", { body: copy({ theme: "neon" }) })).status, 400);
  const page = await call("GET", `/r/${paper.id}`);
  assert.ok(page.headers.get("Content-Security-Policy").includes("font-src https://photonresearch.dev;"));
});

function fakePng(width = 1200, height = 630, extra = 64) {
  const raw = new Uint8Array(24 + extra);
  raw.set([137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82]);
  const view = new DataView(raw.buffer);
  view.setUint32(16, width);
  view.setUint32(20, height);
  return Buffer.from(raw).toString("base64");
}

test("the link picture: stored, served, named in the page's preview tags, gone on delete", async () => {
  const { call, env } = service();
  const made = await call("POST", "/api/share", { body: { ...copy(), card: fakePng() } });
  assert.equal(made.status, 201);
  const { id, token } = await made.json();
  const picture = await call("GET", `/r/${id}/card.png`);
  assert.equal(picture.status, 200);
  assert.equal(picture.headers.get("Content-Type"), "image/png");
  assert.equal(Buffer.from(await picture.arrayBuffer()).toString("base64"), fakePng());
  assert.equal(picture.headers.get("X-Robots-Tag"), "noindex");
  const html = await (await call("GET", `/r/${id}`)).text();
  assert.ok(html.includes(`<meta property="og:image" content="https://share.example/r/${id}/card.png">`));
  assert.ok(html.includes('<meta name="twitter:image"'));
  assert.ok(html.includes('content="1200"'));
  // The page data read back does not carry the picture.
  assert.ok(!("card" in (await (await call("GET", `/api/share/${id}`)).json())));
  await call("DELETE", `/api/share/${id}`, { token });
  assert.equal((await call("GET", `/r/${id}/card.png`)).status, 410);
  assert.equal(env.DB.raw.prepare("SELECT card FROM shares WHERE id = ?").get(id).card, null);
});

test("a page without a picture uses the site's own and has no card route", async () => {
  const { call } = service();
  const { id } = await (await call("POST", "/api/share", { body: copy() })).json();
  assert.equal((await call("GET", `/r/${id}/card.png`)).status, 404);
  assert.ok((await (await call("GET", `/r/${id}`)).text()).includes("https://photonresearch.dev/og-photontest.png"));
});

test("only a 1200x630 PNG of reasonable size is taken as the picture", async () => {
  const { call } = service();
  for (const card of [fakePng(800, 600), "not base64 !!", Buffer.from("GIF89a....................").toString("base64")]) {
    assert.equal((await call("POST", "/api/share", { body: { ...copy(), card } })).status, 400, card.slice(0, 20));
  }
  const big = await call("POST", "/api/share", { body: { ...copy(), card: fakePng(1200, 630, LIMITS.cardBytes) } });
  assert.equal(big.status, 413);
});

test("the badge shows the two key numbers and escapes the title", async () => {
  const { call } = service();
  const { id, token } = await (await call("POST", "/api/share", { body: copy({ title: "A <b> & \"c\"" }) })).json();
  const answer = await call("GET", `/r/${id}/badge.svg`);
  assert.equal(answer.status, 200);
  assert.match(answer.headers.get("Content-Type"), /image\/svg\+xml/);
  const svg = await answer.text();
  assert.ok(svg.includes("11.0%/yr · Sharpe 1.19"));
  assert.ok(svg.includes("PhotonTest"));
  assert.ok(svg.includes("A &lt;b&gt; &amp; &quot;c&quot;") && !svg.includes("<b>"));
  await call("DELETE", `/api/share/${id}`, { token });
  assert.equal((await call("GET", `/r/${id}/badge.svg`)).status, 410);
  assert.equal((await call("GET", "/r/AAAAAAAAAA/badge.svg")).status, 404);
});

test("an update can change the picture", async () => {
  const { call, env } = service();
  const { id, token } = await (await call("POST", "/api/share", { body: { ...copy(), card: fakePng() } })).json();
  env.DB.raw.prepare("UPDATE shares SET updated = '2000-01-01T00:00:00.000Z' WHERE id = ?").run(id);
  assert.equal((await call("PUT", `/api/share/${id}`, { body: { ...copy(), card: fakePng(1200, 630, 99) }, token }))
    .status, 200);
  const served = Buffer.from(await (await call("GET", `/r/${id}/card.png`)).arrayBuffer());
  assert.equal(served.length, 24 + 99);
});
