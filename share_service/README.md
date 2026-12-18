# Share service

The server behind `photontest share`: one Cloudflare Worker (`worker.js`) and one D1 database (`schema.sql`). It
stores the page data a user saw and agreed to upload, and draws the page at `https://photonresearch.dev/r/<id>`.
This code is public so anyone can check what happens to shared data.

| Route | What it does |
| --- | --- |
| `POST /api/share` | store a page; answers `{id, url, token}` |
| `GET /api/share/<id>` | the page data as JSON (`photontest share rerun` reads it) |
| `PUT /api/share/<id>` | replace it, with `Authorization: Bearer <token>`; at most once a minute |
| `DELETE /api/share/<id>` | delete it, with the token; the row keeps no user data |
| `GET /r/<id>` | the page: plain HTML and SVG, no JavaScript, `noindex` unless shared with `--public` |
| `GET /r/<id>/card.png` | the link preview picture (1200x630 PNG, drawn by the client and sent with the page) |
| `GET /r/<id>/badge.svg` | a README badge with the page's annual return and Sharpe ratio |
| `GET /r/terms` | the share terms |

What is stored: the page data (the same JSON `photontest share --dry-run --json` prints), its kind, title, times and
size, a SHA-256 hash of the private token, and a salted hash of the sender's IP and the hour (to allow 20 new pages
an hour from one place; it cannot link one hour to the next). No accounts, cookies or tracking.

Limits (`LIMITS` in `worker.js`, mirrored in `photontest/share.py`): 256 KB page data, 150 KB picture, 100 KB
script, 1,500 chart points, 100-character title. The picture is drawn on the user's computer because a Worker on the
free plan has 10 ms of CPU per request. Only `kind: "backtest"` pages are accepted for now.

## Tests

```bash
node --test share_service/test/worker.test.mjs     # Node 22 or newer; D1 is stood in for by node:sqlite
```

`tests/test_share_service.py` runs the same tests from pytest and checks that every kind of page `photontest share`
makes passes the Worker's own check.

## Run it yourself

Copy `wrangler.toml.example` to `wrangler.toml`, create a D1 database (`npx wrangler d1 create <name>`), put its id in
the file, then:

```bash
npx wrangler d1 execute <name> --remote --file schema.sql
npx wrangler secret put SALT          # any long random string
npx wrangler deploy
```

Point the client at it with `PHOTONTEST_SHARE_URL=https://your-worker.example`. Local: `npx wrangler dev --local`
after `npx wrangler d1 execute <name> --local --file schema.sql`.

Remove a page as the operator: `npx wrangler d1 execute <name> --remote --command "UPDATE shares SET deleted = 1,
title = '', body = '', card = NULL, size = 0 WHERE id = '<id>'"`.
