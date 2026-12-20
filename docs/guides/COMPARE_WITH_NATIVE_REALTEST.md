# Compare against native RealTest

This guide runs the same `.rts` script in native RealTest and in PhotonTest and
compares the trades. Use it to settle how RealTest behaves before changing
PhotonTest, and to check an imported script.

## What you need

- **A PhotonTest source checkout.** The client, `tools/realtest_api.py`, is not
  part of the installed wheel. Run it with the checkout's Python environment.
- **Your own RealTest service.** This is a private HTTPS job service that you run
  on your own Windows machine with your own licensed RealTest install (currently
  beta 2.0.99.22), with its URL and a bearer token. The RealTest licence covers
  only its licensed user, so keep the service for your own use and do not share
  its URL or token. PhotonTest does not include RealTest or a licence.
- The script and data from [Import a RealTest script](IMPORT_REALTEST_SCRIPT.md)
  (`momentum.rts` and `prices.csv`), and an installed PhotonTest for the
  PhotonTest side.

Store the connection once per machine. The client reads it from there, so you never
put the token on a command line:

```bash
mkdir -p ~/.config/realtest-service && chmod 700 ~/.config/realtest-service
cat > ~/.config/realtest-service/connection.json <<'JSON'
{"url": "https://<your-service-host>", "token": "<your service token>"}
JSON
chmod 600 ~/.config/realtest-service/connection.json
```

`--url`, `REALTEST_API_URL` and `REALTEST_SERVICE_TOKEN` override the file.

## 1. Check the service

```bash
TOKEN=$(python3 -c 'import json,os;print(json.load(open(os.path.expanduser("~/.config/realtest-service/connection.json")))["token"])')
URL=$(python3 -c 'import json,os;print(json.load(open(os.path.expanduser("~/.config/realtest-service/connection.json")))["url"])')
curl -s -H "Authorization: Bearer $TOKEN" "$URL/health"
```

The answer names the service version, the RealTest build and the SHA-256 of its
executable (`bundle_engine.sha256`). A `401` means a wrong token; a timeout means
the machine or network route is down.

## 2. Run the script natively

From the PhotonTest checkout:

```bash
.venv/bin/python tools/realtest_api.py \
  --script /path/to/momentum.rts \
  --expected-engine-sha256 <sha256 from /health> \
  --output /path/to/native/momentum
```

The client sends the script with the CSV files it names (`?scriptpath?\prices.csv`
must sit beside the script), saves the request before submitting, waits for the
job and downloads the results. The output folder must be new or empty. It exits
with status 0 when the job succeeded and prints the job id and engine identity.

The folder then holds, among others:

| Path | Content |
|---|---|
| `artifacts/trades.csv` | RealTest's full trade list, including `Skip` rows for candidates it did not take. |
| `artifacts/summary.csv`, `artifacts/stats.csv` | RealTest's test summary and daily statistics. |
| `artifacts/executed.rts` | The script as RealTest ran it, with service paths filled in. |
| `artifacts/errorlog.txt`, `artifacts/batchlog.txt` | RealTest's own logs. |
| `results/*.json` | The same results through the service API. |
| `request.json`, `job.json`, `status.json` | What was sent, the job id and the final status. |

Useful options:

- `BarSize` comes from the script; pass `--barsize Daily` if the script has none.
- `--start` and `--end` set the test window; they accept dates or
  `YYYY-MM-DD HH:MM`. An end time of exactly `00:00` is rejected.
- `--mode` is `test` (default), `parse`, `test-scan` or `optimize`. `parse` also
  imports the data; it is not a syntax-only check.
- `--resume JOB_ID --output <new folder>` collects a job that was already
  submitted. After an unclear submit (for example a network error), rerun with
  `--retry-submission --output <same folder>`: it resends the saved request once,
  with the same idempotency key.

The service passes literal Import `StartDate`/`EndDate`, `CSVDateFmt`, `DateInput`
and `ImportMode` to RealTest unchanged. A `DataValueFile` CSV beside the script is
sent along too. Shell commands, paths outside the script's folder and DLLs are
refused. Check the live request schema at `$URL/openapi.json` when in doubt.

## 3. Run the same script in PhotonTest

Follow steps 4 and 5 of [the import guide](IMPORT_REALTEST_SCRIPT.md). The script
and CSV must be the same files you sent to RealTest.

## 4. Compare the trades

Run this beside `momentum.rts`, with the native output folder from step 2:

```python
import pandas as pd
import photontest as pt
from photontest.app_services.adapters.photontest_adapter import build_advanced_strategies_from_config
from photontest.loader import load_with_notes
from photontest.realtest_execution import load_ohlcv_csv

NATIVE_TRADES = "/path/to/native/momentum/artifacts/trades.csv"

config, _ = load_with_notes("momentum.rts")
result = pt.run_backtest_advanced_fast(
    build_advanced_strategies_from_config(config), load_ohlcv_csv(config.data_source),
    initial_capital=config.initial_capital, options=config.engine_options,
)
photon = pt.trades_frame(result)
photon = pd.DataFrame({
    "symbol": photon["symbol"], "date_in": photon["entry_date"].dt.normalize(),
    "qty": photon["shares"].round(4), "price_in": photon["entry_price"].round(2),
    "date_out": photon["exit_date"].dt.normalize(), "price_out": photon["exit_price"].round(2),
})

native = pd.read_csv(NATIVE_TRADES)
native = native[native["Side"] == "Long"]          # drop "Skip Long" rows
native = pd.DataFrame({
    "symbol": native["Symbol"], "date_in": pd.to_datetime(native["DateIn"], format="%m/%d/%y"),
    "qty": native["QtyIn"].astype(float), "price_in": native["PriceIn"].astype(float),
    "date_out": pd.to_datetime(native["DateOut"], format="%m/%d/%y"),
    "price_out": native["PriceOut"].astype(float),
})

keys = ["symbol", "date_in", "date_out"]
both = photon.merge(native, on=keys, how="outer", suffixes=("_photon", "_native"), indicator=True)
print(both["_merge"].value_counts().to_string())
matched = both[both["_merge"] == "both"]
for column in ("qty", "price_in", "price_out"):
    diff = (matched[f"{column}_photon"] - matched[f"{column}_native"]).abs()
    print(f"{column}: {int((diff > 0.005).sum())} of {len(matched)} differ")
print(both[both["_merge"] != "both"].to_string())
```

This comparator is for the guide's one-strategy, long, Daily synthetic example,
whose inputs author prices to two decimals. Preserve strategy, side and any
repeated trade multiplicities when adapting it to another portfolio. Native trade
exports show quantity to six decimals and PnL/equity to cents; displayed price
precision varies by row, so use the tolerance supported by that export and case.
For intraday portfolios, preserve actual event times and align event phases and
source-bar completion; do not blanket-shift or normalize timestamps. Compare costs,
PnL and equity as well as entries and exits. The [F2 comparison
boundary](../reference/REALTEST_COMPATIBILITY.md#f2-native-comparison-boundary-2026-10-06)
records the current export and remaining-parity limits. Matched rows and trades
only on one side (`left_only` is PhotonTest, `right_only` is RealTest) are evidence
to explain, not by themselves a parity conclusion. Side-by-side `summary.csv` and
`pt.summary` numbers are a quick first check, but they do not show where a
difference starts.

## 5. Explain every difference

Give each difference one of these causes, with the evidence that shows it:

- a PhotonTest defect (fix it, then rerun the comparison);
- RealTest using later data than it should, which PhotonTest deliberately refuses;
- an accepted, documented difference;
- different data or a different RealTest build;
- a form PhotonTest does not support;
- unresolved, with the smallest case that still shows it.

The known deliberate differences are listed in the
[compatibility reference](../reference/REALTEST_COMPATIBILITY.md#deliberate-realtest-differences).
A succeeded job is evidence for the RealTest build it reports, not for other
builds.

## Settle one question per case

To settle one behaviour, write the smallest script that shows it, on a few rows of
synthetic data, with dates and quantities you can check by hand.

When a case reads values through a `TestScan`, give it **one measured item** plus
the bar date. When any scan item fails in RealTest, the whole scan export can be
missing while the parse and test logs stay clean, so a case with several items
cannot tell you which one failed. Avoid reserved scan item names such as `Close`
or `Median`. Example, added to the import guide's script:

```text
Settings:
    ...
    TestOutput: Scan
    TestScanAllDates: True

TestScan:
    Filter: Symbol = $AAA
    ObsBarDate: {##} BarDate
    MA50: MA(C, 50)
```

Run it with `--mode test-scan`; the values arrive in `artifacts/scan.csv` (one
row per date for `AAA`).
