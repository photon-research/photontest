# Deterministic optimization resume

PhotonTest supports explicit resume for deterministic grid and seeded-random research
optimizations. Genetic, Bayesian, and other adaptive searches remain non-resumable.

The parent freezes one ordered plan before execution. Every cell is identified by the complete run
identity, its original ordinal, and its canonical config. Duplicate random configs are therefore
distinct cells. Terminal `ok`, `empty`, and `error` receipts are immutable; an in-flight cell with no
terminal receipt reruns from its beginning.

Native `photontest-opt` stores `optimization_journal.sqlite3` beside its parquet and manifest.
PhotonDesk uses the same `photontest.research.optimization_journal.OptimizationJournal` against its
managed SQLite connection. The honest-N `TrialRegistry` is separate and is not used for resume.

Use `photontest-opt --resume` with the same config and output directory. PhotonDesk exposes
`POST /api/sessions/{session_id}/optimizations/{optimization_id}/resume` only for interrupted or
failed grid/random jobs. Cancelled or completed jobs are cloned/restarted instead.

Resume refuses any changed implementation, base strategy, data/sample, plan, seed/limits,
objective/direction, capital, engine/cost options, capture mode, or schema. Source checkouts require
a clean commit/tree identity. An installed non-Git wheel is bound to a SHA-256 digest computed from
its installed distribution payload. `PHOTONTEST_IMPLEMENTATION_IDENTITY=sha256:<64 hex digits>`
(or the equivalent explicit API argument) is only an optional expected-value pin and must match the
computed digest. Editable installs, mutable labels, incomplete distributions, and mismatched pins
are rejected.
There is no mismatch override and no selective retry of error cells.

On backend startup, orphaned `running` optimizations become `interrupted`. Repeated completion is
idempotent: journal receipts are immutable and PhotonDesk trial rows are unique by optimization and
original trial ordinal.

## Walk-forward optimization

PhotonTest also supports explicit resume at completed WFO window boundaries for grid and seeded-
random searches. The same SQLite journal implementation stores an exact ordered window plan and one
terminal receipt per completed window. Native `photontest-opt --mode wfo --resume` and PhotonDesk's
existing optimization resume endpoint reconstruct the independent-window result from that contiguous receipt
prefix, then rerun the first missing window from the beginning of its IS search.

Supported forms are anchored or rolling WFO, equal-split or explicit bar-count windows, and both
`raise` and `skip` window-error policies. Resume revalidates the full optimizer identity plus exact
IS/OOS and warmup bounds. Changed data, portfolio, implementation, objective, costs, window settings,
or error policy refuse reuse. A prefix hole, altered receipt, or incomplete OOS/sample evidence is
corruption and fails closed.

Candidate-OOS capture, genetic/Bayesian or other adaptive search, CV optimization, and mid-window
recovery are not resumable. Ordinary non-resume runs using those existing modes remain available.
Cancelled WFO jobs are not offered for resume. This workflow is Photon-native; it does not claim
native RealTest resume compatibility.


### Corrected sample economics (2026-09-11)

WFO windows are independent diagnostics: holdings, cash, orders and switching
costs do not carry between winners. Non-overlap can reconstruct a hypothetical
independent-window index; overlapping windows retain their evidence without an
aggregate curve. Pre-correction receipts lacking `oos_opening_equity` remain
readable, but cannot reconstruct their missing first return. Rerun WFO without
resume into a new output; preserve the old output for comparison. The existing
implementation-identity check may reject an older-release journal earlier.

Since 0.11.1 every window reads all earlier bars. Windows journaled by an older
version cannot be resumed.
