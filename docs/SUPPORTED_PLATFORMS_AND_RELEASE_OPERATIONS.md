# Supported platforms and release operations

Updated: 2026-08-05
Status: current candidate policy; exact receipts remain candidate-specific

## Support boundary

PhotonTest declares Python 3.10, 3.11, and 3.12. An OS/Python/install combination is
release-verified only when a clean source or wheel receipt names the exact candidate
commit and artifact hash. Package metadata such as `py3-none-any` or `OS Independent`
describes portability; it is not evidence that every host was tested.

| Profile | Current 0.10.0 candidate status | Claim allowed |
|---|---|---|
| Linux, Python 3.12, authorized source checkout | locally exercised during development | source beta after the frozen candidate checks pass |
| Linux x86-64 clean wheel, Python 3.12 | **supported beta platform**: clean install with the prebuilt Rust core passed (2026-11-23) | supported for the backtest beta |
| Windows x86-64 | **experimental, not supported**: wheel included; checked only under Wine with NumPy 2.0.2, never on real Windows | experimental only; do not imply support |
| macOS | not run | none |
| Python 3.10/3.11 | declared and locally smoke-tested on the prior candidate; current hosted definitions run only 3.12, so the unified plan adds lightweight 3.10-3.12 wheel smokes | declared compatibility, not current-candidate release verification |

Node.js is needed only to rebuild PhotonDesk assets. The installed PhotonDesk launcher
serves the prebuilt frontend and chooses a free loopback port. PhotonDesk development
uses ports 3200/3201; PhotonLive defaults to 8765. Their visible identities remain
`PhotonDesk` and `PhotonTest Live Trading API` respectively.

The beta is a reproducible multi-strategy research engine. It is not a drop-in RealTest
replacement, a blanket live-ready product, or proof that robustness diagnostics prevent
overfitting. The exact supported, limited, and unavailable surfaces are summarized in
[`LIMITATIONS.md`](LIMITATIONS.md).

## Supported install routes

- exact beta wheel supplied by the owner, with the extras needed for the journey;
- authorized source checkout installed editable for development;
- contributor installation with the development extras.

A package-index install is not claimed until publication is separately authorized and
attested. PhotonData is a separate dependency: install it with `pip install photondata`,
not the unrelated PyPI package named `flexdata`. PhotonLive Pro is a separate paid
product; the Core `live_*` extras install broker libraries only and contain no live daemon.

## Clean install and upgrade

For a candidate profile, create a fresh virtual environment, install the exact artifact,
run `python -m pip check`, run `photontest warmup`, execute the offline research journey,
and launch PhotonDesk. Record the Python/OS profile, commit, artifact hash, install
command, and result.

`photontest warmup` compiles the backtest core into the numba cache once (about 4-5
minutes and about 650 MB on an empty cache); without it the first backtest pays that
compile. Run it after every install, upgrade, or deploy of a new version, before the
first scheduled or live run, as the user and with the `NUMBA_CACHE_DIR` the runs will
use. It prints the cache location, checks that a new process compiles nothing, and exits
non-zero if the core did not run or the cache is unusable (for example a
`NUMBA_CACHE_DIR` that is not writable, which numba would otherwise silently replace
with another location). Do not activate a deploy whose warmup failed. A repeat call on a
warm cache takes seconds, so a deploy script can always run it; `photontest warmup
--check` only checks.

Numba keys its cache on the CPU features each process sees. On a hybrid CPU whose cores
report different features (for example the low-power cores of an Intel Core Ultra),
warmup compiles once per kind of core, which takes about twice the time and space.

An install or upgrade rewrites the package files, so the first warmup after it compiles
the core again; the cache files of the same environment path are replaced, not added.
A fresh environment at a new path gets new cache files next to the old ones, so give
each environment its own `NUMBA_CACHE_DIR` (for example inside the environment) and
remove it with the environment.

For upgrades, stop owned workers, back up persistent databases and artifact roots, and
install into a fresh environment. Run `photontest warmup` and the schema/startup and
public-journey checks before switching. Keep the prior environment and backups through
the acceptance window. An upgrade grants no broker, venue, capital, or support authority.

## Rollback

Preserve logs, orders, fills, reconciliation reports, databases, and evidence. Restore
the last verified environment and a compatible backup to a separate path. Any live
resume additionally requires broker reconciliation and the same explicit operator and
capital authority. Never improvise a destructive database downgrade.

## Support and publication

Run `photontest support support.zip` or use **Settings → Support** in PhotonDesk. The
bundle is local, bounded, redacted, and never uploaded automatically.

Before tagging or publishing, require the exact candidate identity, clean artifacts,
rights manifest, supported-profile receipts, remote CI, changelog/version, and owner
decision to agree. Missing Windows, macOS, RealTest-native, legal, broker-open, or human
evidence remains `not_run` or `blocked`; it never becomes a pass by inference.
