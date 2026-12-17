# Local Support Bundle

Status: current support and privacy contract
Last reviewed: 2026-07-25

PhotonTest can create one bounded ZIP containing a JSON support manifest:

```powershell
photontest support support.zip --repo-root .
```

PhotonDesk exposes the same operation under **Settings → Support**. The standalone
`photontest-support` entry point remains available for existing automation.

The destination must not already exist. Creation is local and user-triggered;
there is no upload, background collection, scheduled reporting, or telemetry.
The core function `photontest.support_bundle.create_support_bundle()` lets
PhotonDesk or an operator explicitly add already-bounded diagnostics, warnings,
errors, sanitized log messages, capability state, and receipts.

The bundle contains:

- product, Python, platform, and allowlisted dependency versions;
- source commit and dirty state when an explicit repository root is supplied;
- current schema and supported-version identities;
- stable diagnostic envelopes and explicitly supplied sanitized messages;
- explicitly supplied capability state and evidence receipts;
- the privacy/collection policy recorded in the manifest.

It does not crawl the repository, data directory, logs, or home directory. It
does not read environment variables into the manifest. Redaction removes
credentials, cookies, account/broker references, local paths, raw strategy or
portfolio content, raw market data, and broker payloads. Account-specific or
private evidence should remain in its owning system; include only its redacted
receipt or digest.

Every supplied diagnostics, warning, error, log, and receipt section is capped at
50 entries. Nested containers, nesting depth, sanitized text length, and total
uncompressed manifest bytes also have explicit limits recorded in the manifest.
Top-level omissions and nested truncation markers remain visible; a manifest that
still exceeds the hard byte ceiling fails before a ZIP is written. Raw-string
redaction covers structured mappings plus JSON/logfmt assignments, URL queries,
authorization and cookie headers, bearer/basic credentials, multiline messages,
embedded high-entropy tokens, account references, and local paths.

Support bundles are diagnostic evidence, not release or live-trading authority.
Inspect the manifest before sharing it, then transfer it through the user's
chosen channel. PhotonTest never sends it automatically.

## Diagnostic envelope

Public diagnostics use `photontest.diagnostic.v1` with:

- stable `code` and redacted `explanation`;
- owning `surface`, optional `field`, and optional certification `cohort`;
- explicit `state_changed` and `retryable` fields; `state_changed=null` means a
  dispatched operation could not prove whether it mutated state;
- actionable `remedy`;
- `correlation_id`, plus optional `run_id` and `deployment_id`.

Additive fields may be introduced in a minor release. Existing meanings and
codes must not be silently repurposed.
