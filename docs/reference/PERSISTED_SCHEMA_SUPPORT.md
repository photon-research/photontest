# Persisted Schema Support

Status: current compatibility and upgrade authority
Scope: PhotonTest-owned persisted documents and SQLite stores
Last reviewed: 2026-07-25

This document declares the upgrade window implemented by the current code. It is
not a promise of permanent support for every historical artifact. Unknown future
versions fail closed so an older application cannot silently reinterpret newer
state.

## Supported surfaces

| Owner and persisted surface | Current writer | Directly readable or migratable input | Failure and recovery behavior |
|---|---:|---|---|
| Portfolio JSON (`photontest.config_schema`) | `photontest.portfolio.v1` | v1 and the prior unversioned additive document shape | An explicit unknown version is a validation error. Unversioned documents load with existing additive defaults; the next save writes v1. |
| Canonical GUI result payload (`ResultModel`) | wrapper v2 | wrapper v1, wrapper v2, and the prior unwrapped result object | Unknown wrapper type/version fails closed. Readers preserve additive optional result fields. |
| Run input manifest | `photontest.run-input-manifest.v2` | reconciliation manifest v1 and run-input manifest v2 where the consuming API accepts both | Unknown versions fail closed; manifests are immutable evidence and are not rewritten in place. |
| NiceGUI compatibility result store (`runs.db`) | SQLite v3 | SQLite v1-v3 | Opening v1/v2 first creates an adjacent SQLite backup, then runs the additive migration transaction. Failure restores the backup. Future, malformed, and too-old explicit versions fail before schema mutation. |
| PhotonDesk workspace (`photondesk.db`) | SQLite v3 | SQLite v2, v3, plus the explicitly supported unversioned pre-0.8 shape | Every real migration is backed up and verified. Failure restores the original. Future versions and unsupported v1 fail before migration. |
| Live control store (`control.db`) | SQLite v1 | v1 | Current demo-phase control state only. Prior legacy `live.db` databases are not opened or migrated by the scheduled executor. |
| Scheduled execution store (`scheduled_execution.sqlite3`) | SQLite v2 | v1 through a forward-only additive migration, plus v2 | Opening adds recording and owner-accounting tables and schema metadata. Original tables and fill payloads remain readable by the schema-1 reader; see the PhotonLive Pro `README.md`, "Reconciliation recording (L5-R part 1)". Retain a stopped copy of state for rollback. |
| Honest-N trial registry | SQLite v1 | v1 plus the prior unversioned `trials` table shape | Opening the unversioned shape first creates an adjacent backup, then adds schema metadata without changing distinct trial rows. Failure restores the original count. Future, malformed, and unsupported unversioned shapes fail before mutation. |
| Python strategy checkpoints | strategy-declared integer, built-ins currently v1 | Exact strategy id, class, implementation hash, and checkpoint schema required by the strategy contract | A mismatch is not coerced. Resume fails with a checkpoint-contract error; the original checkpoint remains unchanged. |

The scheduled live product is still in demo phase. It deliberately does not
carry the retired `live.db` migration chain or recovery state into the new
execution path. Rollback is the prior code revision with its own stopped copy
of state, not opening new scheduled state with an older binary.

## Upgrade and rollback procedure

1. Stop writers and retain the original artifact or database.
2. Open it with the new release. SQLite owners create a timestamped adjacent
   `*.v<old>.*.bak` before migration.
3. Reopen with the new release and verify the reported schema version and normal
   read paths. A second reopen must be a migration no-op.
4. If verification fails, stop the new process and restore the retained backup.
   Do not open a migrated database with an older binary.
5. Keep backups according to operator retention policy; PhotonTest does not delete
   them automatically.

Portfolio and result documents are migrated on read/write rather than rewritten
in place: legacy input remains untouched, and the current schema appears only in
new output.

## Release evidence

`photontest.release_attestation.discover_schema_versions()` binds the current and
minimum supported versions into candidate identity. A version-window change
therefore changes the candidate schema hash and invalidates receipts for another
candidate.

Required focused evidence is:

- current creation and reopen;
- each declared prior-version fixture opening or migrating;
- a second idempotent reopen;
- unknown-future and malformed-version rejection before mutation;
- injected migration failure followed by successful restore/reopen;
- a representative physical historical shape that executes the complete ordered
  migration chain rather than only relabeling a current database;
- schema and application version presence in release/support evidence.

Release publication remains separately gated. Passing these local migration tests
does not authorize package publication or a live-state upgrade.
