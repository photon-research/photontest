# GUI

**PhotonDesk is the GUI** (`photondesk/`): React 19 + Vite + TS frontend, FastAPI/SQLite
backend. See `photondesk/README.md`.

The legacy NiceGUI workstation (`photontest_gui/`) was **removed on 2026-07-30**.
Every capability it hosted — domain models, run
manager, result store, worker, charts — had already been rehomed into
`photontest.app_services`, which PhotonDesk uses. Persisted artifacts remain readable: the
`.photontest_gui` storage directory name, `PHOTONTEST_GUI_*` environment variables, and the
`photontest_gui_result` payload type are compatibility identifiers kept in core. Historical
NiceGUI workflows are available in git history.
