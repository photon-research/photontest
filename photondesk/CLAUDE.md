# PhotonDesk: notes for developers and agents

PhotonDesk is the research GUI for PhotonTest: edit a strategy, run a backtest, look at the results,
repeat. Architecture notes are in `docs/ARCHITECTURE.md`; the repository-wide doc map is
`../docs/CURRENT_DOCUMENT_MAP.md`.

## Layout

- `backend/`: FastAPI service with a plain SQLite store (Python 3.12+). Package in `backend/photondesk`,
  tests in `backend/tests`.
- `frontend/`: React, Vite and TypeScript. Unit tests sit in `__tests__` folders; browser tests in `e2e`.

## Run and test

Start the app from the repository root with `python -m scripts.photondesk_dev` (it sets up the
shared loopback capability; do not start the two halves by hand).

- Backend tests: `cd photondesk/backend` then `python -m pytest -p no:cacheprovider -q`
- Frontend tests: `cd photondesk/frontend` then `npm test`; types with `npx tsc --noEmit`

## Conventions

- Keep routes thin; logic goes in `services`. Request and response models live in `models.py`.
- Frontend state lives in Zustand stores; components call the API only through a store.
- New features come with tests. Follow the patterns already in the folder you touch.
- The embedded copilot is read-only and off by default; automation goes through AgentSession or MCP.
- In the lean backend venv, photontest imports are optional; the installed wheel ships the backend
  together with photontest.
- Do not change the engine package `photontest` from PhotonDesk work unless asked.

## Private material

Private strategies, books and their data never go in this repository. They live in a separate private
repository. Fixtures here use synthetic data and made-up names.
