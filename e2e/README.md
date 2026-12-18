# Browser smoke tests (optional)

Drive a real Chrome through the main flows against a running server (`http://127.0.0.1:8000`, seeded, `frontend/dist` built).

```
.venv/Scripts/python -m pip install playwright      # uses the installed Chrome; no browser download
.venv/Scripts/python e2e/browser_smoke.py  <screenshot-dir>   # login, library, document, dashboard, chat, market
.venv/Scripts/python e2e/browser_upload_feedback.py <screenshot-dir>   # upload + live summary, metric correction, admin inbox, sector entitlement
```
They print console errors seen in the page and save screenshots. They write to the dev database (uploads and feedback), so reseed afterwards (`python -m app.seed --reset --summarize`).
