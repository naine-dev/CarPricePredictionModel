# Car Price Prediction — Roadmap (Train → Ship → Retrain)

Single source of truth for "what comes next". Work top to bottom. A phase is done only when
its **Exit criteria** are all true. Tick boxes as you go..

## 0. Locked decisions

| # | Decision | Consequence |
|---|----------|-------------|
| D1 | Data = PakWheels **asking prices** (not sale prices) | Product wording: "estimated market asking price". Sale-price feedback is used for *calibration*, not mixed into training (see Phase 8). |
| D2 | Currency = **PKR** | API returns PKR; no FX anywhere. Round to nearest PKR 5,000 for display. |
| D3 | Priority = **quality of predictions** | Benchmark several model families; regression on log(price); give a price *range*, not just a point. |
| D4 | Training runs on **GitHub Actions** (scheduled/manual), not Lambda | Free, 6h limit, 7 GB RAM, easy logs + approval step. Lambda is dropped. S3 stays for artifacts. |
| D5 | One shared Python package used by training **and** API | Prevents train/serve skew. |

## 0.1 Findings from the current code (fix in Phase 1–4)

- `model/car_price_prediction.py` is a **3-class classifier** (`price_category`, one softmax layer), not a price regressor.
- `price_category` is *derived from price* → target leakage if used as a feature. `api/api_endpoints.py` even asks the **user for `price`** and `price_category` as inputs — the API would require the answer to predict the answer.
- API loads `model.joblib`, but training never produces it. Preprocessing (scaler, one-hot columns) is not saved.
- `title` (e.g. "Toyota Sienta 2019") is used as a high-cardinality one-hot; `model` column is actually the **year**; `post_date`, `post_day_of_week`, `color` are weak/noisy; `mileage_category` is derived.
- Random `train_test_split` on scraped listings leaks: the same car re-posted appears in both train and test.
- Dataset is 47,657 rows (not 30k) — use the real number everywhere.

---

## Phase 1 — Repo foundations  _(½ day)_ — ✅ DONE

- [x] Restructure into a package (root `pyproject.toml`, `src/carprice`; legacy `model/`, `api/` left untouched for now; `project_config/` is the TF/WSL environment):
  ```
  src/carprice/        # schema.py, features.py, model.py, predict.py, validate.py
  training/            # retrain.py, stages/, configs/
  api/                 # FastAPI app (imports carprice)
  tests/
  docs/
  ```
- [x] Root `.gitignore`; `uv.lock` kept; Python >=3.12,<3.14. (`.idea/` files are still tracked — untrack when convenient.)
- [x] `ruff`, `pytest`, `pre-commit` config (run `uv run pre-commit install` once) and `.env.example`.
- [x] Decided: `data/` is git-ignored and reproducible from the CSV; hash-named snapshots go to S3 in Phase 6/8. Original dataset decision:: keep CSV out of git history growth → store snapshots in S3 (hash-named), keep only a small sample in repo.
- [x] (optional, later) Rename project/IDE module (`learningtensorflow` → `carprice`) when convenient.

**Exit:** `uv run pytest` and `ruff check` pass; CI workflow (`.github/workflows/ci.yml`) runs them on every push. ✅ (CI not yet seen running — needs first push.)

## Phase 2 — Data audit & cleaning of the base dataset  _(2–3 days)_ — ✅ DONE (see `docs/data_contract.md`)

Goal: a trustworthy `clean_base.parquet` + a frozen **golden test set**.

- [x] Profile every column (nulls, ranges, cardinality, weird values like `registered = "Un-Registered"` vs city, `"Not Available"` transmission).
- [x] Parse `title` → `make`, `model_name`, `variant`, (year is already in `model`; rename to `model_year`).
- [x] **Drop leakage/derived columns** from features: `price_category`, `mileage_category`, `vehicle_age` (recompute from `model_year` & `post_date` if kept), `post_day_of_week`.
- [x] Hard-rule cleaning (log counts removed per rule): year range, mileage 0–1M and plausible for age, engine cc range per fuel type, price floor/ceiling, placeholder prices (e.g. 1, 12345, 111111).
- [x] Statistical outliers: per `(make, model_name, model_year)` group use median/MAD on `log(price)`; **flag, inspect, then drop** — don't drop blindly.
- [x] **Deduplicate re-posts**: key on `(title, city, mileage, engine_capacity, color)` ± price; keep latest.
- [x] Normalize categories (city spelling, `registered` → registered_city / unregistered boolean).
- [x] **Golden test set** (e.g. 10%): split **by group** (duplicate-key group) and, if `post_date` span allows, hold out the **most recent** period. Save with hash; never train on it, never tune on it.
- [x] Write `docs/data_contract.md`: columns, types, allowed ranges, vocab files (`makes.json`, etc.).

**Exit:** `train_pool.parquet` + `golden_test.parquet` exist, reproducible from `uv run python training/prepare_data.py`, cleaning report in `data/cleaning_report.json`. ✅

## Phase 3 — Model development  _(1–2 weeks, the quality phase)_ — ✅ DONE except TF refit + ensemble (optional, later)

Target: `y = log(price)`. Metrics (report all, on CV and golden set): **MdAPE**, MAPE, **% within ±10% / ±20%**, RMSE on log price, plus per-segment (make, price band, age band).

- [x] Baseline 0: median price by `(make, model_name, model_year)` with fallbacks. **Golden MdAPE 7.2%, within-10% 61.7%, within-20% 84.2%.** Anything fancier must beat this.
- [ ] Baseline 1: ridge regression on a clean feature set.
- [x] Contender A (CatBoost, untuned `catboost_v0`): **CV MdAPE 5.7%, golden MdAPE 5.6%, within-10% 71.5%, within-20% 89.3%.** Weak spots: cars > 20y old (13.6%), price < 1M (11.0%), > 10M (8.1%). Best iterations hit 1.7k–2.9k of 3k max → not converged, tune next.
- [x] CatBoost tuning (Optuna, 13 trials, 2 CV folds, no golden): hyperparameters barely matter (best vs untuned: RMSLE 0.1475 vs 0.1476). `catboost_v1` confirmed on 5 folds: CV MdAPE 5.7%, golden 5.6% — same as v0. Gains must come from features/data, not tuning.
- [x] LightGBM (`lightgbm_v0`, 3 s/fold): **CV MdAPE 5.4%, golden 5.3%, within-10% 71.8%, within-20% 89.7%** — best single model so far, and ~100x cheaper to train than CatBoost.
- [x] TF embeddings MLP (`tf_embed_v0`): CV MdAPE 5.5% (best CV RMSLE 0.140) but golden 5.8% / bias −2% — the fixed-epoch refit on the full pool is unstable (best epochs varied 65–179). Next: average the 5 fold models instead of refitting.
- [x] Error analysis (OOF, train pool only; `training/error_analysis.py`) → new cleaning rules (fake mileage like 123456, engine-size typos) and feature set v2 (EV flag, title tokens, title displacement). Re-cleaned data: 39,651 train / 4,448 golden rows. v2 features alone: ~no gain (golden MdAPE 5.2%, within-10% 72.5%) — error is mostly label noise.
- [x] **LightGBM tuned (`lightgbm_v1`, Optuna 60 trials, 5-fold OOF, no golden): CV MdAPE 5.08%, within-10% 73.8%; GOLDEN MdAPE 5.2%, within-10% 73.9%, within-20% 91.0%, RMSLE 0.140.** Winner: Huber loss (alpha 0.13), extra_trees, 26 leaves, ~3.5k rounds at lr 0.04 (`artifacts/lightgbm_v1_params.json`). Current best single model.
- [x] Blend (older, pre-re-clean numbers; `training/blend.py`, weights fit on OOF only): CV MdAPE 5.2%, golden 5.3%, within-10% 72.5%, RMSLE 0.138 — a small gain over LightGBM alone on golden.
- [ ] Contender B: TensorFlow/Keras MLP with **embeddings** for categoricals (keeps your TF learning goal; may win as part of an ensemble).
- [ ] Group K-fold CV (same grouping as golden split); tune with Optuna (budgeted).
- [x] **Uncertainty:** quantile models (P10/P50/P90) or conformal prediction → API returns `price_low / price_mid / price_high`.
- [x] Error analysis: worst 100 predictions, per-segment bias, rare make/model behaviour (fallback to make-level when model unseen).
- [x] Sanity/invariant tests (`carprice.sanity`, `training/sanity_check.py`, `tests/test_model_artifact.py`; thresholds set from measured data effects): newer year ↑ price, lower mileage ↑ price, same car different city small delta.
- [x] Winner: tuned LightGBM (Huber) + P10/P90 quantile models with conformal calibration (golden 80% band covers 79.9%). Monotone constraints tested and rejected (cost ~0.2 pt MdAPE). Model card: `docs/model_card.md`.
- [x] Packaged as one artifact: `artifacts/models/v1.0.0/model.joblib` (encoder + 3 LightGBM boosters + conformal offset + metadata), loaded by `carprice.predictor.PricePredictor`. No separate scaler.

**Exit:** champion `v1` beats baseline 0 by a clear margin on golden set, model card written, artifact loads and predicts in a fresh process via `carprice.predict`.

## Phase 4 — Inference package & API contract  _(2–3 days)_ — ✅ DONE (code in `service/`, docs in `docs/api.md`)

- [x] `carprice.predict.predict(features) -> {low, mid, high, model_version}` — the *only* inference path.
- [x] New request schema (no price, no category fields):
  `make, model_name, variant?, model_year, mileage, fuel_type, transmission, engine_capacity, assembly, city, registered_city/unregistered, color?, client_id`
- [x] Unknown-category handling (graceful fallback + `warnings[]` in response).
- [x] Endpoints: `GET /health`, `GET /meta` (versions, allowed vocab for front-end dropdowns), `POST /predict`, `POST /feedback`, `GET /admin/stats` (auth).
- [x] Response: `predicted_price`, `range`, `currency="PKR"`, `model_version`, `request_id`.
- [x] Model loading from local file now (S3 pointer later, Phase 8). Loaded at startup; `ModelHolder` swaps atomically; `/admin/reload-model`.
- [x] Tests: schema validation and API behaviour (`tests/test_api.py`), reference-car regression via `carprice.sanity`. Latency measured by hand (≈41 ms/request), not yet an automated budget test.
- [x] Dockerfile (runtime + api deps only, no TF/sklearn/pyarrow). `/predict` ≈ 41 ms per request over HTTP locally. ⚠ Image not built here (no Docker installed) — build it once in CI or on a machine with Docker.

**Exit:** all endpoints verified against the real model in a clean runtime-only environment; tests green; OpenAPI generated. `docker build` is verified by the new CI job on first push (not run locally).

## Phase 5 — Supabase schema  _(1–2 days)_ — ✅ DONE (code verified on embedded PostgreSQL 16; **not yet applied to a real Supabase project** — see `docs/database.md`)

Use SQL migrations in `supabase/migrations/` (not click-ops).

- [x] `raw_requests` — one row per prediction (`features jsonb`, unrounded estimate + P10/P90, `model_version`); format and band constraints.
- [x] `feedback` — `request_id` UNIQUE + FK (one feedback per request, enforced by the database), `label_type`, `price_pkr` bounds, `status` (pending/accepted/quarantined/rejected), `reason_code`, `trust_score`.
- [x] Views `feedback_quarantine` and `training_candidates` (accepted, not yet consumed by a *succeeded* run); `training_run_rows(run_id, feedback_id)` for idempotent consumption.
- [x] `model_versions` — registry; a partial unique index allows exactly one `champion`, and a champion must be approved.
- [x] `training_runs` — trigger, outcome, snapshot hash, git sha, report URI.
- [x] RLS on every table with no policy for `anon`/`authenticated` (public keys read nothing). Least-privilege roles `carprice_api` (insert/select only) and `carprice_trainer` (column-limited feedback review, run log, registry), each tested.
- [x] `SupabaseStore` (`service/store_supabase.py`): pooled psycopg, pgbouncer-safe, duplicate feedback → 409, store outage → 503 on `/feedback`/`/admin/stats` while `/predict` keeps serving.
- [x] Async logging in API (background task, never blocks or fails `/predict`) — Phase 4, now persisted.

**Exit:** migrations apply on a clean PostgreSQL with Supabase's roles; `/predict` + `/feedback` write rows end-to-end (tests). Remaining manual step: create the Supabase project, run the migrations, set the two role passwords, set `STORE=supabase` + `DATABASE_URL` (`docs/database.md`).

## Phase 6 — Infrastructure & first deploy  _(2–3 days)_ — 🟡 CODE & CONFIG DONE; the account steps are yours (`docs/deploy.md`)

- [x] Budget alarm as code (`infra/aws/budget.yaml`: gross-spend budget, alerts at 20/50/100% actual + 100% forecast) — **deploy it first**. 🔑 not yet deployed.
- [x] Storage as code (`infra/aws/storage.yaml`): private, encrypted, versioned, HTTPS-only bucket; read-only `carprice-api-reader` and no-delete `carprice-publisher` IAM users; keys created by hand. 🔑 not yet deployed. `cfn-lint` clean.
- [x] S3 layout + pointer: `models/latest.json` → `models/<version>/model.json.gz` (+ metrics, card, sha). `training/publish_model.py` uploads (immutable versions, pointer written last, `--promote`, `--pointer-only` rollback).
- [x] **Download-at-startup** (`service/model_source.py`): pointer validated, sha256-verified, cached by version, atomic file replace, retried on network errors; `/admin/reload-model` re-reads the pointer. Model file format changed to **gzip JSON — no pickle** (a file fetched over the network must not be unpickled); predictions identical to before on all 4,448 golden rows.
- [x] Render blueprint (`render.yaml`, Docker, free, Singapore, `/health`), keep-alive workflow (`keepalive.yml`, needs repo variable `API_URL`), `scripts/smoke_test.py`.
- [ ] 🔑 Run the checklist: budget → bucket → keys → publish → Supabase → Render → smoke test → `API_URL`.
- [ ] CORS to the Vercel domain (Phase 7); **rate limiting per IP / `client_id` still open** (public endpoints) → do before sharing the URL widely.
- [ ] CI/CD: Render auto-deploys the linked branch on push; wire "deploy only after CI passes" when the repo is on GitHub.

**Exit:** public `POST /predict` works from curl, rows land in Supabase, model loaded from the S3 pointer — verified locally with a fake S3 server; real-account verification pending.

## Phase 7 — Web front-end  _(1 week)_ — ✅ BUILT & TESTED (`web/`, `docs/web.md`); 🔑 Vercel deploy pending (`docs/deploy.md` step 10)

- [x] React 19 + Vite 8 + TypeScript; form built from `GET /meta` (make → model suggestions, free text allowed for unseen cars), client-side validation mirroring the API limits.
- [x] Result: estimate in rupees and lakh/crore, 80% range bar, model warnings, and plain "asking price from PakWheels (April–May 2024), not a sale price" wording.
- [x] Feedback UI: sold for / worth / listing at, price field that understands "28 lakh", optional notes with a privacy reminder; 409/404/503/network each handled; resets per estimate.
- [x] Loading, cold-start ("server is waking up"), error + retry, and validation states; light/dark; mobile-first (375 px, no horizontal scroll); keyboard- and screen-reader-friendly markup.
- [x] 75 front-end tests + backend contract tests on shared fixtures (`/contract`, including a recorded real 422). Verified in a real browser against the real model.
- [x] CI job (`web`: typecheck, tests, build); `web/vercel.json`; `VITE_API_URL`.
- [ ] 🔑 Deploy to Vercel and set `CORS_ORIGINS` on Render; then test the deployed pair on a phone.
- [ ] Not done: Urdu, Content-Security-Policy (added in Phase 10, built from `VITE_API_URL`), real-device / Safari / screen-reader testing, rate limiting (Phase 10).

**Exit:** a stranger can get a prediction and submit feedback on mobile and desktop — verified locally; deployed verification pending.

## Phase 8 — Retraining pipeline  _(1–2 weeks)_ — ✅ BUILT & TESTED (`training/retrain/`, `src/carprice/{training,gate,feedback_review}.py`, `docs/retraining.md`); 🔑 GitHub/AWS setup pending

Design change vs the original sketch: **new listings** (same label meaning) are the training data; **feedback** is reviewed and used for monitoring/calibration, not training.

- [x] **check** (weekly): new listing batches the champion has not seen (by content hash) ≥ threshold, or forced.
- [x] **S1/S2** listings through the Phase-2 cleaning with quarantine; unreadable batches reported, not fatal. Feedback reviewed (ratio plausibility, floods, repeats, trust) into `accepted/quarantined/rejected` via the least-privilege DB role; sale-vs-estimate calibration reported.
- [x] **S3** snapshot with content hashes; golden membership stable as data grows.
- [x] **S4** same recipe and hyper-parameters as the champion, recency weighting, conformal range.
- [x] **S5** gate: challenger vs champion on the same golden set with a paired bootstrap — not worse, **clearly** better (CI below zero overall or on newer listings), no segment regression, honest 80% range, sanity suite, speed/size. Fails closed. (A real dry run showed a noise-level gain must not pass — fixed.)
- [x] **S6** promote (separate job behind a required-reviewer environment): data snapshot + model → S3, pointer moved last, registry updated; idempotent; refuses blocked/tampered/overwriting promotions. Rollback via `--pointer-only`.
- [x] API **follows the pointer** (`MODEL_POLL_SECONDS`), rejects models that fail to load or predict.
- [x] GitHub workflow (`retrain.yml`: check → retrain → promote), OIDC roles (`infra/aws/github-oidc.yaml`): the unattended job can only read; only the approved job can write.
- [ ] 🔑 Setup: OIDC stack, two GitHub environments (`production` with required reviewers), variables/secrets, first batch, first manual run (`docs/retraining.md`).
- [ ] Known gap: no time feature in the model — a candidate cannot learn a price *trend*; see the doc.

**Exit:** a manual-dispatch run produces a candidate, a gate report, an approval, a live swap, and a verified rollback — each piece verified separately here; the full chain in GitHub is pending.

## Phase 9 — Monitoring & drift  _(3–4 days)_ — ✅ BUILT & TESTED (`src/carprice/monitoring.py`, `training/monitor/`, `docs/monitoring.md`); 🔑 migration + first run pending

- [x] Daily job (`monitor.yml`): last 7 days vs the previous 28 days of live traffic and vs the training data — PSI per feature (model year, mileage, engine, make, fuel, transmission, assembly, city, registered), prediction-distribution PSI and median shift, **unknown make/model rate**, request volume, **p50/p95 latency** (new `raw_requests.latency_ms`), feedback error and bias (listing price / estimate / confirmed-sale ratio), `/health` probe and served-vs-pointer version.
- [x] Metrics stored in `monitoring_metrics` (+ `monitoring_latest` view); report as workflow summary and a self-contained HTML artifact with sparklines.
- [x] **Alerts** = one GitHub issue per alerting metric (opened, commented while it persists, closed on recovery); only `alert` status pages, `warn` is report-only. One drift event → one issue.
- [x] Too little data is `insufficient`, never a made-up number; comparison with training warns but never alerts (users' questions are not a sample of listings).
- [x] Dry run on the real champion and real cars: normal week ok, injected drift → exactly two alerts.
- [ ] 🔑 Apply migration `20261101000000_monitoring.sql`, redeploy the API (records latency), set `API_URL`, run the workflow once (`docs/monitoring.md`).
- [ ] Not covered: error-rate (failed requests are not logged), continuous uptime record, per-segment accuracy from feedback, a pager. Spend anomalies stay with AWS Budgets.

**Exit:** a drift alert can be triggered on purpose in a test and reaches you — verified with simulated traffic and a fake GitHub API; real delivery pending.

## Phase 10 — Hardening  _(ongoing, first pass 3–4 days)_ — ✅ BUILT & TESTED (`docs/hardening.md`, `RUNBOOK.md`, `privacy.md`, `security.md`); 🔑 account-side steps pending

- [x] **Rate limiting** per client address (token buckets, before the body is parsed) on `/predict`, `/feedback`, `/meta`, `/admin/*`; a second key on `client_id`; a whole-instance ceiling; `429` + `Retry-After`, readable by the web app; `/health` and CORS preflights exempt.
- [x] **Address resolution behind a proxy** that cannot be spoofed (`TRUSTED_PROXY_HOPS`, rightmost trusted entry, IPv6 /64 grouping) and `GET /admin/whoami` to verify it after deploying.
- [x] Request body limit (declared and chunked), security response headers, no `Server:` header.
- [x] Feedback integrity: must match the estimating client's id, not older than 90 days, one per estimate; admin token cannot be brute-forced.
- [x] Verified over real HTTP against the real model; mutation-checked tests; friendly messages in the web app.
- [ ] 🔑 After deploying: check `/admin/whoami` (Render's real proxy chain was not verifiable here).
- [x] Privacy and retention policy (`docs/privacy.md`): `purge_old_data()` migration, CLI, monthly workflow; privacy note on the site.
- [x] Runbook (`docs/RUNBOOK.md`): routine, deploy, rollback, rotation, incidents, backups, load test.
- [x] Security review (`docs/security.md`): dependency audit and secret scan (also in CI), SHA-pinned actions, Dependabot, CSP, admin-token length rule.
- [x] Load-test script (`scripts/load_test.py`), validated locally.
- [ ] 🔑 Backups: confirm what Supabase provides, take a dump, rehearse one restore (runbook).
- [ ] 🔑 Real load test on Render; apply the retention migration; GitHub security settings (`docs/security.md`).
- [ ] Load test `/predict` on the real Render instance (memory ~200 MB measured locally; latency p95 target < 300 ms).
- [ ] `docs/RUNBOOK.md`: deploy, roll back, rotate keys, retrain by hand, restore.
- [ ] Security review pass: secrets, `pip`/`npm` dependency audit, Content-Security-Policy once the domains are final, GitHub Actions pinned to commit SHAs.
- [ ] Optional: CDN/WAF (Cloudflare) in front for real DDoS protection; a CAPTCHA on feedback if junk appears; shared (Redis/DB) limiter state before running more than one instance.

## Phase 11 — Android app  _(after web is stable)_ — 📝 PLANNED (`docs/android.md`); the web app and API are deployed and verified

- [ ] Jetpack Compose client over the same API (`/meta`, `/predict`, `/feedback`); reuse OpenAPI to generate the client.
- [ ] Offline-tolerant feedback queue; Play internal testing track.

---

## Phase 12 — AskWheels redesign  _(owner's design handoff)_ — 🟡 WEB RELEASE 1 DONE (`docs/web.md`)

- [x] Web: new look and structure (Home, Estimate, Result, Compare, History, About), South Asian price grouping, bundled fonts, hash routes.
- [x] API: estimates carry a High/Medium/Low `confidence` label (`service/confidence.py`); `/meta` carries `model_info` (listings, typical error) so no number on the site is invented.
- [x] History kept in the browser instead of accounts (decision: no accounts yet); similar listings as statistics, not scraped rows (decision).
- [x] API + web: "What moved the price" (`factors`), price by model year (`year_trend`), similar-listing statistics (`similar`), market insights (`GET /insights`, `service/data/market.json`). Contract fixtures updated; older clients ignore the new fields.
- [ ] Accounts / Sign in (Supabase Auth) and history across devices: a project of its own with privacy review.
- [ ] Android: apply the handoff's Android screens (`docs/android.md`); the API additions are already compatible (unknown fields are ignored).

---

## Operating loop (steady state)

```
weekly   check job → enough new validated data? drift? ──no──► stop
                                  │yes
                          retrain.py (S1..S5) ─► gate fails ─► stop, keep champion, file report
                                  │pass
                      candidate + report ─► you approve ─► champion + latest.json ─► API swaps
monthly  refresh listings, review quarantine, review segment errors, review costs
quarterly re-run model-family benchmark (Phase 3) — a new architecture may beat the incumbent
```

## "What's next?" cheat-sheet

| If you're at… | Next action |
|---------------|-------------|
| Phases 1–10 built | **Finish the account-side setup (`docs/deploy.md`, `docs/retraining.md`, `docs/monitoring.md`, then the 🔑 list in `docs/security.md`)** |
| Clean data exists | Phase 3 baseline 0, then CatBoost |
| Winner chosen | Phase 4 `carprice.predict` + API schema |
| API local-green | Phase 5 Supabase migrations → Phase 6 deploy |
| Deployed | Phase 7 web UI with feedback |
| Feedback flowing | Phase 8 pipeline (start by coding S2 validation + S5 gate as tests) |
| Pipeline live | Phase 9 monitoring → Phase 10 hardening → Phase 11 Android |
