# Blackberry scoring API

This Django service reads current data from Azure SQL, uses the five BO models and their locally stored artifacts, and returns scores, forecasts, or holdout evaluations over JSON APIs. It does not save prediction results to SQL tables. Lightweight HTML test pages display the output, evaluation metrics, request time, and current MLOps lifecycle status; they are a development bench, not the final Power BI pages.

## Local setup

1. Use the project-local `.venv` with `uv`; install the locked service and notebook dependencies with `uv sync --locked --group notebook`.
2. Install Microsoft ODBC Driver 18 for SQL Server. By default, the service reads from Azure SQL using the read-only identity in the ignored local `.env`; never commit or share that file. To refresh selected summaries from the local SQL Server, add `-local` to `refresh_model_summaries`. The local connection defaults to `localhost` / `DW_RoadSafety` and uses Windows Authentication; override `LOCAL_SQL_HOST`, `LOCAL_SQL_DATABASE`, `LOCAL_SQL_DRIVER`, or `LOCAL_SQL_TIMEOUT` as needed.
3. `AZURE_SQL_AUTH_MODE` supports `SqlPassword`, `ActiveDirectoryIntegrated`, `ActiveDirectoryMsi`, and `ActiveDirectoryServicePrincipal`. For SQL password auth, fill in `AZURE_SQL_USERNAME` and `AZURE_SQL_PASSWORD`; for a service principal, use its client ID and secret in those same fields. `ActiveDirectoryDefault` is not an ODBC Driver authentication mode.
4. BO1's K-Modes pickle is exported from its notebook. Train/export BO2–BO5 from the configured Azure DW with `uv run --project . --no-sync python -m models.train_artifacts --bos 2 3 4 5`. BO3 training produces both the Extra Trees holdout artifact and a SARIMA artifact trained with a final-12-month holdout, then refitted on all available monthly data. Training uses read-only warehouse queries and writes pickle files under `models/artifacts/`. The current artifacts are checked into Git for deployment; `.gitignore` prevents newly generated, untracked artifacts from being added accidentally.
5. Apply Django's local SQLite migrations with `uv run --project . --no-sync python manage.py migrate`. This database stores Django's internal migration state only; the road-safety data remains in the configured Azure or local SQL Server.
6. Start the service with `uv run --project . --no-sync python manage.py runserver 127.0.0.1:8000`.

BO2 assigns current KSI points to the nearest fitted DBSCAN core point within `eps`; this is a documented inference extension, not a full DBSCAN refit. BO3's Extra Trees endpoint evaluates the saved model on the 2024 one-step holdout using observed prior-month features; the SARIMA endpoint instead forecasts the next 12 months from its saved fitted models. BO4 assigns current vehicle rows with the saved nearest-neighbor extension because Ward CAH has no native `predict`. BO5 reports page-level performance on the 2024 holdout; the notebook's reference metrics used a balanced sample, while page metrics reflect the selected DW rows. Power Query imports for the existing routes are defined in the PBIP model; a complete Power BI Desktop refresh has not yet been verified.

The planned MLOps flow is separate from Power BI refresh: detect a new monthly DW load, train a versioned candidate, run data/schema and model-quality checks, then notify the owner with the metrics and a suggested review checklist. Promotion/redeployment should wait for human approval and retain the previous artifact for rollback. No automatic retraining notification or promotion job is implemented yet. Each BO test page also has a separate **Refresh model output for Power BI** action: it rescans the configured DW range, scores the data, and atomically replaces that BO's compact summary cache only after a complete success. The page action uses Azure SQL; use `refresh_model_summaries -local --bos 1 2 3 4 5` to refresh all caches from the local SQL Server. This is an explicit full-data operation and can take time; the ordinary **Run model test** continues to score only the selected page.

For scheduled/deployed refreshes, run `uv run manage.py refresh_model_summaries` from the service project to refresh all five summaries, or pass `--bos 2 5` to select models. Add `-local` (or `--local`) to use the local SQL Server for all selected models; without it, they use Azure SQL. BO1/BO2/BO4 use the default year range 2020 through the current year; override it with `--from-year` and `--to-year`. This management command works with `DJANGO_DEBUG=0`, unlike the local-only test pages.

`GET /healthz` checks that Django is responding. Start the service and open `/test/` (also `/test` or `/`) for the model-operations overview. It shows local artifact/version readiness, implementation limits, and links to each BO page. Use `/test/1/` through `/test/5/` for detailed test pages; BO3 also has `/test/3/sarima/` for the SARIMA artifact, validation metrics, and forecast output. Every MLOps page and run/refresh action requires the signed-in Django account `report_reader`; in local debug mode, requests must also come from loopback. The pages use server-side DW credentials without sending them to the browser. They show model output, model-specific metrics, round-trip and server processing time, plus data checks, training provenance, tracking gaps, artifact/version compatibility, deployment status, monitoring, drift, and manual retraining status. The sidebar has navigation, current system state, section links, and direct run options. The MLOps snapshot inspects the existing artifact and does not train; `/api/v1/` JSON endpoints remain separately protected by Basic authentication.

| BO | JSON endpoint | Evaluation |
| --- | --- | --- |
| BO1 | `GET /api/v1/bo1/scenarios/?page=1&page_size=100&from_year=2020&to_year=2024` | K-Modes scenarios and page distribution |
| BO2 | `GET /api/v1/bo2/hotspots/?page=1&page_size=100&from_year=2020&to_year=2024` | DBSCAN core-point assignments, clusters, and noise fraction |
| BO3 | `GET /api/v1/bo3/forecast-performance/` | 2024 monthly one-step predictions vs. actuals; RMSE/MAE and rolling baseline |
| BO3 | `GET /api/v1/bo3/sarima-forecast/` | Training history, 12-month SARIMA forecast, 95% intervals, and 12-month holdout backtest |
| BO4 | `GET /api/v1/bo4/clusters/?page=1&page_size=100&from_year=2020&to_year=2024` | Ward cluster assignments and page distribution |
| BO5 | `GET /api/v1/bo5/attendance-performance/?page=1&page_size=100` | 2024 actual vs. predicted attendance and page metrics |

Paged endpoints return `next_page`; continue until it is `null`. Use `page_size` no greater than `BLACKBERRY_MAX_PAGE_SIZE`. The endpoints require no credentials only in local debug mode when API credentials are unset; otherwise configure Basic credentials in environment variables and terminate TLS at the deployment host.

The five `/summary/` endpoints return chart-grain aggregates from a server-side cache rather than collision-level rows. The page action refreshes one BO's cache by reading/scoring all rows needed by that BO; it leaves the previous summary available if the refresh fails. The summary endpoint responds with `503` until its cache is populated. BO1/BO2/BO4 cache entries are keyed by year range; BO3/BO5 are keyed by their fixed holdout. Row-level endpoints above remain available for diagnostics.

`GET /api/v1/model-insights/metadata/?from_year=2020&to_year=2026` returns the five cached model titles and generated descriptions, artifact-backed notebook scores and training details, row counts, and refresh timestamps without chart-grain result rows. It returns `503` if any required model summary is missing.

## Power BI

The PBIP model uses `BlackberryApiBaseUrl` (local default `http://127.0.0.1:8000`) and imports the five BO outputs at semantic-model refresh:

| BO | Imported table | Existing report model retained |
| --- | --- | --- |
| BO1 | `ML_BO1_KModes_Scored` | K-Modes and existing council archetype outputs |
| BO2 | `ML_BO2_DBSCAN_Scored` | Existing hotspot tables and council risk score |
| BO3 | `ML_BO3_ExtraTrees_Holdout` | API-backed SARIMA forecast in `BO3_SARIMA_Forecast` |
| BO4 | `ML_BO4_Ward_Clusters` | Existing Apriori association rules |
| BO5 | `ML_BO5_XGBoost_Holdout` | Existing descriptive attendance pages |
| All | `ML_Model_Metadata` | API-generated model-page titles and descriptions |

These imported tables use the compact cached summary endpoints (not the row-level paged endpoints above), reducing the imported BO tables to chart-level groups. First use the corresponding BO page's **Refresh model output for Power BI** action. Then refresh the semantic model while the service is running. Choose **Anonymous** only for local debug. For a deployed HTTPS endpoint, update the Power Query parameter and configure **Basic** credentials in Power BI's data-source settings; credentials are not embedded in the report.

The PBIP model's `BO3_SARIMA_Forecast` partition calls the SARIMA API; SQL `dbo.Forecast_Monthly` is no longer required. The imported score table updates at semantic-model refresh, not on every slicer interaction. The SARIMA artifact must be retrained with `uv run --project . --no-sync python -m models.train_artifacts --bos 3` after new monthly data is loaded. A local endpoint is reachable only from Power BI Desktop on the same machine; Power BI Service needs a deployed, reachable HTTPS endpoint and suitable network/auth configuration. For production, deploy the WSGI app with environment-based settings, Python/ODBC versions matching the model artifact, and read-only Azure SQL identity. Do not set the DW source to Public to work around privacy checks.

## Deployment configuration

The app exposes WSGI/ASGI entry points at `blackberry_server.wsgi:application` and `blackberry_server.asgi:application`. Deploy with the Docker runtime (including on Render) for Azure SQL access: the Dockerfile installs ODBC Driver 18 and its GSSAPI dependency, then verifies the driver library and shared dependencies during the build. It also uses Gunicorn and serves collected static files with WhiteNoise. Set `DJANGO_DEBUG=0`, a unique `DJANGO_SECRET_KEY`, restrictive `DJANGO_ALLOWED_HOSTS`, API Basic credentials, Azure SQL identity/credentials, and the model-path settings in the host environment. On Render, Django also allows the exact hostname from Render's `RENDER_EXTERNAL_HOSTNAME`. Set `DATABASE_URL` to a persistent PostgreSQL database for hosted Django accounts and sessions; for Neon, use its pooled connection URL at runtime. Django checks reused connections, retires them after five minutes, and disables server-side cursors for pooler compatibility. Run migrations using Neon’s direct (unpooled) URL. Without `DATABASE_URL`, the app continues to use local SQLite. Install the exact `kmodes`, scikit-learn, statsmodels, NumPy, pandas, and Python versions recorded in the artifacts. The service validates these versions and fails clearly when they differ.

The file-based cache at `.blackberry-cache` stores compact BO summaries used by Power BI. It does not contain model artifacts or credentials. If the cache is lost, the summary endpoints remain unavailable until their summaries are refreshed. Use a persistent writable volume for a single-host deployment, or set `BLACKBERRY_CACHE_BACKEND` and `BLACKBERRY_CACHE_LOCATION` to a shared cache backend when using multiple workers/instances. The cache schema version is part of each key, so deploys that change summary shape do not reuse incompatible entries.

### Local container and memory check

Build the image from the project directory with `docker build -t blackberry-server:local .`. Run it with a 512 MiB cap using `docker run --rm --name blackberry-memory-test --memory=512m --memory-swap=512m -e DJANGO_DEBUG=1 -p 127.0.0.1:8001:8000 blackberry-server:local`. Then load `/test/` and `/test/3/sarima/` from inside the container (loopback is required while `DJANGO_DEBUG=1`) with `docker exec blackberry-memory-test python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/test/').read()"` and the matching SARIMA URL. Check peak memory in the container's `/sys/fs/cgroup/memory.peak`, verify it did not OOM, and leave clear headroom below the 512 MiB cap before considering a 512 MiB host.

## Power BI web app

The Django viewer is available under `/powerbi/`. Create viewers in Django admin under Users. Choose each viewer's BO pages with a `Power BI user visibility` record.

The Django viewer uses Power BI secure embed. No Entra app, client secret or capacity is needed.

1. Open `POWER-BI\DjangoEmbed\RoadSafety_Embed.pbip` in Power BI Desktop and
   confirm that it connects to the shared semantic model.
2. Publish it as a **separate report** in Power BI Service; do not overwrite
   the teacher-facing `RoadSafety_Integration` report.
3. In the published embed report, choose File > Embed report > Website or
   portal. Set `POWERBI_EMBED_URL=<link>` in `.env` to that report's secure
   embed link.
4. Restart Django and open `/powerbi/`.

Django renders a user-specific sidebar with only the assigned BOs. It shows
page links for the selected BO; choosing another BO switches to its pages
without expanding every section or scrolling through all report pages. The
separate embed report has no custom Power BI sidebar, so Django no longer crops
or masks the iframe. The 1480×720 viewer scales proportionally to fit the
window without cropping or page scrolling; browser-level zoom remains
available. This is UI-only filtering, not report-level security or RLS; users
with Power BI report access
may still reach other report content outside this app. Viewers also sign in to
Power BI, and the embed report must be shared with them there.

The sidebar lists BOs as modules and shows only the active BO's page list.
The selected BO opens on its first report page. Sign in to Power BI in that page,
then select the sidebar button to preload the authorized pages one at a time.
A branded loading overlay covers the report while the frames load; afterward,
page navigation reuses them without reloading Django or Power BI. Preloading
increases initial loading time, memory, and network use.
