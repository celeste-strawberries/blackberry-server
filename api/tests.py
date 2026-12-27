from io import StringIO
from unittest.mock import patch

import pyodbc
from django.contrib.auth import get_user_model
from django.core.management import call_command
from django.test import SimpleTestCase, TestCase, override_settings

from api.bo1 import _connection_string, _query_rows
from api.mlops import build_mlops_snapshot


class AzureConnectionStringTests(SimpleTestCase):
    @override_settings(
        AZURE_SQL_HOST="dw-project-bg.database.windows.net",
        AZURE_SQL_DATABASE="DW_RoadSafety",
        AZURE_SQL_DRIVER="ODBC Driver 18 for SQL Server",
        AZURE_SQL_AUTH_MODE="ActiveDirectoryIntegrated",
    )
    def test_integrated_auth_uses_a_supported_odbc_mode(self):
        connection_string = _connection_string("azure")

        self.assertIn("Authentication=ActiveDirectoryIntegrated", connection_string)
        self.assertNotIn("ActiveDirectoryDefault", connection_string)

    @override_settings(
        AZURE_SQL_AUTH_MODE="SqlPassword",
        AZURE_SQL_USERNAME="",
        AZURE_SQL_PASSWORD="",
    )
    def test_sql_password_auth_requires_credentials(self):
        with self.assertRaisesRegex(RuntimeError, "requires AZURE_SQL_USERNAME"):
            _connection_string("azure")


class LocalConnectionStringTests(SimpleTestCase):
    @override_settings(
        LOCAL_SQL_HOST="localhost",
        LOCAL_SQL_DATABASE="DW_RoadSafety",
        LOCAL_SQL_DRIVER="ODBC Driver 18 for SQL Server",
        LOCAL_SQL_TIMEOUT=12,
    )
    def test_local_connection_uses_windows_auth_and_trusts_local_server_certificate(self):
        connection_string = _connection_string("local")

        self.assertIn("SERVER={localhost}", connection_string)
        self.assertIn("DATABASE={DW_RoadSafety}", connection_string)
        self.assertIn("Trusted_Connection=yes", connection_string)
        self.assertIn("TrustServerCertificate=yes", connection_string)
        self.assertNotIn("UID=", connection_string)
        self.assertNotIn("PWD=", connection_string)
        self.assertIn("Connection Timeout=12", connection_string)

    def test_unsupported_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported BO1 SQL source"):
            _connection_string("unknown")

    @override_settings(
        LOCAL_SQL_HOST="localhost",
        LOCAL_SQL_DATABASE="DW_RoadSafety",
        LOCAL_SQL_DRIVER="ODBC Driver 18 for SQL Server",
        LOCAL_SQL_TIMEOUT=12,
    )
    @patch("api.bo1.pyodbc.connect")
    def test_bo1_query_uses_the_selected_local_source(self, connect):
        connection = connect.return_value
        connection.cursor.return_value.description = [("collision_index",)]
        connection.cursor.return_value.fetchall.return_value = []

        _query_rows(page=1, page_size=10, from_year=2020, to_year=2024, source="local")

        connect.assert_called_once_with(_connection_string("local"), timeout=12)


class RefreshModelSummariesCommandTests(SimpleTestCase):
    @patch("api.management.commands.refresh_model_summaries.refresh_model_summary")
    def test_local_option_uses_local_source_for_bo1(self, refresh_summary):
        refresh_summary.return_value = {"scored_rows": 1, "results": [{}]}

        call_command(
            "refresh_model_summaries",
            "-local",
            "--bos",
            "1",
            "2",
            "3",
            "4",
            "5",
            stdout=StringIO(),
        )

        self.assertEqual(refresh_summary.call_count, 5)
        self.assertEqual(
            [call.kwargs["sql_source"] for call in refresh_summary.call_args_list],
            ["local"] * 5,
        )

    @patch("api.management.commands.refresh_model_summaries.refresh_model_summary")
    def test_default_source_remains_azure_for_bo1(self, refresh_summary):
        refresh_summary.return_value = {"scored_rows": 1, "results": [{}]}

        call_command("refresh_model_summaries", "--bos", "1", stdout=StringIO())

        self.assertEqual(refresh_summary.call_args.kwargs["sql_source"], "azure")


class ModelArtifactCompatibilityTests(SimpleTestCase):
    def test_all_saved_artifacts_match_the_runtime(self):
        artifacts = (
            (1, None),
            (2, None),
            (3, None),
            (3, "BO3_SARIMA_MODEL_PATH"),
            (4, None),
            (5, None),
        )
        for business_object, artifact_setting in artifacts:
            with self.subTest(business_object=business_object, artifact_setting=artifact_setting):
                snapshot = build_mlops_snapshot(
                    business_object, {}, 0.0, artifact_setting=artifact_setting
                )
                self.assertEqual(
                    snapshot["packaging"]["runtime_compatibility"],
                    "Match",
                )


class ApiEndpointTests(TestCase):
    def _force_login_report_reader(self):
        user = get_user_model().objects.create_user(username="report_reader")
        self.client.force_login(user)

    def test_homepage_redirects_to_powerbi_dashboard(self):
        response = self.client.get("/")

        self.assertRedirects(
            response,
            "/powerbi/",
            fetch_redirect_response=False,
        )

    @override_settings(DEBUG=True, API_USERNAME="", API_PASSWORD="")
    def test_health_endpoint_is_live(self):
        response = self.client.get("/healthz")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    @override_settings(DEBUG=True, API_USERNAME="", API_PASSWORD="")
    def test_invalid_page_is_rejected_before_database_access(self):
        response = self.client.get("/api/v1/bo1/scenarios/?page=0")

        self.assertEqual(response.status_code, 400)
        self.assertIn("page must be between", response.json()["detail"])

    @override_settings(DEBUG=True, API_USERNAME="", API_PASSWORD="")
    @patch("api.views.score_bo1_page", side_effect=pyodbc.Error("DW unavailable"))
    def test_database_failure_is_returned_as_service_unavailable(self, _score_page):
        response = self.client.get("/api/v1/bo1/scenarios/")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"], "Warehouse SQL query failed.")

    @override_settings(DEBUG=True, API_USERNAME="", API_PASSWORD="")
    def test_each_model_test_page_renders(self):
        self._force_login_report_reader()
        for business_object in range(1, 6):
            with self.subTest(business_object=business_object):
                response = self.client.get(f"/test/{business_object}/")

                self.assertEqual(response.status_code, 200)
                self.assertContains(response, "blackberry-logo.png")
                self.assertContains(response, "<svg")
                self.assertContains(response, "Current system state")
                self.assertContains(response, "Run test")
                self.assertContains(response, "Run model test")
                self.assertContains(response, "Response time")
                self.assertContains(response, "elapsed")
                self.assertContains(response, "MLOps lifecycle")
                self.assertContains(response, "blackberry-logo.png")
                self.assertContains(response, "drift")
                self.assertContains(response, "Credentials stay server-side")
                self.assertContains(response, "/test/run/")
                self.assertNotContains(response, 'id="api-password"')

    @override_settings(DEBUG=True, API_USERNAME="", API_PASSWORD="")
    @patch("api.views.build_mlops_snapshot")
    def test_test_overview_routes_show_model_options_and_readiness(self, build_snapshot):
        self._force_login_report_reader()

        def snapshot_for_model(_business_object, _result, _duration, **kwargs):
            artifact_name = (
                "bo3_sarima.pkl"
                if kwargs.get("artifact_setting") == "BO3_SARIMA_MODEL_PATH"
                else "test.pkl"
            )
            return {
                "training": {"model": "Test model"},
                "packaging": {
                    "runtime_compatibility": "Match",
                    "status": "Artifact present",
                    "file": artifact_name,
                },
            }

        build_snapshot.side_effect = snapshot_for_model

        response = self.client.get("/test")

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Road safety model test bench")
        self.assertContains(response, "6 / 6")
        self.assertContains(response, "Present and runtime-matched")
        self.assertContains(response, "BO3 · SARIMA forecast")
        self.assertContains(response, "bo3_sarima.pkl")
        self.assertContains(response, "/test/3/sarima/")
        self.assertContains(response, "/test/3/sarima/?run=1")
        self.assertContains(response, "Current system state")
        self.assertContains(response, "MLOps lifecycle")
        self.assertContains(response, "/test/5/?run=1")
        overview_table = response.content.decode().split("<tbody>", 1)[1].split(
            "</tbody>", 1
        )[0]
        self.assertLess(
            overview_table.index("BO3 · KSI forecast"),
            overview_table.index("BO3 · SARIMA forecast"),
        )
        self.assertLess(
            overview_table.index("BO3 · SARIMA forecast"),
            overview_table.index("BO4 · Vehicle profiles"),
        )
        build_snapshot.assert_called()
        self.assertEqual(build_snapshot.call_count, 6)
        build_snapshot.assert_any_call(
            3, {}, 0.0, artifact_setting="BO3_SARIMA_MODEL_PATH"
        )
        self.assertEqual(self.client.get("/").status_code, 302)

    @override_settings(DEBUG=True, API_USERNAME="", API_PASSWORD="")
    @patch("api.views.build_mlops_snapshot")
    def test_sarima_details_page_uses_the_shared_model_test_layout(self, build_snapshot):
        self._force_login_report_reader()
        build_snapshot.return_value = {
            "training": {"model": "BO3 SARIMA monthly forecast"},
            "deployment": {},
            "packaging": {"file": "bo3_sarima.pkl"},
        }

        response = self.client.get("/test/3/sarima/")

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Generate a SARIMA forecast")
        self.assertContains(response, "BO3 SARIMA monthly forecast")
        self.assertContains(response, "bo3_sarima.pkl")
        self.assertContains(response, "/test/run/3/sarima/")
        self.assertNotContains(response, 'id="cache-button"')
        self.assertNotContains(response, 'id="from-year"')
        build_snapshot.assert_called_once()
        self.assertEqual(
            build_snapshot.call_args.kwargs["artifact_setting"],
            "BO3_SARIMA_MODEL_PATH",
        )

    @override_settings(DEBUG=True, API_USERNAME="", API_PASSWORD="")
    @patch("api.views.build_mlops_snapshot", return_value={"monitoring": {}})
    @patch(
        "api.views.forecast_bo3_sarima",
        return_value={
            "algorithm": "Seasonal ARIMA",
            "source_rows": 6,
            "scored_rows": 24,
            "unscored_rows": 0,
            "results": [],
        },
    )
    def test_sarima_details_page_can_run_the_forecast(
        self, forecast, build_snapshot
    ):
        self._force_login_report_reader()
        response = self.client.get("/test/run/3/sarima/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["algorithm"], "Seasonal ARIMA")
        self.assertIn("mlops", response.json())
        forecast.assert_called_once_with()
        self.assertEqual(
            build_snapshot.call_args.kwargs["artifact_setting"],
            "BO3_SARIMA_MODEL_PATH",
        )

    @override_settings(DEBUG=False)
    def test_sarima_details_page_requires_login_outside_debug_mode(self):
        response = self.client.get("/test/3/sarima/")

        self.assertEqual(response.status_code, 302)
        self.assertTrue(response["Location"].startswith("/powerbi/login/"))

    @override_settings(DEBUG=False, API_USERNAME="model-user", API_PASSWORD="model-password")
    @patch(
        "api.views.refresh_model_summary",
        return_value={"algorithm": "DBSCAN", "results": []},
    )
    @patch(
        "api.views.forecast_bo3_sarima",
        return_value={"algorithm": "Seasonal ARIMA", "results": []},
    )
    @patch(
        "api.views.score_bo3_holdout",
        return_value={"algorithm": "Extra Trees", "results": []},
    )
    @patch(
        "api.views.build_mlops_snapshot",
        return_value={
            "training": {"model": "Test model"},
            "packaging": {
                "runtime_compatibility": "Match",
                "status": "Artifact present",
                "file": "test.pkl",
            },
            "monitoring": {"status": "Basic", "server_processing_ms": 0},
            "deployment": {},
        },
    )
    def test_model_operations_are_restricted_to_report_reader(
        self, _build_snapshot, _score_holdout, _forecast_sarima, _refresh_summary
    ):
        routes = (
            ("GET", "/test/"),
            ("GET", "/test/1/"),
            ("GET", "/test/3/sarima/"),
            ("GET", "/test/run/3/"),
            ("GET", "/test/run/3/sarima/"),
            ("POST", "/test/cache/refresh/2/"),
        )
        for method, path in routes:
            with self.subTest(method=method, path=path):
                response = getattr(self.client, method.lower())(path)
                self.assertEqual(response.status_code, 302)
                self.assertTrue(response["Location"].startswith("/powerbi/login/"))

        user_model = get_user_model()
        regular_user = user_model.objects.create_user(username="viewer")
        self.client.force_login(regular_user)
        for method, path in routes:
            with self.subTest(method=method, path=path, user="not-report-reader"):
                response = getattr(self.client, method.lower())(path)
                self.assertEqual(response.status_code, 403)

        report_reader = user_model.objects.create_user(username="report_reader")
        self.client.force_login(report_reader)
        for method, path in routes:
            with self.subTest(method=method, path=path, user="report_reader"):
                response = getattr(self.client, method.lower())(path)
                self.assertEqual(response.status_code, 200)

    @override_settings(DEBUG=True)
    def test_debug_loopback_still_requires_report_reader_login(self):
        self.assertEqual(self.client.get("/test/").status_code, 302)

        viewer = get_user_model().objects.create_user(username="viewer")
        self.client.force_login(viewer)
        self.assertEqual(self.client.get("/test/").status_code, 403)

        report_reader = get_user_model().objects.create_user(username="report_reader")
        self.client.force_login(report_reader)
        self.assertEqual(self.client.get("/test/1/").status_code, 200)

    @override_settings(DEBUG=True, API_USERNAME="", API_PASSWORD="")
    @patch("api.views.build_mlops_snapshot")
    def test_overview_marks_missing_artifact_for_review(self, build_snapshot):
        self._force_login_report_reader()

        def snapshot_for_bo(business_object, _result, _duration, **_kwargs):
            if business_object == 2:
                raise FileNotFoundError("missing artifact")
            return {
                "training": {"model": "Test model"},
                "packaging": {
                    "runtime_compatibility": "Match",
                    "status": "Artifact present",
                    "file": "test.pkl",
                },
            }

        build_snapshot.side_effect = snapshot_for_bo
        response = self.client.get("/test/")

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Configured artifact is missing")
        self.assertContains(response, "Not checked")

    @override_settings(DEBUG=True, API_USERNAME="", API_PASSWORD="")
    @patch("api.views.score_bo2_page", return_value={"algorithm": "DBSCAN", "results": []})
    def test_bo2_endpoint_passes_page_and_year_filters(self, score_page):
        response = self.client.get(
            "/api/v1/bo2/hotspots/?page=2&page_size=50&from_year=2021&to_year=2024"
        )

        self.assertEqual(response.status_code, 200)
        score_page.assert_called_once_with(2, 50, 2021, 2024)

    @override_settings(DEBUG=True, API_USERNAME="", API_PASSWORD="")
    @patch(
        "api.views.score_bo3_holdout",
        return_value={"algorithm": "Extra Trees", "results": []},
    )
    def test_bo3_endpoint_returns_holdout_scorer_response(self, score_holdout):
        response = self.client.get("/api/v1/bo3/forecast-performance/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["algorithm"], "Extra Trees")
        self.assertNotIn("mlops", response.json())
        score_holdout.assert_called_once_with()

    @override_settings(DEBUG=True, API_USERNAME="", API_PASSWORD="")
    @patch("api.views.score_bo4_page", return_value={"algorithm": "Ward CAH", "results": []})
    def test_bo4_endpoint_passes_page_and_year_filters(self, score_page):
        response = self.client.get(
            "/api/v1/bo4/clusters/?page=1&page_size=25&from_year=2020&to_year=2023"
        )

        self.assertEqual(response.status_code, 200)
        score_page.assert_called_once_with(1, 25, 2020, 2023)

    @override_settings(DEBUG=True, API_USERNAME="", API_PASSWORD="")
    @patch(
        "api.views.score_bo5_holdout_page",
        return_value={"algorithm": "XGBoost", "results": []},
    )
    def test_bo5_endpoint_passes_page_settings(self, score_page):
        response = self.client.get("/api/v1/bo5/attendance-performance/?page=3&page_size=40")

        self.assertEqual(response.status_code, 200)
        score_page.assert_called_once_with(3, 40)

    @override_settings(DEBUG=True, API_USERNAME="", API_PASSWORD="")
    @patch("api.views.get_model_summary", return_value=None)
    def test_summary_endpoint_requires_a_populated_cache(self, _get_summary):
        response = self.client.get("/api/v1/bo2/hotspots/summary/")

        self.assertEqual(response.status_code, 503)
        self.assertIn("Refresh it from the model test page", response.json()["detail"])

    @override_settings(DEBUG=True, API_USERNAME="", API_PASSWORD="")
    @patch(
        "api.views.get_model_summary",
        return_value={"business_object": 1, "results": [{"scenario_name": "A", "collision_count": 4}]},
    )
    def test_summary_endpoint_returns_cached_chart_data(self, _get_summary):
        response = self.client.get("/api/v1/bo1/scenarios/summary/?from_year=2020&to_year=2024")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["results"][0]["collision_count"], 4)
        self.assertEqual(response["Cache-Control"], "no-store")

    @override_settings(DEBUG=True, API_USERNAME="", API_PASSWORD="")
    @patch("api.views.build_mlops_snapshot")
    @patch("api.views.get_model_summary")
    def test_model_insights_metadata_endpoint_returns_cached_model_descriptions(
        self, get_summary, build_snapshot
    ):
        summaries = []
        mlops_snapshots = []
        performance_by_bo = {
            1: {"cluster_count": 2},
            2: {"clusters": 2, "noise_rows": 1, "noise_fraction": 0.1},
            3: {
                "rmse": 12.0,
                "rolling_mean_baseline_rmse": 15.0,
            },
            4: {"clusters": 4, "training_silhouette_sample": 0.4},
            5: {
                "holdout_year": 2025,
                "accuracy": 0.8,
                "precision_not_attended": 0.7,
                "recall_not_attended": 0.6,
                "f1_not_attended": 0.65,
            },
        }
        for business_object, performance in performance_by_bo.items():
            summaries.append(
                {
                    "business_object": business_object,
                    "algorithm": f"Algorithm {business_object}",
                    "source_rows": 100,
                    "scored_rows": 90,
                    "unscored_rows": 10,
                    "performance": performance,
                    "results": (
                        [{"month": "2025-01"}]
                        if business_object == 3
                        else [{"private_chart_row": True}]
                    ),
                    "cache": {"updated_at": "2026-12-27T00:00:00+00:00"},
                }
            )
        get_summary.side_effect = summaries
        artifact_metrics_by_bo = {
            1: {"silhouette_hamming": 0.456},
            2: {"noise_fraction": 0.2},
            3: {"holdout_rmse": 12.0},
            4: {"silhouette_sample": 0.4},
            5: {"holdout_auc": 0.8},
        }
        for business_object, artifact_metrics in artifact_metrics_by_bo.items():
            mlops_snapshots.append(
                {
                    "training": {
                        "model": f"Notebook Model {business_object}",
                        "method": "Notebook export",
                        "training_source": "Test source",
                        "training_years": "2020-2024",
                        "trained_at_utc": "2026-12-26T00:00:00+00:00",
                        "parameters": {"k": 3},
                    },
                    "tracking": {"artifact_metrics": artifact_metrics},
                }
            )
        build_snapshot.side_effect = mlops_snapshots

        response = self.client.get(
            "/api/v1/model-insights/metadata/?from_year=2021&to_year=2025"
        )

        self.assertEqual(response.status_code, 200)
        results = response.json()["results"]
        self.assertEqual(len(results), 5)
        self.assertEqual([item["business_object"] for item in results], [1, 2, 3, 4, 5])
        self.assertNotIn("results", results[0])
        self.assertIn("2025", results[2]["description"])
        self.assertIn("Notebook holdout RMSE: 12.0", results[2]["notebook_score_text"])
        self.assertIn("Parameters: k=3", results[4]["training_details"])
        self.assertEqual(get_summary.call_args_list[0].args, (1, 2021, 2025))
        self.assertEqual(get_summary.call_args_list[2].args, (3,))
        self.assertEqual(build_snapshot.call_count, 5)
        self.assertEqual(response["Cache-Control"], "no-store")

    @override_settings(DEBUG=True, API_USERNAME="", API_PASSWORD="")
    @patch("api.views.get_model_summary", return_value=None)
    def test_model_insights_metadata_requires_all_summaries(self, _get_summary):
        response = self.client.get("/api/v1/model-insights/metadata/")

        self.assertEqual(response.status_code, 503)
        self.assertIn("BO1 model summary is not cached", response.json()["detail"])

    @override_settings(DEBUG=True)
    @patch("api.views.refresh_model_summary", return_value={"algorithm": "DBSCAN", "results": []})
    @patch(
        "api.views.build_mlops_snapshot",
        return_value={"monitoring": {"status": "Basic", "server_processing_ms": 0}},
    )
    def test_local_post_refreshes_bo_summary_and_includes_lifecycle(
        self, build_snapshot, refresh_summary
    ):
        self._force_login_report_reader()
        response = self.client.post(
            "/test/cache/refresh/2/?from_year=2020&to_year=2024"
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["mlops"]["monitoring"]["status"], "Basic")
        refresh_summary.assert_called_once_with(2, 2020, 2024)
        build_snapshot.assert_called_once_with(2, {"algorithm": "DBSCAN", "results": []}, 0.0)

    @override_settings(DEBUG=False, API_USERNAME="model-user", API_PASSWORD="model-password")
    def test_test_page_api_request_gets_json_auth_error_without_browser_challenge(self):
        response = self.client.get(
            "/api/v1/bo3/forecast-performance/",
            HTTP_X_REQUESTED_WITH="XMLHttpRequest",
            HTTP_ACCEPT="application/json",
        )

        self.assertEqual(response.status_code, 401)
        self.assertNotIn("WWW-Authenticate", response)

    @override_settings(DEBUG=True, API_USERNAME="model-user", API_PASSWORD="model-password")
    @patch(
        "api.views.score_bo3_holdout",
        return_value={"algorithm": "Extra Trees", "results": []},
    )
    @patch(
        "api.views.build_mlops_snapshot",
        return_value={"monitoring": {"status": "Basic", "server_processing_ms": 0}},
    )
    def test_local_test_runner_includes_mlops_for_report_reader(self, build_snapshot, score_holdout):
        self._force_login_report_reader()
        response = self.client.get("/test/run/3/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["algorithm"], "Extra Trees")
        self.assertEqual(response.json()["mlops"]["monitoring"]["status"], "Basic")
        self.assertGreaterEqual(response.json()["mlops"]["monitoring"]["server_processing_ms"], 0)
        score_holdout.assert_called_once_with()
        build_snapshot.assert_called_once_with(3, {"algorithm": "Extra Trees", "results": []}, 0.0)

    @override_settings(DEBUG=True, API_USERNAME="model-user", API_PASSWORD="model-password")
    @patch("api.views.score_bo3_holdout", side_effect=RuntimeError("DW aggregation failed"))
    def test_local_test_runner_shows_the_actual_scoring_error(self, _score_holdout):
        self._force_login_report_reader()
        response = self.client.get("/test/run/3/")

        self.assertEqual(response.status_code, 503)
        self.assertIn("DW aggregation failed", response.json()["detail"])

    @override_settings(DEBUG=False, API_USERNAME="model-user", API_PASSWORD="model-password")
    def test_local_test_runner_requires_login_outside_debug_mode(self):
        response = self.client.get("/test/run/3/")

        self.assertEqual(response.status_code, 302)

    @override_settings(DEBUG=False)
    def test_test_overview_requires_login_outside_debug_mode(self):
        self.assertEqual(self.client.get("/test/").status_code, 302)
