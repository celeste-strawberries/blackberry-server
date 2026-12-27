from unittest.mock import patch

from django.test import SimpleTestCase, override_settings

from api.model_summaries import (
    _refresh_bo5_summary,
    _refresh_paged_summary,
    build_model_insight_metadata,
    summary_cache_key,
)


class ModelSummaryTests(SimpleTestCase):
    def test_model_insight_metadata_is_generated_from_each_summary(self):
        performance_by_bo = {
            1: {"cluster_count": 4},
            2: {"clusters": 3, "noise_rows": 20, "noise_fraction": 0.2},
            3: {
                "rmse": 12.3,
                "rolling_mean_baseline_rmse": 15.6,
            },
            4: {"clusters": 4, "training_silhouette_sample": 0.456},
            5: {
                "holdout_year": 2025,
                "accuracy": 0.8,
                "precision_not_attended": 0.7,
                "recall_not_attended": 0.6,
                "f1_not_attended": 0.65,
            },
        }
        artifact_metrics_by_bo = {
            1: {"silhouette_hamming": 0.456},
            2: {"noise_fraction": 0.2},
            3: {"holdout_rmse": 12.3},
            4: {"silhouette_sample": 0.456},
            5: {"holdout_auc": 0.8},
        }

        metadata = []
        for business_object, performance in performance_by_bo.items():
            summary = {
                "business_object": business_object,
                "algorithm": f"Algorithm {business_object}",
                "source_rows": 100,
                "scored_rows": 90,
                "unscored_rows": 10,
                "performance": performance,
                "cache": {"updated_at": "2026-12-27T00:00:00+00:00"},
            }
            if business_object == 3:
                summary["results"] = [{"month": "2025-01"}]
            mlops_snapshot = {
                "training": {
                    "model": f"Notebook Model {business_object}",
                    "method": "Notebook export",
                    "training_source": "Test source",
                    "training_years": "2020-2024",
                    "trained_at_utc": "2026-12-26T00:00:00+00:00",
                    "parameters": {"k": 3},
                },
                "tracking": {
                    "artifact_metrics": artifact_metrics_by_bo[business_object]
                },
            }
            metadata.append(build_model_insight_metadata(summary, mlops_snapshot))

        self.assertEqual([item["business_object"] for item in metadata], [1, 2, 3, 4, 5])
        self.assertEqual(metadata[0]["page_title"], "BO1 · Algorithm 1")
        self.assertIn("4 K-Modes scenarios", metadata[0]["description"])
        self.assertIn("20 (20.0%)", metadata[1]["description"])
        self.assertIn("2025", metadata[2]["description"])
        self.assertIn("0.456", metadata[3]["description"])
        self.assertIn("F1 65.0%", metadata[4]["description"])
        self.assertIn("Hamming silhouette: 0.456", metadata[0]["notebook_score_text"])
        self.assertIn("diagnostic", metadata[1]["notebook_score_text"])
        self.assertIn("Parameters: k=3", metadata[4]["training_details"])
        self.assertTrue(
            all(
                item["cache_updated_at"] == "2026-12-27T00:00:00+00:00"
                for item in metadata
            )
        )

    @override_settings(MAX_PAGE_SIZE=1000)
    @patch("api.model_summaries.score_bo1_page")
    def test_bo1_summary_merges_counts_across_all_scored_pages(self, score_page):
        score_page.side_effect = [
            {
                "source_rows": 3,
                "scored_rows": 2,
                "unscored_rows": 1,
                "next_page": 2,
                "performance": {},
                "results": [
                    {
                        "time_key": 10,
                        "kmodes_cluster": 0,
                        "scenario_name": "Scenario A",
                        "collision_count": 2,
                    }
                ],
            },
            {
                "source_rows": 2,
                "scored_rows": 2,
                "unscored_rows": 0,
                "next_page": None,
                "performance": {},
                "results": [
                    {
                        "time_key": 10,
                        "kmodes_cluster": 0,
                        "scenario_name": "Scenario A",
                        "collision_count": 2,
                    },
                    {
                        "time_key": 20,
                        "kmodes_cluster": 1,
                        "scenario_name": "Scenario B",
                        "collision_count": 1,
                    },
                ],
            },
        ]

        progress = []
        summary = _refresh_paged_summary(
            1, 2020, 2024, progress.append, sql_source="local"
        )

        self.assertEqual((summary["source_rows"], summary["scored_rows"], summary["unscored_rows"]), (5, 4, 1))
        self.assertEqual(summary["performance"]["scenario_counts"], {"Scenario A": 4, "Scenario B": 1})
        self.assertEqual(len(summary["results"]), 2)
        self.assertEqual(summary["results"][0]["collision_count"], 4)
        self.assertEqual(
            [call.kwargs["source"] for call in score_page.call_args_list],
            ["local", "local"],
        )
        self.assertEqual(len(progress), 2)
        self.assertIn("5 source rows total", progress[1])

    @override_settings(MAX_PAGE_SIZE=1000)
    @patch("api.model_summaries.score_bo5_holdout_page")
    def test_bo5_summary_merges_force_counts_and_recomputes_weighted_metrics(self, score_page):
        score_page.side_effect = [
            {
                "source_rows": 3,
                "scored_rows": 3,
                "next_page": 2,
                "results": [
                    {
                        "police_force": "A",
                        "actual_not_attended": 2,
                        "predicted_not_attended": 1,
                        "holdout_count": 3,
                        "correct_count": 2,
                        "true_positive_count": 1,
                    }
                ],
            },
            {
                "source_rows": 2,
                "scored_rows": 2,
                "next_page": None,
                "results": [
                    {
                        "police_force": "A",
                        "actual_not_attended": 1,
                        "predicted_not_attended": 2,
                        "holdout_count": 2,
                        "correct_count": 1,
                        "true_positive_count": 1,
                    }
                ],
            },
        ]

        summary = _refresh_bo5_summary(sql_source="local")

        self.assertEqual(summary["source_rows"], 5)
        self.assertEqual(summary["results"][0]["holdout_count"], 5)
        self.assertEqual(summary["performance"]["accuracy"], 0.6)
        self.assertAlmostEqual(summary["performance"]["precision_not_attended"], 2 / 3)
        self.assertAlmostEqual(summary["performance"]["recall_not_attended"], 2 / 3)
        self.assertAlmostEqual(summary["performance"]["f1_not_attended"], 2 / 3)
        self.assertEqual(score_page.call_args.kwargs["source"], "local")

    def test_year_filtered_cache_keys_do_not_collide(self):
        self.assertNotEqual(
            summary_cache_key(2, 2020, 2024),
            summary_cache_key(2, 2020, 2025),
        )
        self.assertEqual(summary_cache_key(5), summary_cache_key(5))
