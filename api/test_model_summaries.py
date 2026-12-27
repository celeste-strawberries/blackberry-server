from unittest.mock import patch

from django.test import SimpleTestCase, override_settings

from api.model_summaries import _refresh_bo5_summary, _refresh_paged_summary, summary_cache_key


class ModelSummaryTests(SimpleTestCase):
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
        summary = _refresh_paged_summary(1, 2020, 2024, progress.append)

        self.assertEqual((summary["source_rows"], summary["scored_rows"], summary["unscored_rows"]), (5, 4, 1))
        self.assertEqual(summary["performance"]["scenario_counts"], {"Scenario A": 4, "Scenario B": 1})
        self.assertEqual(len(summary["results"]), 2)
        self.assertEqual(summary["results"][0]["collision_count"], 4)
        self.assertEqual([call.args[0] for call in score_page.call_args_list], [1, 2])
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

        summary = _refresh_bo5_summary()

        self.assertEqual(summary["source_rows"], 5)
        self.assertEqual(summary["results"][0]["holdout_count"], 5)
        self.assertEqual(summary["performance"]["accuracy"], 0.6)
        self.assertAlmostEqual(summary["performance"]["precision_not_attended"], 2 / 3)
        self.assertAlmostEqual(summary["performance"]["recall_not_attended"], 2 / 3)
        self.assertAlmostEqual(summary["performance"]["f1_not_attended"], 2 / 3)

    def test_year_filtered_cache_keys_do_not_collide(self):
        self.assertNotEqual(
            summary_cache_key(2, 2020, 2024),
            summary_cache_key(2, 2020, 2025),
        )
        self.assertEqual(summary_cache_key(5), summary_cache_key(5))
