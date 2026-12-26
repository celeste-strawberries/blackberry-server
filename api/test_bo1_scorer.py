from unittest.mock import patch

import numpy as np
import pandas as pd
from django.test import SimpleTestCase

from models import score_bo1_kmodes as scorer


class FixedModel:
    def predict(self, features):
        return np.array([0, 1])


class Bo1ScorerTests(SimpleTestCase):
    @patch.object(
        scorer,
        "_load_artifact",
        return_value={
            "model": FixedModel(),
            "scenario_labels": {
                0: "Evening-Peak Wet-Road Urban",
                1: "Weekday Daytime Dry-Road",
            },
        },
    )
    def test_maps_notebook_categories_and_excludes_incomplete_rows(self, _load_artifact):
        dataset = pd.DataFrame(
            [
                ["c1", 10, 20, 30, 40, 12, 5, 17, 4, 2, 2, 1, 2],
                ["c2", 11, 21, 31, 41, 5, 2, 12, 1, 1, 1, 2, 3],
                ["c3", 12, 22, 32, 42, 6, 3, 8, 1, 9, 1, 1, 1],
            ],
            columns=[
                "collision_index",
                "time_key",
                "location_key",
                "conditions_key",
                "severity_key",
                "month",
                "day_of_week",
                "hour",
                "light_conditions",
                "weather_conditions",
                "road_surface_conditions",
                "urban_or_rural_area",
                "severity_code",
            ],
        )

        result = scorer.score_bo1_kmodes(dataset, "unused.pkl")

        self.assertEqual(len(result), 2)
        self.assertEqual(result["time_band"].tolist(), ["3. Evening Peak (16-18)", "2. Daytime (10-15)"])
        self.assertEqual(result["season"].tolist(), ["Winter", "Spring"])
        self.assertEqual(result["scenario_name"].tolist(), [
            "Evening-Peak Wet-Road Urban",
            "Weekday Daytime Dry-Road",
        ])

    @patch.object(
        scorer,
        "_load_artifact",
        return_value={"model": FixedModel(), "scenario_labels": {}},
    )
    def test_page_with_only_incomplete_features_returns_an_empty_schema(self, _load_artifact):
        dataset = pd.DataFrame(
            [["c1", 10, 20, 30, 40, 12, 5, 17, 4, 9, 2, 1, 2]],
            columns=[
                "collision_index",
                "time_key",
                "location_key",
                "conditions_key",
                "severity_key",
                "month",
                "day_of_week",
                "hour",
                "light_conditions",
                "weather_conditions",
                "road_surface_conditions",
                "urban_or_rural_area",
                "severity_code",
            ],
        )

        result = scorer.score_bo1_kmodes(dataset, "unused.pkl")

        self.assertTrue(result.empty)
        self.assertIn("scenario_name", result.columns)
