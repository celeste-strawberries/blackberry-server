from django.test import SimpleTestCase
from django.urls import reverse


class PowerBIDashboardEntryTests(SimpleTestCase):
    def test_unconfigured_dashboard_returns_a_clear_unavailable_page(self):
        response = self.client.get(reverse("powerbi:dashboard"))

        self.assertEqual(response.status_code, 503)
        self.assertContains(
            response,
            "The Power BI report has not been configured yet.",
            status_code=503,
        )
