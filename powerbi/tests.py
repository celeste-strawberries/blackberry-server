from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse

from powerbi.embed import PowerBIConfigurationError, get_embed_url
from powerbi.models import PowerBIUserAccess


class PowerBIDashboardTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user(
            username="viewer",
            password="local-password",
        )
        PowerBIUserAccess.objects.create(user=self.user, bo1=True, bo3=True)
        self.client.force_login(self.user)

    def test_dashboard_redirects_to_first_assigned_business_object(self):
        response = self.client.get(reverse("powerbi:dashboard"))

        self.assertRedirects(
            response,
            reverse("powerbi:bo-dashboard", args=[1]),
            fetch_redirect_response=False,
        )

    @override_settings(POWERBI_EMBED_URL="https://app.powerbi.com/reportEmbed?reportId=abc&autoAuth=true")
    def test_sidebar_shows_allowed_business_objects_and_their_report_pages(self):
        response = self.client.get(reverse("powerbi:bo-dashboard", args=[1]))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "MODULES")
        self.assertContains(
            response,
            'id="current-pages-heading" class="nav-heading">BO1 PAGES</p>',
        )
        self.assertContains(response, 'class="module-link"')
        self.assertContains(response, "Overview &amp; headlines")
        self.assertContains(response, "Conditions")
        self.assertContains(response, "Model insights")
        self.assertContains(response, "BO3 - Anticipate risk")
        self.assertContains(response, "/powerbi/bo/3/page/d66c36003fd4631f8d08/")
        self.assertContains(response, 'data-report-page="bo1_overview"')
        self.assertContains(response, 'data-report-page="c9e43515c0a1256dcf75"')
        self.assertContains(response, 'data-embed-url="https://app.powerbi.com/reportEmbed?')
        self.assertContains(response, 'id="preload-controls"')
        self.assertContains(response, "Sign in to Power BI in the report.")
        self.assertContains(response, 'id="report-loading"')
        self.assertContains(response, "function preloadAllReportPages()")
        self.assertContains(response, "await new Promise((resolve) =>")
        self.assertContains(
            response,
            'preloadButton.addEventListener("click", startReportPreload);',
        )
        self.assertContains(response, "loadedReportPages.add(pageName);")
        self.assertContains(response, "frame.src = pageLink.dataset.embedUrl;")
        self.assertContains(
            response,
            'cachedFrame.dataset.inactive = String(cachedPage !== pageName);',
        )
        self.assertEqual(response.content.count(b"<iframe"), 1)
        self.assertNotContains(response, "BO2 - Dangerous regions")
        self.assertNotContains(response, 'data-report-page="bo2_model"')
        self.assertNotContains(response, "BO4 - Drivers &amp; vehicles")
        self.assertNotContains(response, "<header>")
        self.assertContains(response, 'class="sidebar-signout"')

    def test_user_cannot_open_an_unassigned_business_object(self):
        response = self.client.get(reverse("powerbi:bo-dashboard", args=[2]))

        self.assertEqual(response.status_code, 403)

    @override_settings(POWERBI_EMBED_URL="https://app.powerbi.com/reportEmbed?reportId=abc&autoAuth=true")
    def test_signed_in_user_can_open_a_business_object(self):
        response = self.client.get(reverse("powerbi:bo-dashboard", args=[1]))

        self.assertContains(response, "pageName=bo1_overview")
        self.assertContains(response, "BO1 - When &amp; who")
        self.assertContains(response, "BO3 - Anticipate risk")
        self.assertNotContains(response, "BO2 - Dangerous regions")
        self.assertContains(response, "width: 1280px;")
        self.assertContains(response, 'frame.style.left = "0px";')
        self.assertContains(response, 'frame.style.transform = "none";')
        self.assertContains(response, "const scale = Math.min(")
        self.assertContains(response, "reportViewport.style.transform = `scale(${scale})`;")
        self.assertContains(response, "djangoNavigation.style.transform = `scale(${scale})`;")
        self.assertIn("no-store", response["Cache-Control"])

    @override_settings(POWERBI_EMBED_URL="https://app.powerbi.com/reportEmbed?reportId=abc&autoAuth=true")
    def test_user_can_open_an_assigned_report_page(self):
        response = self.client.get(
            reverse(
                "powerbi:bo-page-dashboard",
                kwargs={"business_object": 3, "page_name": "c9e43515c0a1256dcf75"},
            )
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "pageName=c9e43515c0a1256dcf75")

    def test_user_cannot_open_a_page_from_another_business_object(self):
        response = self.client.get(
            reverse(
                "powerbi:bo-page-dashboard",
                kwargs={"business_object": 2, "page_name": "bo2_model"},
            )
        )

        self.assertEqual(response.status_code, 403)

    def test_anonymous_user_is_redirected_to_django_login(self):
        self.client.logout()

        response = self.client.get(reverse("powerbi:dashboard"))

        self.assertRedirects(
            response,
            f"{reverse('powerbi:login')}?next={reverse('powerbi:dashboard')}",
            fetch_redirect_response=False,
        )

    @override_settings(POWERBI_EMBED_URL="")
    def test_missing_embed_configuration_is_reported_as_unavailable(self):
        response = self.client.get(reverse("powerbi:bo-dashboard", args=[1]))

        self.assertContains(
            response, "Power BI embedding has not been configured", status_code=503
        )


class PowerBIEmbedUrlTests(SimpleTestCase):
    @override_settings(POWERBI_EMBED_URL="https://app.powerbi.com/reportEmbed?reportId=abc&autoAuth=true")
    def test_link_keeps_the_report_and_selects_the_bo_page(self):
        url = get_embed_url("bo3_model")

        self.assertIn("reportId=abc", url)
        self.assertIn("pageName=bo3_model", url)

    @override_settings(POWERBI_EMBED_URL="https://app.powerbi.com/reportEmbed?reportId=abc&autoAuth=true")
    def test_link_can_select_a_specific_page(self):
        url = get_embed_url("p5")

        self.assertIn("pageName=p5", url)

    @override_settings(POWERBI_EMBED_URL="https://example.com/reportEmbed")
    def test_other_hosts_are_rejected(self):
        with self.assertRaises(PowerBIConfigurationError):
            get_embed_url("bo1_model")

    def test_unmapped_page_is_rejected(self):
        with self.assertRaises(ValueError):
            get_embed_url("not-a-report-page")
