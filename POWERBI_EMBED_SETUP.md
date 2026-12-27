# Configure Power BI embedding

The Django viewer uses Power BI secure embed. No Entra app, client secret or capacity is needed.

1. Open `POWER-BI\DjangoEmbed\RoadSafety_Embed.pbip` in Power BI Desktop and
   confirm that it connects to the shared semantic model.
2. Publish it as a **separate report** in Power BI Service. Do not overwrite
   `RoadSafety_Integration`; that report retains the teacher-facing sidebar.
3. In the published embed report, choose File > Embed report > Website or
   portal. Add that report's secure embed link to `.env` as
   `POWERBI_EMBED_URL=<link>`.
4. Restart Django and open `/powerbi/`.

Django renders a user-specific sidebar with only the assigned BOs. It shows
page links for the selected BO; choosing another BO switches to its pages
without expanding every section or scrolling through all report pages. The
iframe loads the separate report with no custom Power BI sidebar, so the app
does not crop or mask report content. Page selections navigate by the preserved
report page names using one reused iframe rather than a separate authenticated
iframe per page. The 1480×720 viewer scales proportionally to fit the window,
keeping the sidebar and report together without cropping or page scrolling.
Browser-level zoom remains available. This is UI-level filtering only: it is not
report-level security or RLS, and users with report access may still reach other
report content outside this app. Viewers also sign in to Power BI, and the embed
report must be shared with them there.
