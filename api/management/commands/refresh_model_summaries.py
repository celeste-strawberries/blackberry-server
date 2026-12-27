from __future__ import annotations

from datetime import date

from django.core.management.base import BaseCommand, CommandError

from api.model_summaries import refresh_model_summary


class Command(BaseCommand):
    help = "Refresh compact cached model summaries for Power BI."

    def add_arguments(self, parser):
        parser.add_argument(
            "--bos",
            nargs="+",
            type=int,
            choices=range(1, 6),
            default=[1, 2, 3, 4, 5],
            help="Business objects to refresh (default: all five).",
        )
        parser.add_argument(
            "-local",
            "--local",
            action="store_true",
            help="Use the local SQL Server for all selected models; default is Azure SQL.",
        )
        parser.add_argument("--from-year", type=int, default=2020)
        parser.add_argument("--to-year", type=int)

    def handle(self, *args, **options):
        from_year = options["from_year"]
        to_year = options["to_year"]
        if not 1900 <= from_year <= 2100:
            raise CommandError("--from-year must be between 1900 and 2100.")
        if to_year is not None and not from_year <= to_year <= 2100:
            raise CommandError("--to-year must be between --from-year and 2100.")

        def report_progress(message: str) -> None:
            self.stdout.write(f"  {message}")
            self.stdout.flush()

        sql_source = "local" if options["local"] else "azure"
        for business_object in options["bos"]:
            self.stdout.write(f"BO{business_object}: starting summary refresh.")
            self.stdout.flush()
            try:
                if business_object in {1, 2, 4}:
                    if business_object == 1:
                        summary = refresh_model_summary(
                            business_object,
                            from_year,
                            to_year if to_year is not None else date.today().year,
                            progress_callback=report_progress,
                            sql_source=sql_source,
                        )
                    else:
                        summary = refresh_model_summary(
                            business_object,
                            from_year,
                            to_year if to_year is not None else date.today().year,
                            progress_callback=report_progress,
                            sql_source=sql_source,
                        )
                else:
                    summary = refresh_model_summary(
                        business_object,
                        progress_callback=report_progress,
                        sql_source=sql_source,
                    )
            except (FileNotFoundError, RuntimeError, ValueError, TypeError, KeyError) as error:
                raise CommandError(f"BO{business_object} summary refresh failed: {error}") from error

            self.stdout.write(
                self.style.SUCCESS(
                    f"BO{business_object}: cached {summary['scored_rows']:,} scored rows "
                    f"as {len(summary['results']):,} summary rows."
                )
            )
