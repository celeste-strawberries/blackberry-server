from django.contrib import admin

from powerbi.models import PowerBIUserAccess


@admin.register(PowerBIUserAccess)
class PowerBIUserAccessAdmin(admin.ModelAdmin):
    list_display = ("user", "bo1", "bo2", "bo3", "bo4", "bo5")
    list_filter = ("bo1", "bo2", "bo3", "bo4", "bo5")
    search_fields = ("user__username", "user__email")
    autocomplete_fields = ("user",)
