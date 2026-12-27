from django.conf import settings
from django.db import models


class PowerBIUserAccess(models.Model):
    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="powerbi_access",
    )
    bo1 = models.BooleanField("BO1 model page", default=False)
    bo2 = models.BooleanField("BO2 model page", default=False)
    bo3 = models.BooleanField("BO3 model page", default=False)
    bo4 = models.BooleanField("BO4 model page", default=False)
    bo5 = models.BooleanField("BO5 model page", default=False)

    class Meta:
        verbose_name = "Power BI user visibility"
        verbose_name_plural = "Power BI user visibility"
        ordering = ("user__username",)

    def __str__(self) -> str:
        return f"Power BI visibility for {self.user}"

    @property
    def visible_business_objects(self) -> tuple[int, ...]:
        return tuple(
            business_object
            for business_object in range(1, 6)
            if getattr(self, f"bo{business_object}")
        )
