from contextlib import closing

import pandas as pd
import pyodbc
from django.conf import settings

from api.bo1 import _connection_string


def read_warehouse(
    query: str, parameters: tuple = (), source: str = "azure"
) -> pd.DataFrame:
    timeout = settings.LOCAL_SQL_TIMEOUT if source == "local" else settings.AZURE_SQL_TIMEOUT
    with closing(pyodbc.connect(_connection_string(source), timeout=timeout)) as connection:
        with closing(connection.cursor()) as cursor:
            cursor.execute(query, *parameters)
            columns = [description[0] for description in cursor.description]
            return pd.DataFrame.from_records(cursor.fetchall(), columns=columns)
