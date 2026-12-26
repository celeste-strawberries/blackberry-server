from contextlib import closing

import pandas as pd
import pyodbc
from django.conf import settings

from api.bo1 import _connection_string


def read_warehouse(query: str, parameters: tuple = ()) -> pd.DataFrame:
    with closing(pyodbc.connect(_connection_string(), timeout=settings.AZURE_SQL_TIMEOUT)) as connection:
        with closing(connection.cursor()) as cursor:
            cursor.execute(query, *parameters)
            columns = [description[0] for description in cursor.description]
            return pd.DataFrame.from_records(cursor.fetchall(), columns=columns)
