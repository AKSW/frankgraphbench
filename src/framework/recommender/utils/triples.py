"""Helpers for the labeled triples consumed by the pykeen-based models."""

import pandas as pd


def as_string_triples(triples: pd.DataFrame) -> pd.DataFrame:
    """Convert the triple labels to strings when they are not all strings.

    pykeen's :class:`~pykeen.triples.TriplesFactory` only supports string
    labels, so graphs carrying numeric property values (e.g. prices or years
    parsed from ``::number`` columns) must be converted to strings before the
    triples factory is created. Columns whose values are already all strings
    are left untouched; the remaining columns are converted with
    ``astype(str)``.

    :param triples: a DataFrame with the ``head``, ``relation`` and ``tail``
        columns of the triples.
    :return: a copy of ``triples`` with every label cast to a string.
    """
    converted = triples.copy()
    for column in converted.columns:
        if converted[column].dtype != object or not converted[column].map(
            lambda value: isinstance(value, str)
        ).all():
            converted[column] = converted[column].astype(str)
    return converted