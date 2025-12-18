import pandas as pd


df = pd.read_csv("data/airports.csv")

def resolve_iata(country_code: str):
    """
    country_code: ISO-2 country code (e.g. 'LB', 'TR', 'FR')
    returns: one main IATA airport code
    """

    country_code = country_code.upper()

    
    result = df[
        (df["iso_country"] == country_code) &
        (df["iata_code"].notna()) &
        (df["type"] == "large_airport")
    ]

    if result.empty:
        return None

    return result.iloc[0]["iata_code"]


