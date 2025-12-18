import pandas as pd



COUNTRIES_CSV_PATH = "data/data.csv"
countries_df = pd.read_csv(COUNTRIES_CSV_PATH)



def get_country_iso2(country_name: str) -> str:
    """
    Given a country name, return its ISO-2 code.
    """
    
    name_lower = country_name.strip().lower()

    # find row where name matches
    match = countries_df[countries_df["Name"].str.lower() == name_lower]

    if match.empty:
        return None  # Not found

   
    return match.iloc[0]["Code"]



