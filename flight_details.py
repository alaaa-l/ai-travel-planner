import os
from datetime import datetime, timedelta
from langchain.tools import tool
from serpapi import GoogleSearch

SERPAPI_KEY = os.getenv("SERPAPI_KEY")


def get_flight_info(origin_iata: str, destination_iata: str, date: str) -> dict:
    """
    Returns flight information between two locations using SerpApi.
    Accepts either IATA codes (e.g., 'AUS') or location kgmids (e.g., '/m/0p3x').
    
    Returns only: airline name, duration (minutes), price (USD), 
    departure airport name, arrival airport name, and date.
    """
    if not SERPAPI_KEY:
        return {"error": "api_key_missing", "message": "SERPAPI_KEY not set"}
    
    if not date:
        date = (datetime.now() + timedelta(days=7)).strftime("%Y-%m-%d")
    
    params = {
        "engine": "google_flights",
        "departure_id": origin_iata,
        "arrival_id": destination_iata,
        "outbound_date": date,
        "type": "2",  # ONE-WAY trip
        "currency": "USD",
        "hl": "en",
        "gl": "us",
        "api_key": SERPAPI_KEY
    }
    
    try:
        search = GoogleSearch(params)
        data = search.get_dict()
        
        if "error" in data:
            return {"error": "api_error", "message": data.get("error"), "date": date}
        
        best_flights = data.get("best_flights", [])
        other_flights = data.get("other_flights", [])
        
        if not best_flights and not other_flights:
            return {"error": "no_flights", "message": "No flights found", "date": date}
        
        flight_option = best_flights[0] if best_flights else other_flights[0]
        flight_legs = flight_option.get("flights", [])
        
        if not flight_legs:
            return {"error": "invalid_data", "message": "No flight legs", "date": date}
        
        first_leg = flight_legs[0]
        last_leg = flight_legs[-1]
        
        # Get airline name
        airline_info = first_leg.get("airline", "Unknown")
        if isinstance(airline_info, dict):
            airline_name = airline_info.get("name", "Unknown")
        else:
            airline_name = airline_info
        
        # Simplified result
        result = {
            "airline": airline_name,
            "duration": flight_option.get("total_duration") or flight_option.get("duration"),
            "price": flight_option.get("price"),
            "departure_airport": first_leg.get("departure_airport", {}).get("name"),
            "arrival_airport": last_leg.get("arrival_airport", {}).get("name"),
            "date": date
        }
        
        return result
        
    except Exception as e:
        return {"error": "exception", "message": str(e), "date": date}

