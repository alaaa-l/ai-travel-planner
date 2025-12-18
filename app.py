from dotenv import load_dotenv
import streamlit as st
from datetime import date

from app_workflow import AgentState, planner_node, app as travel_graph

load_dotenv()

# ------------------- Page Config -------------------
st.set_page_config(
    page_title="AI Travel Planner",
    page_icon="✈️",
    layout="centered",
)

# ------------------- Header -------------------
st.markdown(
    """
    <div style="text-align:center">
        <h1 style="color:#0f4c81">AI Travel Planner ✈️</h1>
        <p style="font-size:18px; color:gray">Your partner in every adventure</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("---")  # horizontal separator

# ------------------- User Inputs -------------------
with st.container():
    st.subheader("Tell us about your preferences")
    
    col1, col2 = st.columns([2, 1])

    with col1:
        interests = st.multiselect(
            "Select your interests:", 
            ["beaches", "culture", "adventure", "food", "nature","shopping"],
            key="interests"
        )
        preferred_weather = st.selectbox(
            "Preferred weather:", 
            ["sunny", "cold", "temperate","rainy"], 
            key="preferred-weather"
        )
        visited_countries = st.text_area(
            "Countries you have already visited (comma separated):",
            key="visited-countries",
            value='France, Turkey'
        )
        visited_countries = [c.strip() for c in visited_countries.split(",") if c.strip()]
        user_info = f"""
        User interests: {', '.join(interests)}
        Preferred weather: {preferred_weather}
        Already visited countries: {', '.join(visited_countries)}
        """
    with col2:
        origin_country = st.text_input("Enter your origin country").strip().lower()
        travel_date = st.date_input(
            "Planned travel date",
            min_value=date.today()
        )
        duration = st.number_input(
            "Duration of trip (days)",
            min_value=1,
            max_value=180,
            value=7,
            step=1
        )
        budget = st.slider(
            "Your budget in USD",
            min_value=100,
            max_value=100000,
            value=2000,
            step=50
        )

st.markdown("---")

# ------------------- Button -------------------
if st.button("Plan my trip", use_container_width=True):
    state: AgentState = {
        "interests": interests,
        "preferred_weather": preferred_weather,
        "visited_countries": visited_countries,
        "user_info": user_info,
        "origin_country": origin_country,
        "travel_date": travel_date.strftime("%Y-%m-%d"),
        "duration_days": int(duration),
        "budget": float(budget),
        "recommended_country": None,
        "origin_country_iso2": None,
        "destination_country_iso2": None,
        "origin_iata": None,
        "destination_iata": None,
        "flight_info": None,
        "flight_price": None,
        "average_daily_cost": None,
        "ground_cost": None,
        "total_trip_cost": None,
        "restaurants": None,
        "hotels": None,
        "itinerary": None,
        "clothing_advice": None,
        "budget_ok": None,
        "retry_count": 0,
    }

    with st.spinner("Planning your trip..."):
        final_state = travel_graph.invoke(state)
        trip_details = planner_node(final_state)

    # ------------------- Trip Plan -------------------
    st.subheader("Your Personalized Trip Plan")
    
    plan_container_style = "padding:15px; border-radius:10px; background-color:#f9f9f9; margin-bottom:20px;"

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"<div style='{plan_container_style}'>", unsafe_allow_html=True)
        st.markdown("**Recommended Country:**")
        st.write(trip_details["recommended_country"])
        
        st.markdown("**Total Trip Cost:**")
        st.write(f"${trip_details['total_trip_cost']}")
        
        st.markdown("**Clothing Advice:**")
        st.write(trip_details.get("clothing_advice", ""))
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown(f"<div style='{plan_container_style}'>", unsafe_allow_html=True)
        st.markdown("**Flight Info:**")
        flight_info = trip_details.get("flight_info") or {}
        st.write(f"Airline: {flight_info.get('airline', 'N/A')}")
        st.write(f"From: {flight_info.get('origin', 'N/A')} → To: {flight_info.get('destination', 'N/A')}")
        st.write(f"Date: {flight_info.get('date', 'N/A')}")
        st.write(f"Price: ${flight_info.get('price', 0)}")

        st.markdown("**Recommended Hotels:**")
        for hotel in trip_details.get("hotels", []):
            st.write(f"- {hotel}")

        st.markdown("**Recommended Restaurants:**")
        for restaurant in trip_details.get("restaurants", []):
            st.write(f"- {restaurant}")
        st.markdown("</div>", unsafe_allow_html=True)
