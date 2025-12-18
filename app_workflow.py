import os
import operator
from typing import Annotated, List, TypedDict
from typing import TypedDict, List, Dict, Optional
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

from country_recommender_agent import recommend_country
from flight_details import get_flight_info
from get_country_iso import get_country_iso2
from iata_resolver import resolve_iata
from infer_clothes_agent import infer_clothes
from restaurants_hotels_agent import get_hotels_and_restaurants
from travel_cost_agent import estimate_trip_cost

load_dotenv()

#Step 1: ----------------- LLMS Declaration ----------------------------
def get_deepseek():
    """
    returns a model object to invoke DeepSeek
    """
    deepseek_key = os.getenv("DEEPSEEK_API_KEY")
    url = os.getenv("DEEPSEEK_API_BASE")

    llm_model = ChatOpenAI(
        model="deepseek-chat",
        max_tokens=1000,
        timeout=30,
        api_key=deepseek_key,
        base_url=url
    )
    return llm_model

llm = get_deepseek()

# Step 2: -------------------- State Definition ---------------------
class AgentState(TypedDict):
    # User Inputs (Streamlit)
    
    interests: List[str]
    preferred_weather: str
    visited_countries: List[str]
    user_info: str

    origin_country: str
    travel_date: str          # "YYYY-MM-DD"
    duration_days: int
    budget: float

   
    # Country Recommendation
   
    recommended_country: Optional[str]

    
    # Country / Airport Resolution
   
    origin_country_iso2: Optional[str]
    destination_country_iso2: Optional[str]

    origin_iata: Optional[str]
    destination_iata: Optional[str]

   
    # Flight Information
    
    flight_info: Optional[Dict]     
    flight_price: Optional[float]

    
    # Cost Estimation
    
    total_trip_cost: Optional[float]
   
    # Content Planning
    
    restaurants: Optional[List[str]]
    hotels: Optional[List[str]]
    itinerary: Optional[str]
    clothing_advice: Optional[str]

    
    # Supervisor / Control
    
    budget_ok: Optional[bool]
    retry_count: int



# Step 3: --------------------- Create Graph Nodes --------------------

#Node 1:
def country_recommender_node(state: AgentState):
    user_info = state['user_info']
    recommended_country = recommend_country(user_info)
    return {
        "recommended_country": recommended_country,
        "retry_count": state.get("retry_count", 0)  
    }


#Node 2:

def get_countries_iso_node(state: AgentState):
    recommended_country = state.get("recommended_country")
    origin_country = state.get("origin_country")

    if not recommended_country or not origin_country:
        return {}

    destination_country_iso2 = get_country_iso2(recommended_country)
    origin_country_iso2 = get_country_iso2(origin_country)

    return {
        "destination_country_iso2": destination_country_iso2,
        "origin_country_iso2": origin_country_iso2
    }


#Node 3:

def get_countries_iata_node(state:AgentState):
    if not state["origin_country_iso2"] or not state["destination_country_iso2"]:
        raise ValueError("ISO codes missing before IATA resolution")
    
    destination_country_iso2=state["destination_country_iso2"]
    origin_country_iso2=state[ "origin_country_iso2"]
    origin_iata=resolve_iata(origin_country_iso2)
    destination_iata=resolve_iata(destination_country_iso2)
    return{
        "origin_iata": origin_iata,
        "destination_iata": destination_iata
    }

#Node 4:

def get_flight_info_node(state: AgentState):
    origin_iata= state["origin_iata"]
    destination_iata= state["destination_iata"]
    date= state["travel_date"]
    flight_info= get_flight_info(origin_iata, destination_iata, date)
    return{
        "flight_info": flight_info
    }

#Node 5:

def get_travel_cost_node(state: AgentState):
    flight_info = state.get("flight_info") or {}

    flight_price = flight_info.get("price")
    if flight_price is None:
        return {}

    country = state["recommended_country"]
    interests = state["interests"]
    duration = state["duration_days"]

    total_trip_cost = estimate_trip_cost(
        flight_price,
        country,
        interests,
        duration
    )

    return {
        "total_trip_cost": total_trip_cost
    }


#Node 6: SUPERVISOR NODE
def budget_supervisor_node(state:AgentState):
    budget=state["budget"]
    total_trip_cost=state["total_trip_cost"]
    if budget>= total_trip_cost:
        budget_ok=True
    else:
        budget_ok=False
    return {
        "budget_ok":budget_ok
    }

#Node 7:

def infer_clothes_node(state:AgentState):
    country= state["recommended_country"]
    date=state["travel_date"]
    clothing_advice= infer_clothes(country, date)
    return {
        "clothing_advice": clothing_advice
        }

#Node 8: 

def rests_hotels_node(state: AgentState):
    country= state["recommended_country"]
    hotels_and_rests= get_hotels_and_restaurants(country)
    hotels= hotels_and_rests["hotels"]
    restaurants= hotels_and_rests["restaurants"]
    return{
        "hotels":hotels,
        "restaurants":restaurants
    }

#Node 9:

def planner_node(state: AgentState):
    return {
        "recommended_country": state.get("recommended_country"),
        "flight_info": state.get("flight_info"),
        "total_trip_cost": state.get("total_trip_cost"),
        "hotels": state.get("hotels", []),
        "restaurants": state.get("restaurants", []),
        "clothing_advice": state.get("clothing_advice", "")
    }

# Step 4: ----------- Build the Graph ---------------
graph = StateGraph(AgentState)

# Step 5: ---------------- Add nodes ----------------------

graph.add_node("recommender", country_recommender_node)
graph.add_node("iso_resolver", get_countries_iso_node)
graph.add_node("iata_resolver", get_countries_iata_node)
graph.add_node("flight_info_getter", get_flight_info_node)
graph.add_node("travel_cost_getter", get_travel_cost_node)
graph.add_node("budget_supervisor", budget_supervisor_node)
graph.add_node("clothing_advice", infer_clothes_node)
graph.add_node("rests_hotels", rests_hotels_node)
graph.add_node("planner", planner_node)


graph.set_entry_point("recommender")

# Step 6: --------------- Create Edges to link Nodes ----


graph.add_edge("recommender", "iso_resolver")
def iso_ready_condition(state: AgentState):
    if state.get("origin_country_iso2") and state.get("destination_country_iso2"):
        return "iata_resolver"
    return END
graph.add_conditional_edges(
    "iso_resolver",
    iso_ready_condition
)



graph.add_edge("iata_resolver", "flight_info_getter")

def flight_price_ready(state: AgentState):
    flight_info = state.get("flight_info") or {}
    if flight_info.get("price") is not None:
        return "travel_cost_getter"
    return END
graph.add_conditional_edges(
    "flight_info_getter",
    flight_price_ready
)


# After travel cost, go to budget supervisor
graph.add_edge("travel_cost_getter", "budget_supervisor")

# Conditional edges based on budget
def budget_edge_condition(state: AgentState):
    retry_limit = 2  
    retry_count = state.get("retry_count", 0)

    if state.get("budget_ok") is False:
        if retry_count < retry_limit:
           
            state["retry_count"] = retry_count + 1
            return "recommender"
        else:
            
            return "clothing_advice"
    else:
        return "clothing_advice"



graph.add_conditional_edges("budget_supervisor", budget_edge_condition)


graph.add_edge("clothing_advice", "rests_hotels")
graph.add_edge("rests_hotels", "planner")

# Step 7: ------------- Compile Graph ---------------------

app = graph.compile()















