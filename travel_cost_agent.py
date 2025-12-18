import json
import os
from dotenv import load_dotenv
import requests 
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()

#LLMs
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

def get_gemini():
    """
    returns a model to invoke Google Gimini.
    """
    gemini_key = os.getenv("GEMINI_API_KEY")
    llm_model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        api_key=gemini_key,
        temperature=0,
        max_tokens=None,
        timeout=None,
        max_retries=2
    )
    return llm_model

#Tools

@tool
def calculate_flight_cost(one_way_price: float) -> float:
    """
    Calculates round-trip flight cost from a one-way ticket price.
    """
    return round(one_way_price * 2, 2)

agent_tools=[calculate_flight_cost]

import re

def estimate_trip_cost(one_way_ticket_price: float,
                       country: str,
                       interests: list,
                       duration_days: int) -> float:
    generic_prompt = """
    You are a travel cost estimation expert.

You are given:
- A destination country
- Travel interests
- Trip duration in days
- One-way flight ticket price

You have a tool that calculates round-trip flight cost.

Your task:
1. Estimate the AVERAGE DAILY non-flight travel cost based on:
   - Country cost level
   - Travel interests
   - Typical accommodation, food, transport, and activities
2. Multiply daily cost by trip duration to get ground cost
3. Use the flight cost tool to calculate round-trip flight cost
4. Add flight cost to ground cost to get total trip cost

STRICT OUTPUT RULES (CRITICAL):
- Output ONLY a single number: the total trip cost as a float.
- No text, no markdown, no explanation, no units.
- Do NOT show any reasoning or explanation, just output the total travel cost as a float.

Output Format:
- single float number.
-example output: 3000.0 or 4756
"""

    agent = create_agent(
       model=get_deepseek(),
       middleware=[],
       tools=agent_tools,
       system_prompt=generic_prompt
    )

    user_input = f"""
Country: {country}
Interests: {', '.join(interests)}
Duration: {duration_days} days
One-way ticket price: {one_way_ticket_price}
"""

    result = agent.invoke({
        "messages": [
            {"role": "user", "content": user_input}
        ]
    })

    content = result["messages"][-1].content.strip()

    # Extract the last float from the agent output
    matches = re.findall("\\d+\\.?\\d*", content)


    if not matches:
        raise ValueError(f"Agent did not return a valid number:\n{content}")

    total_trip_cost = float(matches[-1])
    return total_trip_cost

