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


def infer_clothes(country: str, travel_date: str) -> str:
    generic_prompt = """
You are a travel clothing expert.

Given:
- A country
- A travel date or month

You must:
1. Infer the typical weather for that country at that time of year
2. Infer what type of clothes a traveler should pack

Rules:
- Use typical climate patterns
- Output ONE short sentence
- Start with a bold clothing category (markdown)
- Then give a short explanation

Clothing category examples:
- Hot weather clothes
- Mild spring clothes
- Cold winter clothes
- Rainy day clothes
- Snowy weather clothes
- Mixed weather clothes

Output format:
**<Main clothing type>.** <short explanation>
"""

    agent = create_agent(
        model=get_deepseek(),
        middleware=[],
        system_prompt=generic_prompt
    )

    user_input = f"Country: {country}\nTravel date: {travel_date}"

    result = agent.invoke({
        "messages": [
            {"role": "user", "content": user_input}
        ]
    })

    return result["messages"][-1].content.strip()

