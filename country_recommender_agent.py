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

# @tool
# def get_weather(location: str) -> str:
#     """Get weather information for a location."""
#     response = requests.get(f'https://wttr.in/{location}?format=j1')
#     return response.json()

# agent_tools=[get_weather]



def recommend_country(user_info: str) -> str:
    #system prompt
    generic_prompt = """
    You are an expert travel planning AI. Your ONLY task is to recommend ONE country.

    # RULES:
   1. **NEVER recommend countries from the user's visited list**
  
   2. **Return ONLY the country name** - no explanations, no punctuation, just the name

   # PROCESS:
   1. Analyze user's: interests, visited countries, preferred weather
   2. Brainstorm candidate countries matching interests
   3. Remove visited countries from candidates
   
   4. Select ONE country where weather matches preference
   5. Return only the country name

   # OUTPUT FORMAT:
   Single country name, nothing else.

   Example outputs: "Japan" or "Brazil" or "New Zealand"
   """

    agent = create_agent(
       model=get_deepseek(),
       middleware=[],
    #    tools=agent_tools,
       system_prompt=generic_prompt
    )
    result = agent.invoke({"messages": [{"role": "user", "content": user_info}]})
    country_name = result["messages"][-1].content.strip()
    return country_name
    





















