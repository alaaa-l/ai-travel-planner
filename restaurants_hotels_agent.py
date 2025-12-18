import os
from dotenv import load_dotenv
import requests 
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from call_llm import generate_answer
from loading import load_documents_from_folder
from chunking import chunk_documents
from embeddings import embed_texts
from prompt import prepare_prompt
from vector_db import get_db_collection
from similarity import retrieve_relevant_chunks


load_dotenv()

#step 1: load existing files
source_list = load_documents_from_folder("sample_docs/")

#step 2: chunk the contents
my_chunks_with_metadata = chunk_documents(source_list)

# Prepare data for storage
ids_list = [f"chunk_{i}" for i in range(len(my_chunks_with_metadata))]
text_list = []
metadata_list = []

for chunk in my_chunks_with_metadata:
    text_list.append(chunk["text"])
    metadata_list.append({
        'source': chunk['source'],
        'doc_id': chunk['doc_id'],
        'chunk_id': chunk['chunk_id']
    })

#step 3: generate embeddings
vectors_list = embed_texts(text_list)

#step 4: store into vector_db
my_rag_collection = get_db_collection()
my_rag_collection.upsert(
        ids = ids_list,
        embeddings = vectors_list,
        documents = text_list,
        metadatas = metadata_list
    )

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

#tools
@tool
def get_hotels(country: str) -> str:
    """
    Returns hotels for the given country using RAG.
    """
    query = f"Hotels in {country}"
    query_list = []
    query_list.append(query)

    query_vector = embed_texts(query_list)
    
    result = retrieve_relevant_chunks(query_vector, my_rag_collection, 3)
    prompt = prepare_prompt(query, result['documents'][0])
    answer = generate_answer(prompt, os.getenv("DEEPSEEK_API_KEY"))
    return answer


@tool
def get_restaurants(country: str) -> str:
    """
    Returns restaurants for the given country using RAG.
    """
    query = f"Restaurants in {country}"
    query_list = []
    query_list.append(query)

    query_vector = embed_texts(query_list)
    
    result = retrieve_relevant_chunks(query_vector, my_rag_collection, 3)
    prompt = prepare_prompt(query, result['documents'][0])
    answer = generate_answer(prompt, os.getenv("DEEPSEEK_API_KEY"))
    return answer

agent_tools = [get_hotels, get_restaurants]

def get_hotels_and_restaurants(country: str) -> dict:
    """
    Returns a dictionary containing 2 hotels and 2 restaurants for the given country.
    Can be used as a node in your workflow.
    """
    generic_prompt = """
    You are a travel recommendation assistant.
    You have tools that you can use if needed.
    Use get_hotels tool to fetch hotel names.
    Use get_restaurants tool to fetch restaurant names.
    Your job is to return exactly 2 hotels and 2 restaurants in the given country.
    Return the data in JSON format like this:

    {
        "hotels": ["hotel1", "hotel2"],
        "restaurants": ["restaurant1", "restaurant2"]
    }

    Do not include any extra text or explanations.
    """

    agent = create_agent(
    model=get_deepseek(),   
    middleware=[],
    tools=agent_tools,
    system_prompt=generic_prompt
    )

    result = agent.invoke({"messages": [{"role": "user", "content": country}]})
    
   
    import json
    plan = json.loads(result["messages"][-1].content.strip())
    return plan


    



