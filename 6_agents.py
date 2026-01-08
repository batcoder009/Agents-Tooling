import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import Tool
from langchain_core.messages import HumanMessage

load_dotenv()
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", 
    temperature=0.7, 
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# @tool 
def multiply(a:int , b:int) -> int:
    return a * b

# @tool
def get_weather(city: str) -> str:
    return f"The weather in {city} is currently sunny."

tools = [multiply, get_weather]
llm_with_tools = llm.bind_tools(tools)

print("--- TEST 1: Math ---")
query1 = "What is 55 multiplied by 122?"
print(f"User: {query1}")

response1 = llm_with_tools.invoke([HumanMessage(content=query1)])
print(f"AI decision:{response1.tool_calls}")

print("\n--- TEST 2: Weather ---")
query2 = "What is the weather in Surat?"
print(f"User: {query2}")

response2 = llm_with_tools.invoke([HumanMessage(content=query2)])

print(f"AI Decision: {response2.tool_calls}")

print("\n--- TEST 3: General Chat ---")
query3 = "Tell me a joke."
print(f"User: {query3}")

# The model sees no need for tools, so 'tool_calls' will be empty
response3 = llm_with_tools.invoke([HumanMessage(content=query3)])

if not response3.tool_calls:
    print(f"AI Response: {response3.content}")
else:
    print(f"AI Decision: {response3.tool_calls}")