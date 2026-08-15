import os
from dotenv import load_dotenv
import requests
load_dotenv()
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch
from rich import print
from langchain.tools import tool
from langchain.agents import create_agent



# get the weather of a location
@tool
def getWeather(location : str) -> str:
    """Get the weather of a location"""
    apiKey = os.getenv("OPENWEATHER_API_KEY")
    url = f"https://api.openweathermap.org/data/2.5/weather?q={location}&appid={apiKey}&units=metric"
    response = requests.get(url)
    data = response.json()
    if data.get("cod") != 200:
        return f"Error: could not get weather for '{location}'"
    
    temp = data["main"]["temp"]
    desc = data["weather"][0]["description"]
    city = data["name"]

    return f"Weather in {city}: {desc}, {temp}°C"

# get news from a source
@tool
def getNews(city: str) -> str:
    """Get the latest news for a given city or topic."""
    try:
        search_tool = TavilySearch(max_results=3, topic="news", time_range="day")
        response = search_tool.invoke({"query": city})

        results = response.get("results", [])
        if not results:
            return f"No recent news found for '{city}'."

        articles = []
        for i, item in enumerate(results, start=1):
            title = item.get("title", "No title")
            content = item.get("content", "No content available")
            url = item.get("url", "")
            articles.append(f"{i}. {title}\n{content}\nSource: {url}")

        return "\n\n".join(articles)

    except Exception as e:
        return f"Could not fetch news for '{city}': {e}"

model = ChatMistralAI(model="mistral-small-2506")

agent = create_agent(
    model,
    tools=[getWeather, getNews],
    system_prompt="You are a helpful city assistant.",
)

while True:
    user_input = input("You : ")
    if user_input.lower() == "exit":
        break 
    result = agent.invoke({
        "messages": [{"role": "user", "content": user_input}]
    })

    print("bot : ", result['messages'][-1].content )








# this is agent is without predefine agent prompt


# tools = {
#     "getWeather" : getWeather,
#     "getNews" : getNews
# }

# prompt = input("Enter your question: ")

# messages = [HumanMessage(content=prompt)]

# llmWithTool = model.bind_tools([getWeather, getNews])
# response = llmWithTool.invoke(messages)
# messages.append(response)

# max_turns = 5
# turns = 0
# while response.tool_calls and turns < max_turns:
#     for toolCall in response.tool_calls:
#         tool_name = toolCall["name"]
#         tool_message = tools[tool_name].invoke(toolCall)
#         messages.append(tool_message)
#     response = llmWithTool.invoke(messages)
#     messages.append(response)
#     turns += 1

# print(messages)
# print(response.content)