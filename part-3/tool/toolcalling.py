from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import HumanMessage
from langchain.tools import tool
from rich import print

@tool
def get_text_length(text : str) -> int:
    """Get the length of a text"""
    return len(text)

tools = {
    "get_text_length" : get_text_length
}

model = ChatMistralAI(model="mistral-small-2506")

llmWithTool = model.bind_tools([get_text_length])

message =[]
query = input("Enter your question: ")
prompt = HumanMessage(content=query)
message.append(prompt)

result = llmWithTool.invoke(message)
message.append(result)

print(result)

if result.tool_calls:
    tool_name = result.tool_calls[0]["name"]
    tool_message = tools[tool_name].invoke(result.tool_calls[0])
    message.append(tool_message)
    result = llmWithTool.invoke(message)

   

print(result.content)
