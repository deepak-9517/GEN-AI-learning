from dotenv import load_dotenv

load_dotenv()
from langchain.chat_models import init_chat_model
model = init_chat_model("mistral-small-2506")
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

messages = [
    SystemMessage(content="You are a funny ai agent.")
]

while True:
    query = input("you : ")

    if query=="stop":
        break
    
    messages.append(HumanMessage(content=query))
    response = model.invoke(messages)
    messages.append(AIMessage(content=response.content))
    print("boat : ", response.content)

print(messages)