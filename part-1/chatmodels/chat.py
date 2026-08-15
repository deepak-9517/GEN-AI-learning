from dotenv import load_dotenv

load_dotenv()  
from langchain.chat_models import init_chat_model
model = init_chat_model("mistral-small-2506")

response = model.invoke("please give me a paragraph of machine learning")
print(response.content)