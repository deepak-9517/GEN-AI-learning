from dotenv import load_dotenv;
from langchain_mistralai import ChatMistralAI
load_dotenv()
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate

data = TextLoader("document loaders/notes.txt").load()

template = ChatPromptTemplate.from_messages(
    [
      ("system", "You are a AI summarizing the text."),
      ("user", "{data}"),
    ]
)

model = ChatMistralAI(model="mistral-small-2506")
prompt = template.format_messages(data=data[0].page_content)
response = model.invoke(prompt)
print(response.content)