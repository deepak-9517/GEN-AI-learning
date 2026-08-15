from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.tools.tavily_search import TavilySearchResults

model = ChatMistralAI(model="mistral-small-2506")
search_tool = TavilySearchResults(max_results=5)

prompt = ChatPromptTemplate.from_template(
    """
    You are a helpful assistant
    summarize the following news into clear bullet points
   {news}
    """,
)

chain = prompt | model | StrOutputParser()

newsResult = search_tool.run("whats the latest news of india ?")

result = chain.invoke(newsResult)
print(result)