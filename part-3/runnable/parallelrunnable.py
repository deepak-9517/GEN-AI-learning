from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda

short_prompt = ChatPromptTemplate.from_template(
    """
    Explain.{topic} topic in 1-2 lines
    """,
)

long_prompt = ChatPromptTemplate.from_template(
    """
    Explain.{topic} topic in detail
    """,
)

modal = ChatMistralAI(model= "mistral-small-2506")
parser = StrOutputParser()

chain = RunnableParallel({
    "short": RunnableLambda(lambda x:x['short']) | short_prompt | modal | parser,
    "long": RunnableLambda(lambda x:x['long']) | long_prompt | modal | parser,
})

response = chain.invoke({
    "short":{"topic": "what is agentic ai"},
    "long": {"topic": "what is deep learning"},
    })

print(response["short"])

print("Long answer:")

print(response["long"])

