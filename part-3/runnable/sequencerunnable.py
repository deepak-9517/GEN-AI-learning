from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# --------------------------------- with runnable   -------------------------------------------------

# step 1
prompt = ChatPromptTemplate.from_template(
    """
    Explain.{instruction}topic in simple words
    """,
)

# step 2
modal = ChatMistralAI(model= "mistral-small-2506")

# step 3
parser = StrOutputParser()

chain  = prompt | modal | parser
response = chain.invoke("what is agentic ai")
print(response)


# -------------------------------------- without runnable   -------------------------------------------------

# step 1
# prompt = ChatPromptTemplate.from_template(
#     """
#     Explain.{instruction}topic in simple words
#     """,
# )

# # step 2
# modal = ChatMistralAI(model= "mistral-small-2506")

# # step 3
# parser = StrOutputParser()

# formated_prompt = prompt.format_messages(instruction="what is agentic ai")

# response = modal.invoke(formated_prompt)

# print(parser.parse(response.content))
