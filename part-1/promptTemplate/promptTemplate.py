from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI

load_dotenv()
       

model = ChatMistralAI(model="mistral-small-2506")

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are an expert movie information extractor.

Your task:
- Read the paragraph provided by the user.
- Identify the movie name.
- Extract all available information.
- If some information is missing from the paragraph, use your own knowledge to complete it.

Return the information in a well-formatted structure.

Include:
- Movie Name
- Original Title (if any)
- Genre
- Language
- Release Year
- Director
- Creator
- Cast
- Main Characters
- Story Summary
- IMDb Rating (if known)
- Number of Seasons (if it's a series)
- Number of Episodes (if known)
- Streaming Platform
- Awards (if known)
- Interesting Facts
"""
    ),
    (
        "human",
        "{paragraph}"
    )
])

para = input("Enter movie paragraph:\n")

final_prompt = prompt.invoke({
    "paragraph": para
})

response = model.invoke(final_prompt)

print(response.content)