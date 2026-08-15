import os

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

from dotenv import load_dotenv
from langchain_mistralai import MistralAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

load_dotenv()

docs = [
    Document(page_content="Gradient descent is an optimization algorithm used in machine learning."),
    Document(page_content="Gradient descent minimizes the loss function."),
    Document(page_content="Gradient descent is an optimization that minimizes the loss function."),
    Document(page_content="Neural networks use gradient descent for training."),
    Document(page_content="Support Vector Machines are supervised learning algorithms.")
]

embeddings = MistralAIEmbeddings(model="mistral-embed")

vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings,
)

vector_store.add_documents(docs)

retriver = vector_store.as_retriever(
    search_type="similarity",
    k=2
)
print("\n===== Similarity Search Results =====\n")

retrieved_docs = retriver.invoke("What is gradient descent?")

for doc in retrieved_docs:
    print(doc.page_content)


mmr_retriver = vector_store.as_retriever(
    search_type="mmr",
    k=2
)

print("\n===== MMR Results =====\n")

retrieved_docs = mmr_retriver.invoke("What is gradient descent?")

for doc in retrieved_docs:
    print(doc.page_content)