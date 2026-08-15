from langchain_community.document_loaders import PyPDFLoader

data = PyPDFLoader("document loaders/Agentic_AI.pdf").load()

print(len(data))