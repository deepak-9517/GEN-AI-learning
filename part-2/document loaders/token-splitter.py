from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import TokenTextSplitter

data = PyPDFLoader("document loaders/Agentic_AI.pdf").load()

text_splitter = TokenTextSplitter(chunk_size=200, chunk_overlap=0)
texts = text_splitter.split_documents(data)

print(texts[0].page_content)