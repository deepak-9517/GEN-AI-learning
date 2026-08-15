from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

docs = TextLoader("document loaders/notes2.txt").load()

text_splitter = CharacterTextSplitter(
    separator="",
    chunk_size=10,
    chunk_overlap=1
)
texts = text_splitter.split_documents(docs)

for i in texts:
    print(i.page_content)