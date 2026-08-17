from langchain_community.document_loaders import PyPDFLoader,DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from vector_store import vector_store

loader=DirectoryLoader(
    "company_documents",
    glob="**/*.pdf",
    loader_cls=PyPDFLoader
)

text_splitter=RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=60)


documents=loader.load()


chunks=text_splitter.split_documents(documents)

print(len(chunks))







result=vector_store.add_documents(chunks)

print(result)