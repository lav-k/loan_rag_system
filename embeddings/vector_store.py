from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from utils.document_loader import load_documents
from config import OPENAI_API_KEY, EMBEDDING_MODEL

def create_vector_store():
    docs = load_documents()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY, model=EMBEDDING_MODEL)

    vectorstore = Chroma.from_documents(split_docs, embeddings, persist_directory="./chroma_db")
    return vectorstore
