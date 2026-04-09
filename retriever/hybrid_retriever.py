from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from utils.document_loader import load_documents
from config import OPENAI_API_KEY, EMBEDDING_MODEL
from retriever.reranker import Reranker

class HybridRerankRetriever:

    def __init__(self):
        docs = load_documents()

        self.bm25 = BM25Retriever.from_documents(docs)
        self.bm25.k = 6

        embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY, model=EMBEDDING_MODEL)

        vectordb = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
        self.vector_retriever = vectordb.as_retriever(search_kwargs={"k": 6})

        self.ensemble = EnsembleRetriever(
            retrievers=[self.bm25, self.vector_retriever],
            weights=[0.4, 0.6]
        )

        self.reranker = Reranker()

    def get_relevant_documents(self, query):
        docs = self.ensemble.get_relevant_documents(query)
        reranked_docs = self.reranker.rerank(query, docs, top_k=3)
        return reranked_docs
