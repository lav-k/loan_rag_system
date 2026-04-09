from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from config import OPENAI_API_KEY, LLM_MODEL

def get_risk_analyzer(retriever):
    llm = ChatOpenAI(openai_api_key=OPENAI_API_KEY, model=LLM_MODEL, temperature=0)

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        return_source_documents=True
    )

    return qa
