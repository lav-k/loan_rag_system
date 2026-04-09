import streamlit as st
from embeddings.vector_store import create_vector_store
from retriever.hybrid_retriever import HybridRerankRetriever
from llm.risk_analyzer import get_risk_analyzer

st.title("🏦 Loan Risk Decision Assistant")

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = create_vector_store()

retriever = HybridRerankRetriever()
qa_chain = get_risk_analyzer(retriever)

credit_score = st.number_input("Credit Score", 300, 900)
income = st.number_input("Annual Income")
loan_amount = st.number_input("Loan Amount")

if st.button("Evaluate Loan"):
    query = f"Credit Score: {credit_score}, Income: {income}, Loan Amount: {loan_amount}"
    response = qa_chain({"query": query})

    st.subheader("📊 Risk Analysis")
    st.write(response["result"])

    st.subheader("📄 Sources")
    for doc in response["source_documents"]:
        st.write(doc.page_content[:200])
