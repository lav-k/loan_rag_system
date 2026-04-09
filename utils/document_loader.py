from langchain_community.document_loaders import TextLoader, CSVLoader
import os

def load_documents():
    docs = []
    for folder in ["data/policies", "data/regulations"]:
        for file in os.listdir(folder):
            loader = TextLoader(os.path.join(folder, file))
            docs.extend(loader.load())

    loader = CSVLoader("data/past_cases/loan_cases.csv")
    docs.extend(loader.load())

    return docs
