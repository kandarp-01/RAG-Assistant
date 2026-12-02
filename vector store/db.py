from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from dotenv import load_dotenv

load_dotenv()

from langchain_core.documents import Document

docs=[
    Document(page_content="Python is widely used in AI.",metadata={"source":"AI_book"}),
    Document(page_content="Pandas is used for DA in python.",metadata={"source":"DataScience_book"}),
    Document(page_content="Neural networks are used in deep learning.",metadata={"source":"DL_book"})
]

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

vectorstore=Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory="chroma-db"     
)

result=vectorstore.similarity_search("what is used for data analysis?",k=2)
for r in result:
    print(r)