# Load the pdf 
# Split into chunks
# Create embeddings 
# Store into chroma db 
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv

load_dotenv()

data=PyPDFLoader("document loaders/deeplearning.pdf")
docs=data.load()


splitter=RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
) 

chunks=splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="chroma_db"
)