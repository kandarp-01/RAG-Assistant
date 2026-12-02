
import os
import tempfile
import streamlit as st

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# -------------------- Page Configuration --------------------

st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 RAG Document Assistant")
st.caption("Upload PDF documents and ask questions about their content.")

# -------------------- Embeddings --------------------

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


embeddings = load_embeddings()

# -------------------- Vector Store --------------------

vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)

# -------------------- LLM --------------------

llm = ChatGroq(model="openai/gpt-oss-120b")

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a helpful AI assistant.
        Use only the provided context to answer the question.
        If the answer is not present in the context,
        say: "I could not find the relevant answer in the document."
        """
    ),
    (
        "human",
        """Context:
        {context}

        Question:
        {question}
        """
    )
])

# -------------------- Sidebar: Upload PDFs --------------------

with st.sidebar:
    st.header("Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Process Documents", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one PDF.")
        else:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            total_chunks = 0

            try:
                with st.spinner("Processing and indexing documents..."):
                    for uploaded_file in uploaded_files:
                        temp_path = None

                        try:
                            with tempfile.NamedTemporaryFile(
                                delete=False,
                                suffix=".pdf"
                            ) as temp_file:
                                temp_file.write(uploaded_file.getvalue())
                                temp_path = temp_file.name

                            loader = PyPDFLoader(temp_path)
                            documents = loader.load()

                            chunks = splitter.split_documents(documents)

                            if chunks:
                                vectorstore.add_documents(chunks)
                                total_chunks += len(chunks)

                        finally:
                            if temp_path and os.path.exists(temp_path):
                                os.remove(temp_path)

                if total_chunks:
                    st.success(
                        f"Successfully indexed {total_chunks} chunks."
                    )
                else:
                    st.warning(
                        "No text chunks were extracted from the uploaded PDFs."
                    )

            except Exception as e:
                st.error(f"Error processing documents: {e}")

    st.divider()
    st.caption("PDFs are split into chunks and stored in ChromaDB.")

# -------------------- Chat Interface --------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

query = st.chat_input("Ask a question about your documents...")

if query:
    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents and generating answer..."):
                docs = retriever.invoke(query)

                context = "\n\n".join(
                    [doc.page_content for doc in docs]
                )

                final_prompt = prompt.invoke({
                    "context": context,
                    "question": query
                })

                response = llm.invoke(final_prompt)

                answer = response.content

            st.markdown(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as e:
            st.error(f"Error generating answer: {e}")
