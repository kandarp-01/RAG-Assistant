from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

vectorstore=Chroma(persist_directory="chroma_db",
                   embedding_function=embeddings)

retriever=vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":4,
        "fetch_k":10,
        "lambda_mult":0.5
    }
)

llm=ChatGroq(model='openai/gpt-oss-120b')


prompt=ChatPromptTemplate.from_messages([
    ("system",'''you are an helpful AI assistant.
    use only the provided context to answer the question.

    If the answer is not present in the context,
    say: "I could not find the relavant answer in the document."
    '''),
    ("human",'''Context:
    {context}
    Question:
    {question}
''')
])

print("Rag system is created")
print("Exit: 0")

while True:
    query=input("You: ")
    if query=="0":
        break

    docs=retriever.invoke(query)

    context = "\n\n".join([doc.page_content for doc in docs])

    final_prompt =prompt.invoke({
        "context": context,
        "question":query
    })

    response=llm.invoke(final_prompt)
    print(f"\nAI: {response.content}")

