import os
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq
from langchain_community.tools.google_serper.tool import GoogleSerperResults
from langchain.agents import initialize_agent, AgentType
from langchain.schema import Document

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)


import os
from dotenv import load_dotenv

load_dotenv()  # <-- this will load your GROQ_API_KEY from .env

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("❌ GROQ_API_KEY not found in environment variables!")


# ==========================================================
# 1️⃣ VECTOR DATABASE SETUP
# ==========================================================
def setup_vector_database(pdf_path="genai-principles.pdf"):
    print("🔧 Setting up vector database...")

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    if os.path.exists("faiss_index"):
        print("📂 Loading existing FAISS index...")
        vector_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    else:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"❌ PDF file '{pdf_path}' not found!")

        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        docs = text_splitter.split_documents(documents)

        vector_db = FAISS.from_documents(docs, embeddings)
        vector_db.save_local("faiss_index")
        print("✅ Vector database created and saved locally.")

    return vector_db

# ==========================================================
# 2️⃣ MULTI-AGENT SETUP (LOCAL + WEB + SYNTHESIZER)
# ==========================================================
def create_agents(vector_db):
    # Initialize Groq LLM
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        max_tokens=500,
        timeout=None,
        max_retries=2,
        api_key=GROQ_API_KEY,
    )

    # Local knowledge agent
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})
    local_qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

    # Web search agent (Google Serper)
    serper_key = os.getenv("SERPER_API_KEY")
    if not serper_key:
        raise ValueError("❌ SERPER_API_KEY not found in environment variables!")

    web_tool = GoogleSerperResults(k=3, serper_api_key=serper_key)
    web_agent = initialize_agent(
        tools=[web_tool],
        llm=llm,
        agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=False
    )

    # Synthesizer agent
    summarizer = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

    return local_qa, web_agent, summarizer

# ==========================================================
# 3️⃣ MAIN AGENTIC RAG LOGIC
# ==========================================================
def agentic_rag(query, local_qa, web_agent, summarizer):
    print(f"\n🧠 Processing query: {query}")

    # Step 1: Local retrieval
    local_ans = local_qa.run(query)

    # Step 2: Web search if local answer is weak
    if not local_ans or "not find" in local_ans.lower() or len(local_ans.split()) < 25:
        print("🌍 Fetching from web sources...")
        web_result = web_agent.invoke({"input": query})
    else:
        web_result = ""

    # Step 3: Combine and synthesize
    combined_context = f"Local answer:\n{local_ans}\n\nWeb info:\n{web_result}"
    final_answer = summarizer.run(
        f"Combine the local and web information below into a single high-quality, factual response:\n\n{combined_context}"
    )

    return final_answer

# ==========================================================
# 4️⃣ MAIN EXECUTION LOOP
# ==========================================================
def main():
    vector_db = setup_vector_database()
    local_qa, web_agent, summarizer = create_agents(vector_db)

    print("\n🚀 Agentic RAG System with Groq LLM is ready!")
    print("Type your queries below. Type 'exit' to quit.\n")

    while True:
        query = input("Enter your query (or 'exit'): ").strip()
        if query.lower() == "exit":
            break

        answer = agentic_rag(query, local_qa, web_agent, summarizer)
        print("\n" + "=" * 90)
        print("✅ Final Answer:\n", answer)
        print("=" * 90 + "\n")

if __name__ == "__main__":
    main()
