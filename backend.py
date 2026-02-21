import os
from langchain_community.document_loaders import WebBaseLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

# We will let the user define the collection name usually based on the URL
PERSIST_DIRECTORY = "./faiss_db"

def init_llm(model_name="gemini-1.5-flash", temperature=0.2):
    """Initializes the LLM."""
    if not os.getenv("GOOGLE_API_KEY"):
         raise ValueError("GOOGLE_API_KEY environment variable not found. Please set it in a .env file.")
    return ChatGoogleGenerativeAI(model=model_name, temperature=temperature)

def list_existing_brains():
    """Returns a list of folder names in the PERSIST_DIRECTORY."""
    if not os.path.exists(PERSIST_DIRECTORY):
        return []
    return [d for d in os.listdir(PERSIST_DIRECTORY) if os.path.isdir(os.path.join(PERSIST_DIRECTORY, d))]

def ingest_url(url: str, collection_name: str):
    """
    Loads text from a URL, splits it into chunks, and stores it in FAISS.
    """
    print(f"Loading content from: {url}...")
    try:
        loader = WebBaseLoader(url)
        docs = loader.load()
    except Exception as e:
        raise Exception(f"Failed to load URL: {e}")

    print("Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True 
    )
    splits = text_splitter.split_documents(docs)

    print("Creating embeddings and storing in Vector Database...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    
    # Store in FAISS
    vectorstore = FAISS.from_documents(
        documents=splits,
        embedding=embeddings
    )
    # Save locally
    save_path = os.path.join(PERSIST_DIRECTORY, collection_name)
    vectorstore.save_local(save_path)
    
    return vectorstore

def ingest_pdfs(pdf_paths: list, collection_name: str):
    """
    Loads text from multiple PDFs, splits into chunks, and stores in FAISS.
    """
    all_docs = []
    for path in pdf_paths:
        print(f"Loading PDF: {path}...")
        loader = PyPDFLoader(path)
        all_docs.extend(loader.load())
    
    print("Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True 
    )
    splits = text_splitter.split_documents(all_docs)

    print("Creating embeddings and storing in Vector Database...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    
    vectorstore = FAISS.from_documents(
        documents=splits,
        embedding=embeddings
    )
    save_path = os.path.join(PERSIST_DIRECTORY, collection_name)
    vectorstore.save_local(save_path)
    
    return vectorstore

def get_vectorstore(collection_name: str):
    """Retrieves an existing vectorstore for a given collection."""
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    save_path = os.path.join(PERSIST_DIRECTORY, collection_name)
    # allow_dangerous_deserialization is required for loading local FAISS pickels
    vectorstore = FAISS.load_local(save_path, embeddings, allow_dangerous_deserialization=True)
    return vectorstore

def format_docs(docs):
    """Helper to format documents for the prompt."""
    return "\n\n".join(doc.page_content for doc in docs)

def get_rag_chain(vectorstore):
    """
    Sets up the retrieval chain using LCEL.
    """
    llm = init_llm()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # Define the system prompt for the AI Tutor
    template = """You are an expert programming tutor and developer assistant. 
Use the following pieces of retrieved context to answer the question. 
If you don't know the answer based on the context, just say that you don't know, do not hallucinate external information. 
Keep the answer concise, provide code examples if helpful, and directly address the user's doubt.

Context:
{context}

Question: {question}
Answer:"""

    prompt = ChatPromptTemplate.from_template(template)

    # LCEL Chain definition
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain

def ask_question(rag_chain, question: str):
    """Helper to ask a question to the chain."""
    return rag_chain.invoke(question)
