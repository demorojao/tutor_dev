import streamlit as st
import os
import tempfile
from backend import ingest_url, ingest_pdfs, get_vectorstore, get_rag_chain, ask_question, list_existing_brains
from dotenv import load_dotenv

load_dotenv()

# --- Page Config ---
st.set_page_config(page_title="Tutor AI (RAG)", page_icon="🤖", layout="wide")

# --- Custom Styling ---
st.markdown("""
    <style>
    .stApp {
        background-color: #0e1117;
        color: #e0e0e0;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #45a049;
        border: 1px solid white;
    }
    .chat-bubble {
        padding: 15px;
        border-radius: 15px;
        margin-bottom: 10px;
        max-width: 80%;
    }
    .user-bubble {
        background-color: #262730;
        margin-left: auto;
        border-bottom-right-radius: 2px;
    }
    .assistant-bubble {
        background-color: #1e1e1e;
        border-bottom-left-radius: 2px;
        border: 1px solid #333;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🤖 Tutor AI: Seu Professor Particular")
st.caption("Aprenda qualquer documentação ou PDF com auxílio de IA via RAG.")

# Helper to sanitize collection names
def sanitize_name(name):
    return name.replace("https://", "").replace("http://", "").replace("/", "_").replace(".", "_").replace(" ", "_")[:50]

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("🧠 Conhecimento")
    
    # Brain Selector (History)
    existing_brains = list_existing_brains()
    st.subheader("Carregar Cérebro Existente")
    if existing_brains:
        selected_brain = st.selectbox("Escolha uma tecnologia já aprendida:", ["Selecione..."] + existing_brains)
        if selected_brain != "Selecione...":
            st.session_state["active_collection"] = selected_brain
            st.success(f"Cérebro '{selected_brain}' carregado!")
    else:
        st.info("Nenhum cérebro salvo ainda.")

    st.markdown("---")
    st.subheader("Ensinar Novo Assunto")
    
    tab_url, tab_pdf = st.tabs(["🔗 URL", "📄 PDF"])
    
    with tab_url:
        url_input = st.text_input("URL da Documentação", placeholder="https://docs.python.org/3/")
        if st.button("Aprender via URL"):
            if url_input:
                with st.spinner("Lendo e indexando site..."):
                    collection = sanitize_name(url_input)
                    try:
                        ingest_url(url_input, collection)
                        st.session_state["active_collection"] = collection
                        st.success("Tutor atualizado via web!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Erro: {e}")
            else:
                st.warning("Insira uma URL.")

    with tab_pdf:
        uploaded_files = st.file_uploader("Upload de PDFs", type="pdf", accept_multiple_files=True)
        pdf_name = st.text_input("Nome deste conhecimento (ex: Pandas_Manual)", placeholder="Pandas_Manual")
        
        if st.button("Aprender via PDFs"):
            if uploaded_files and pdf_name:
                with st.spinner("Processando PDFs..."):
                    collection = sanitize_name(pdf_name)
                    temp_paths = []
                    # Create temporary files
                    for uploaded_file in uploaded_files:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                            tmp.write(uploaded_file.getvalue())
                            temp_paths.append(tmp.name)
                    
                    try:
                        ingest_pdfs(temp_paths, collection)
                        st.session_state["active_collection"] = collection
                        st.success("Tutor atualizado via PDFs!")
                        # Clean up temp files
                        for p in temp_paths:
                             if os.path.exists(p): os.remove(p)
                        st.rerun()
                    except Exception as e:
                        st.error(f"Erro: {e}")
            else:
                st.warning("Faça o upload e dê um nome ao conhecimento.")

    st.markdown("---")
    st.write("🔧 **Status:** " + (f"Conectado ao cérebro: `{st.session_state.active_collection}`" if "active_collection" in st.session_state else "Aguardando conhecimento..."))

# --- Chat Interface ---

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User prompt
if prompt := st.chat_input("Tire sua dúvida técnica..."):
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    if "active_collection" not in st.session_state:
        response = "Oi! Eu sou o seu Tutor AI. Para eu começar a te ajudar, por favor me ensine algo usando a barra lateral (cole um link ou suba um PDF) ou selecione um conhecimento já salvo!"
        with st.chat_message("assistant"):
            st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})
    else:
        with st.chat_message("assistant"):
            with st.spinner("Consultando documentação..."):
                try:
                    vectorstore = get_vectorstore(st.session_state["active_collection"])
                    rag_chain = get_rag_chain(vectorstore)
                    answer = ask_question(rag_chain, prompt)
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as e:
                    st.error(f"Erro ao processar consulta: {e}")
