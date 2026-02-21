import streamlit as st
from backend import ingest_url, get_vectorstore, get_rag_chain, ask_question

# Streamlit App UI Configuration
st.set_page_config(page_title="Tutor AI (RAG)", page_icon="🤖", layout="wide")
st.title("🤖 Tutor de Programação Personalizado")

# Helper to sanitize URL into a collection name
def url_to_collection_name(url):
    return url.replace("https://", "").replace("http://", "").replace("/", "_").replace(".", "_")[:50]

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("Configurações")
    st.write("Insira a URL da documentação que eu devo aprender!")
    
    url_input = st.text_input("URL da Documentação", placeholder="https://docs.python.org/3/")
    
    if st.button("Aprender Documentação"):
        if url_input:
            with st.spinner("Lendo, dividindo e aprendendo a página..."):
                collection = url_to_collection_name(url_input)
                try:
                    ingest_url(url_input, collection)
                    st.session_state["active_collection"] = collection
                    st.success(f"Aprendizado concluído! O Tutor agora domina o assunto de: {url_input}")
                except Exception as e:
                    st.error(f"Erro ao ler a URL: {e}")
        else:
            st.warning("Por favor, insira uma URL válida.")
            
    st.markdown("---")
    st.write("⚠️ **Aviso:** Certifique-se de configurar a variável de ambiente `GOOGLE_API_KEY` num arquivo `.env` na raiz do projeto.")

# --- Chat Interface ---

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("Pergunte algo ao Tutor..."):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Check if a document has been loaded
    if "active_collection" not in st.session_state:
        response = "Por favor, ensine-me algo primeiro fornecendo uma URL na barra lateral!"
        with st.chat_message("assistant"):
            st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})
    else:
        # Generate RAG response
        with st.chat_message("assistant"):
            with st.spinner("Pensando..."):
                try:
                    # Retrieve the vectorstore
                    vectorstore = get_vectorstore(st.session_state["active_collection"])
                    # Create the chain
                    rag_chain = get_rag_chain(vectorstore)
                    # Get response
                    answer = ask_question(rag_chain, prompt)
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as e:
                    st.error(f"Erro ao processar sua pergunta: {e}")
