# 🤖 Tutor AI: Personalizado & Inteligente (RAG)

> **Transforme qualquer documentação em um professor particular de programação.**

Este projeto utiliza **Retrieval-Augmented Generation (RAG)** para criar um tutor de programação que não apenas conhece as linguagens, mas estuda bibliotecas específicas em tempo real. Diferente de um chat comum, ele baseia suas respostas exclusivamente na documentação fornecida, eliminando alucinações.

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Google%20Gemini-4285F4?style=for-the-badge&logo=google-gemini&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)

---

## 🌟 Diferenciais do Projeto (Tech Highlights)

Para quem está avaliando este código, aqui estão os pontos de destaque técnico:

- **LangChain Expression Language (LCEL):** Implementação robusta e modular do pipeline RAG, garantindo que o fluxo de dados seja transparente e fácil de depurar.
- **Integração com Gemini API:** Uso dos modelos de última geração do Google para geração de texto e embeddings de alta performance.
- **Vetores com FAISS:** Troca estratégica do ChromaDB pelo **FAISS (Facebook AI Similarity Search)** para garantir máxima compatibilidade e leveza no ambiente local, evitando conflitos de dependências comuns em Windows.
- **Web Scraping Inteligente:** Ingestão dinâmica de URLs usando `WebBaseLoader`, permitindo que o tutor aprenda frameworks novos que nem sequer existiam no treinamento original da LLM.

---

## 🚀 Como Rodar o Projeto

### 1. Pré-requisitos
- Python 3.10+
- Uma chave de API do Google Gemini (consiga em [aistudio.google.com](https://aistudio.google.com/))

### 2. Instalação

```bash
# Clone o repositório
git clone https://github.com/seu-usuario/tutor-ai.git
cd tutor-ai

# Crie e ative o ambiente virtual
python -m venv venv
.\venv\Scripts\activate  # No Windows

# Instale as dependências
pip install -r requirements.txt
```

### 3. Configuração
Renomeie o arquivo `.env.example` para `.env` e adicione sua chave:
```env
GOOGLE_API_KEY=sua_chave_aqui
```

### 4. Execução
```bash
streamlit run app.py
```

---

## 🛠️ Arquitetura do Sistema

O projeto é dividido em camadas claras:

1.  **Frontend (`app.py`):** Interface reativa feita com Streamlit, gerenciando histórico de chat e inputs de configuração.
2.  **Backend RAG (`backend.py`):**
    *   **Loader:** Extrai texto de URLs.
    *   **Splitter:** Divide o conteúdo em chunks semânticos para melhor contexto.
    *   **Vector Store:** Salva os chunks indexados no FAISS localmente.
    *   **Chain:** Orquestra a busca de contexto + a resposta da IA.

---

## 📈 Próximos Passos
- [ ] Suporte para upload de múltiplos PDF simultâneos.
- [ ] Interface de "Memória de Longo Prazo" para salvar tutores de diferentes tecnologias.
- [ ] Modo Noturno e customização de interface premium.

---

Criado com ❤️ para o portfólio de um desenvolvedor que não para de aprender.
