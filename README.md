# 🤖 Tutor AI: um professor de programação que estuda a documentação (RAG)

> Você entrega uma documentação (site ou PDFs) e ele responde às suas dúvidas com base nela.

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Google%20Gemini-4285F4?style=for-the-badge&logo=google-gemini&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)

O projeto usa **RAG (Retrieval-Augmented Generation)**: o texto da documentação é dividido em pedaços,
transformado em vetores (embeddings) e guardado num índice FAISS local. A cada pergunta, os 4 trechos
mais parecidos vão para o Gemini junto com a pergunta, e o prompt manda responder só com base nesse
contexto (e dizer que não sabe quando a resposta não está lá). Isso reduz as respostas inventadas.

## O que ele faz

- **Aprende por URL:** baixa e lê a página da documentação (`WebBaseLoader`).
- **Aprende por PDF:** aceita vários PDFs de uma vez.
- **Memória entre sessões:** cada assunto aprendido fica salvo em `faiss_db/` e pode ser carregado de novo
  depois, sem processar a documentação outra vez.
- **Chat:** histórico da conversa na tela, respostas curtas e com exemplos de código quando ajudam.

## Como rodar

Pré-requisitos: Python 3.10+ e uma chave de API do Gemini ([aistudio.google.com](https://aistudio.google.com/)).

```bash
git clone https://github.com/demorojao/tutor_dev.git
cd tutor_dev
python -m venv venv
.\venv\Scripts\activate      # Windows (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```

Copie o `.env.example` para `.env` e coloque a sua chave:

```env
GOOGLE_API_KEY=sua_chave_aqui
# Opcional: modelos do Gemini (padrões abaixo)
# GEMINI_MODEL=gemini-3.6-flash
# GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001
```

```bash
streamlit run app.py
```

> Se você trocar o modelo de embeddings, apague a pasta `faiss_db/`: um índice criado com um modelo não
> serve para outro.

## Arquitetura

1. **Interface (`app.py`):** Streamlit com abas para ensinar por URL ou por PDF, seletor dos assuntos já
   aprendidos e o chat.
2. **Backend RAG (`backend.py`):**
   - **Loader:** extrai o texto da URL ou dos PDFs;
   - **Splitter:** divide em pedaços de 1.000 caracteres com 200 de sobreposição;
   - **Vector store:** gera os embeddings e salva o índice FAISS em disco;
   - **Chain (LCEL):** busca os 4 trechos mais relevantes e monta o prompt para o Gemini.

## Próximos passos

- [ ] Mostrar de qual trecho ou página veio cada resposta.
- [ ] Testes automatizados para o backend.

---

Feito por [João Vitor Joukoski](https://github.com/demorojao).
