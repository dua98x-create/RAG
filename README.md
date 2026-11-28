# RAG
# PDF RAG Chatbot

A PDF-based Question Answering application built using Retrieval-Augmented Generation (RAG). The application allows users to upload PDF documents and ask questions based on their content. It retrieves relevant information from the documents and generates answers using a locally running language model.

## Features

- Upload PDF documents through a Streamlit interface.
- Extract text from PDF files.
- Split documents into smaller chunks.
- Generate embeddings using HuggingFace Sentence Transformers.
- Store document embeddings in ChromaDB.
- Retrieve relevant information using MMR search.
- Generate answers using the TinyLlama language model.
- Run the language model locally without requiring a paid API.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | Web application interface |
| LangChain | RAG pipeline development |
| PyPDF | PDF text extraction |
| HuggingFace | Text embeddings |
| Sentence Transformers | Embedding model |
| ChromaDB | Vector database |
| TinyLlama | Local language model |

## Project Workflow

1. Upload a PDF document.
2. Extract text using PyPDFLoader.
3. Split the extracted text into chunks.
4. Generate embeddings using HuggingFace.
5. Store embeddings in ChromaDB.
6. Retrieve relevant chunks using MMR retrieval.
7. Send the retrieved context and user question to TinyLlama.
8. Generate an answer based on the document content.

## Project Structure

```text
PDF-RAG-CHATBOT/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/your-username/PDF-RAG-CHATBOT.git
```

### 2. Navigate to the project directory

```bash
cd PDF-RAG-CHATBOT
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

```powershell
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Download the language model

Download a compatible TinyLlama GGUF model and configure its path in the application.

### 7. Run the application

```bash
streamlit run app.py
```

Open the local URL provided by Streamlit in your browser.

## Models Used

**Embedding Model:** 
`sentence-transformers/all-MiniLM-L6-v2`

**Language Model:** 
TinyLlama 1.1B Chat (GGUF format)

## Concepts Implemented

- Retrieval-Augmented Generation (RAG)
- Natural Language Processing
- Text Embeddings
- Semantic Search
- Vector Databases
- Maximum Marginal Relevance (MMR)
- Large Language Models

## Project Objective

The objective of this project is to build a document-based question-answering system by combining document processing, semantic search, vector databases, and locally running language models.

## Author

Your Name

GitHub: https://github.com/dua98x-create

