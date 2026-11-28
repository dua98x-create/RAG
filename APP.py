
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.chat_models import ChatLlamaCpp
from langchain_core.prompts import ChatPromptTemplate

import tempfile
import os

# Page configuration
st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📚")

st.title("📚 PDF RAG Chatbot")
st.write("Upload your PDF and ask questions from its content.")

# Session state
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "model" not in st.session_state:
    st.session_state.model = None

# Upload PDF
uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

if uploaded_file is not None:

    if st.button("Process PDF"):

        with st.spinner("Loading PDF..."):

            # Save uploaded PDF temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp:
                temp.write(uploaded_file.getvalue())
                pdf_path = temp.name

            # Load documents
            loader = PyPDFLoader(pdf_path)
            docs = loader.load()

            st.write(f"Total pages: {len(docs)}")

            # Chunking
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=100
            )

            chunks = splitter.split_documents(docs)

            st.write(f"Total chunks: {len(chunks)}")

            # Embeddings
            embedding = HuggingFaceEmbeddings(
                model_name="all-MiniLM-L6-v2"
            )

            # Chroma vector database
            vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=embedding,
                persist_directory=None
            )

            st.session_state.vectorstore = vectorstore

            # Load TinyLlama
            model = ChatLlamaCpp(
                model_path=r"C:\Users\User\Downloads\tinyllama-1.1b-chat-v1.0.Q2_K.gguf",
                temperature=0.7,
                max_tokens=200,
                n_ctx=2048,
                verbose=False
            )

            st.session_state.model = model

            os.unlink(pdf_path)

            st.success("PDF processed successfully!")

# Chat section
if st.session_state.vectorstore is not None:

    st.subheader("Ask Questions")

    query = st.text_input("Enter your question:")

    if st.button("Ask") and query:

        with st.spinner("Finding answer..."):

            # MMR Retriever
            retriever = st.session_state.vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={"k": 3}
            )

            docs = retriever.invoke(query)

            # Context
            context = "\n\n".join(
                [doc.page_content for doc in docs]
            )

            # Prompt
            prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    """You are a helpful AI assistant.
                    Use ONLY the provided context to answer.
                    If the answer is not present, say:
                    I could not find the answer in the document."""
                ),
                (
                    "human",
                    """Context:
                    {context}

                    Question:
                    {question}"""
                )
            ])

            # RAG chain
            rag_chain = prompt | st.session_state.model

            response = rag_chain.invoke({
                "context": context,
                "question": query
            })

            st.subheader("Answer")
            st.write(response.content)

            with st.expander("View Retrieved Context"):
                for i, doc in enumerate(docs):
                    st.write(f"Chunk {i+1}")
                    st.write(doc.page_content)
                    st.divider()
