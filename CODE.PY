#creating steps
#+=====import documents doc.loader
#====splittings chunking
#=====embedding
#====storing vector database chroma
#==================================================
#importing libaraies
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.chat_models import ChatLlamaCpp
from langchain_core.messages import SystemMessage,AIMessage,HumanMessage
from langchain_core.prompts import ChatPromptTemplate

data = PyPDFLoader("machine_learning_20_pages (1).pdf")

docs = data.load()

print(len(docs))
print(docs[0].page_content)
#creating chunking
splitter=RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=50
)
chunks=splitter.split_documents(docs)
#embedding
embedding=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2",)
#vector store db
vectorstore=Chroma.from_documents(
    documents=chunks,
    embedding=embedding,
    persist_directory="chroma_db")
#RETRIEVERS
mmr_retriever=vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs=({"k":3})
)
mmr_docs=mmr_retriever.invoke("what is ml?")
for doc in mmr_docs:
    print(doc.page_content)
model = ChatLlamaCpp(
    model_path=r"C:\Users\User\Downloads\tinyllama-1.1b-chat-v1.0.Q2_K.gguf",
    temperature=0.7,
    max_tokens=200,
    n_ctx=2048,
    verbose=False)
#prompt
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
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
    ]
)

print("Rag system created ")

print("press 0 to exit ")

while True:
    query = input("You : ")
    if query == "0":
        break 
    
    docs = mmr_retriever.invoke(query)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )
    
    final_prompt = prompt.invoke({
        "context" :context,
        "question": query
    })
    
    response = model.invoke(final_prompt)

    print(f"\n AI: {response.content}")
