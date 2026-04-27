import streamlit as st
import os
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 🔐 API KEY (set in environment variable)
OPENAI_API_KEY = ""

st.set_page_config(page_title="AI PDF Chatbot", layout="wide")
st.header("📄 AI Multi-PDF Chatbot")

# 🧠 Session memory
if "messages" not in st.session_state:
    st.session_state.messages = []

# 📂 Sidebar upload
with st.sidebar:
    st.title("📁 Upload Documents")
    files = st.file_uploader(
        "Upload PDFs",
        type="pdf",
        accept_multiple_files=True
    )

# 🚀 Process PDFs
if files:
    with st.spinner("Processing PDFs..."):

        documents = []
        metadatas = []

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150
        )

        # ✅ Extract text + keep file name
        for file in files:
            pdf_reader = PdfReader(file)
            filename = file.name

            for page_num, page in enumerate(pdf_reader.pages):
                page_text = page.extract_text()

                if page_text:
                    chunks = text_splitter.split_text(page_text)

                    for chunk in chunks:
                        documents.append(chunk)
                        metadatas.append({
                            "source": filename,
                            "page": page_num + 1
                        })

        if not documents:
            st.error("No readable content found in PDFs")
            st.stop()

        # 🔍 Embeddings
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=OPENAI_API_KEY
        )

        # 🧠 Vector DB (persistent)
        vector_store = Chroma.from_texts(
            documents,
            embeddings,
            metadatas=metadatas,
            persist_directory="./db"
        )

        retriever = vector_store.as_retriever(search_kwargs={"k": 6})

        # 🤖 LLM
        llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0,
            openai_api_key=OPENAI_API_KEY
        )

        # 🧾 Prompt
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Answer ONLY from the given context.\n"
             "If not found, say: 'I can only answer from the uploaded PDFs.'\n\n"
             "Context:\n{context}"),
            ("human", "{question}")
        ])

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        chain = (
            {"context": retriever | format_docs, "question": lambda x: x}
            | prompt
            | llm
            | StrOutputParser()
        )

        # 💬 Chat input
        user_question = st.chat_input("Ask something about your PDFs...")

        if user_question:
            with st.spinner("Thinking..."):

                docs = retriever.invoke(user_question)
                context = format_docs(docs)
                response = chain.invoke(user_question)

                # Save chat
                st.session_state.messages.append(("user", user_question))
                st.session_state.messages.append(("bot", response))

        # 🧾 Show chat history
        for role, msg in st.session_state.messages:
            if role == "user":
                st.chat_message("user").write(msg)
            else:
                st.chat_message("assistant").write(msg)

        # 📄 Show sources
        if user_question:
            st.subheader("📄 Sources")
            for doc in docs:
                st.write(f"📄 {doc.metadata['source']} | Page {doc.metadata['page']}")
                st.write(doc.page_content[:200] + "...")