import os
import time
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import UnstructuredExcelLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

st.set_page_config(page_title="Q&A with Gemini AI", layout="centered")
st.title(" Q&A with Gemini AI")

if not GOOGLE_API_KEY:
    st.error("Google API key not found in .env")
    st.stop()

# Session state
if "uploaded_file_path" not in st.session_state:
    st.session_state.uploaded_file_path = None

uploaded_file = st.file_uploader("Upload Excel file", type=["xls", "xlsx"])
if uploaded_file:
    file_path = f"./uploaded_{uploaded_file.name}"
    with open(file_path, "wb") as f:
        f.write(uploaded_file.read())
    st.session_state.uploaded_file_path = file_path
    st.success("File uploaded. Now ask your question.")

question = st.text_input("Ask your question about the Excel file")

if st.button("Ask") and st.session_state.uploaded_file_path and question:
    try:
        with st.spinner("Processing and answering..."):

            # Load Excel and split
            loader = UnstructuredExcelLoader(st.session_state.uploaded_file_path, mode="elements")
            docs = loader.load()

            splitter = CharacterTextSplitter(chunk_size=300, chunk_overlap=50)
            texts = []
            for doc in docs:
                texts.extend(splitter.split_text(doc.page_content))
            texts = texts[:50]  # limit to first 100 chunks

            embeddings = GoogleGenerativeAIEmbeddings(
                model="models/gemini-embedding-001",
                google_api_key=GOOGLE_API_KEY
            )

            vectordb = Chroma(embedding_function=embeddings)
            max_chunk_size = 1000
            batch_size = 10

            texts = [t[:max_chunk_size] for t in texts[:100]]  # trim size + limit count

            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                vectordb.add_texts(batch)



            retriever = vectordb.as_retriever(search_kwargs={"k": 5})

            llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-pro",
                google_api_key=GOOGLE_API_KEY
            )

            qa = RetrievalQA.from_chain_type(
                llm=llm, retriever=retriever, chain_type="stuff"
            )

            answer = qa.run(question)
            st.markdown("###Answer:")
            st.write(answer)

    except Exception as e:
        st.error("Something went wrong while answering the question.")
        st.exception(e)
