# import os
# from langchain.document_loaders import PandasExcelLoader
# from langchain.text_splitter import CharacterTextSplitter
# from langchain.vectorstores import Chroma
# from langchain.embeddings.google import GoogleGenerativeAIEmbeddings
# from langchain.chains import RetrievalQA
# from langchain.chat_models import ChatGoogleGenerativeAI
# from dotenv import load_dotenv
# import streamlit as st
# import tempfile

# # Load environment variables from .env file if present
# load_dotenv()

# # Ensure your Google Gemini API key is set as an environment variable named GOOGLE_API_KEY
# GOOGLE_API_KEY = os.getenv("AIzaSyBQXkWWUx8EwE2rCsS-dypzwzBhbKJKigc")
# if not GOOGLE_API_KEY:
#     st.error("Google API key not found! Please set it in your environment variables as GOOGLE_API_KEY.")
#     st.stop()

# st.title("Excel Q&A with Gemini AI & LangChain")

# uploaded_file = st.file_uploader("Upload an Excel file", type=["xls", "xlsx"])

# if uploaded_file is not None:
#     # Save uploaded file temporarily
#     with tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx") as tmp:
#         tmp.write(uploaded_file.read())
#         tmp_path = tmp.name

#     st.success("Excel file uploaded successfully.")

#     # Load Excel file as documents using PandasExcelLoader
#     loader = PandasExcelLoader(tmp_path)
#     documents = loader.load()

#     # Split documents into chunks for embeddings
#     text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=50)
#     texts = []
#     for doc in documents:
#         texts.extend(text_splitter.split_text(doc.page_content))

#     # Create embeddings using Google Gemini embeddings model
#     embeddings = GoogleGenerativeAIEmbeddings(google_api_key=GOOGLE_API_KEY)

#     # Build vectorstore from the texts and embeddings
#     vectordb = Chroma.from_texts(texts, embedding=embeddings)
#     retriever = vectordb.as_retriever()

#     # Instantiate Gemini chat model
#     chat_llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro")

#     # Build RetrievalQA chain
#     qa_chain = RetrievalQA.from_chain_type(llm=chat_llm, chain_type="stuff", retriever=retriever)

#     # Input box for user question
#     question = st.text_input("Ask a question about the Excel data:")

#     if question:
#         with st.spinner("Generating answer..."):
#             answer = qa_chain.run(question)
#         st.markdown("### Answer:")
#         st.write(answer)
import os
import time
import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import UnstructuredExcelLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA

# Load environment variables from .env file
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

st.set_page_config(page_title="Excel Q&A with Google Gemini & LangChain")
st.title("📊 Universal Excel Q&A with Gemini AI & LangChain")

if not GOOGLE_API_KEY:
    st.error("❌ Google API key not found! Please set 'GOOGLE_API_KEY' in your environment variables.")
    st.stop()

@st.cache_resource(show_spinner=False)
def build_vectordb_and_qa_chain(file_path: str, google_api_key: str):
    loader = UnstructuredExcelLoader(file_path, mode="elements")
    documents = loader.load()

    text_splitter = CharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    texts = []
    for doc in documents:
        texts.extend(text_splitter.split_text(doc.page_content))

    max_chunk_length = 1500
    filtered_texts = [
        t if len(t) <= max_chunk_length else t[:max_chunk_length] for t in texts
    ]

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=google_api_key,
    )

    batch_size = 2

    def embed_with_retry(embed_model, batch_texts, retries=3, delay=5):
        for attempt in range(retries):
            try:
                return embed_model.embed_documents(batch_texts)
            except Exception as e:
                if attempt < retries - 1:
                    time.sleep(delay)
                else:
                    raise e

    all_embeddings = []
    for i in range(0, len(filtered_texts), batch_size):
        batch_texts = filtered_texts[i: i + batch_size]
        batch_embeds = embed_with_retry(embeddings, batch_texts)
        all_embeddings.extend(batch_embeds)

    vectordb = Chroma(embedding_function=embeddings)
    vectordb.add_texts(filtered_texts, embedding=all_embeddings)

    retriever = vectordb.as_retriever(search_kwargs={"k": 5})

    chat_llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-pro", google_api_key=google_api_key
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=chat_llm, chain_type="stuff", retriever=retriever
    )

    return qa_chain


# Session state initialization
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "tmp_path" not in st.session_state:
    st.session_state.tmp_path = None

# File upload
uploaded_file = st.file_uploader("📁 Upload an Excel file", type=["xls", "xlsx"])

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx") as tmp_file:
        tmp_file.write(uploaded_file.read())
        st.session_state.tmp_path = tmp_file.name
    st.success("✅ File uploaded. Now type your question below.")

# Question input (visible only after upload)
if st.session_state.tmp_path:
    question = st.text_input("❓ Ask your question about the uploaded Excel data:")
    if st.button("Ask"):
        st.info("⏳ Processing file and generating answer...")

        try:
            if st.session_state.qa_chain is None:
                st.session_state.qa_chain = build_vectordb_and_qa_chain(st.session_state.tmp_path, GOOGLE_API_KEY)

            answer = st.session_state.qa_chain.run(question)
            st.markdown("### ✅ Answer:")
            st.write(answer)
        except Exception as e:
            st.error("❌ Failed to generate answer.")
            st.exception(e)
