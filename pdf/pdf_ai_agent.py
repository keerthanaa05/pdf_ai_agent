import os
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA

# Set your API key here or in environment variables before running
os.environ["GOOGLE_API_KEY"] = "AIzaSyAEurs-MOlY04ODXAGDWwnONogXo3UX56k"

st.title("PDF Q&A using Google Gemini and LangChain")

uploaded_file = st.file_uploader("Upload your PDF file", type=["pdf"])

if uploaded_file is not None:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Load and split PDF
    loader = PyPDFLoader("temp.pdf")
    documents = loader.load_and_split()

    # Create embeddings and vector store
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vectorstore = FAISS.from_documents(documents, embeddings)

    # Set up Gemini LLM
    llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-pro", temperature=0)

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        return_source_documents=True,
    )

    question = st.text_input("Ask your question about the PDF")

    # Add a submit button to trigger the query
    if st.button("Submit") and question:
        with st.spinner("Generating answer..."):
            result = qa_chain({"query": question})

        st.write("Answer:")
        st.write(result["result"])

        # Optional: show source documents/pages if needed
        show_sources = st.checkbox("Show source snippets")
        if show_sources:
            for doc in result["source_documents"]:
                st.write("---")
                st.write(doc.page_content[:500])  # Preview snippet
