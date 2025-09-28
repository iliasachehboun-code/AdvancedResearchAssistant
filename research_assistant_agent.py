import os
import requests
import streamlit as st
from textwrap import dedent

from agno.agent import Agent
from mistralai import Mistral
from agno.models.openai import OpenAIChat
from agno.tools.reasoning import ReasoningTools
from agno.tools.googlesearch import GoogleSearchTools

MISTRAL_API_KEY = ""
SEMANTIC_SCHOLAR_API_KEY = ""
OPENAI_API_KEY = ""

os.environ["MISTRAL_API_KEY"] = MISTRAL_API_KEY
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
if SEMANTIC_SCHOLAR_API_KEY:
    os.environ["SEMANTIC_SCHOLAR_API_KEY"] = SEMANTIC_SCHOLAR_API_KEY

if not MISTRAL_API_KEY or not OPENAI_API_KEY:
    raise RuntimeError(" Ajoute tes clés Mistral et OpenAI directement dans le code avant de lancer.")

client = Mistral(api_key=MISTRAL_API_KEY)

def ocr_pdf(pdf_path: str):
    if not os.path.exists(pdf_path):
        st.error("PDF file not found")
        return

    uploaded_pdf = client.files.upload(
        file={"file_name": pdf_path, "content": open(pdf_path, "rb")},
        purpose="ocr"
    )

    signed_url = client.files.get_signed_url(file_id=uploaded_pdf.id)

    ocr_response = client.ocr.process(
        model="mistral-ocr-latest",
        document={"type": "document_url", "document_url": signed_url.url},
        include_image_base64=True
    )

    os.makedirs("DocumentMarkdown", exist_ok=True)
    with open("DocumentMarkdown/ocr_document.md", "w", encoding="utf-8") as f:
        f.write("\n".join([page.markdown for page in ocr_response.pages]))

def semantic_scholar_search(query: str):
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {"query": query}
    headers = {"x-api-key": SEMANTIC_SCHOLAR_API_KEY} if SEMANTIC_SCHOLAR_API_KEY else {}
    response = requests.get(url, params=params, headers=headers, timeout=30)
    return response.json()

def summary_agent():
    with open("DocumentMarkdown/ocr_document.md", "r", encoding="utf-8") as f:
        doc_text = f.read()

    return Agent(
        name="Summary Agent",
        model=OpenAIChat(id='gpt-4o-mini'),
        instructions=dedent(f"""
        You are a summary agent designed to summarize the document.

        Document content:
        {doc_text}

        Please summarize the document in plain English. Focus on the paper's
        objective, methodology, and key findings.
        """),
    )


def agent_setup():
    with open("DocumentMarkdown/ocr_document.md", "r", encoding="utf-8") as f:
        doc_text = f.read()

    return Agent(
        name="Research Agent",
        model=OpenAIChat(id='gpt-4o-mini'),
        instructions=dedent(f"""
        You are a research assistant designed to answer questions about this document.

        Document content:
        {doc_text}

        1. When you answer, quote the relevant part of the text.
        2. If the answer cannot be found, say so, then try to look it up
           externally with the provided tools.
        3. Always output in clean markdown and show citations clearly.
        """),
        tools=[ReasoningTools(add_instructions=True), semantic_scholar_search, GoogleSearchTools()],
    )

if __name__ == "__main__":
    if "ocr_done" not in st.session_state:
        st.session_state.ocr_done = False

    st.title(" Advanced Research Assistant")
    uploaded_file = st.file_uploader("Upload your research paper", type=["pdf"])

    if uploaded_file and not st.session_state.ocr_done:
        os.makedirs("DocumentMarkdown", exist_ok=True)
        pdf_path = f"DocumentMarkdown/{uploaded_file.name}"
        with open(pdf_path, "wb") as f:
            f.write(uploaded_file.read())

        with st.spinner("Performing OCR..."):
            ocr_pdf(pdf_path)

        st.success(" OCR completed successfully")
        st.session_state.ocr_done = True
        st.session_state.summary_agent = summary_agent()

        with st.spinner("Generating summary..."):
            summary_response = st.session_state.summary_agent.run("Summarize the document")
            st.markdown(summary_response.content)

        st.session_state.agent = agent_setup()

    if st.session_state.ocr_done:
        user_input = st.text_input("Enter a question: ")
        if st.button("Submit"):
            with st.spinner("Generating response..."):
                response = st.session_state.agent.run(user_input)
                st.markdown(response.content)
            st.success("Response generated successfully")
