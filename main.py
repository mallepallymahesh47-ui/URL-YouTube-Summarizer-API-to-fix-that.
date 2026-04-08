import streamlit as st
import os
import validators
from langchain_ollama import OllamaLLM
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

@st.cache_resource
def load_llm():
    return OllamaLLM(model="gemma3:1b", temperature=0.1, num_predict=300)



st.set_page_config(page_title="URL Summarizer", page_icon="🔎")
st.title("🔎 YouTube / Website Summarizer")

url = st.text_input("Enter URL to summarize...")

template = """
Based on the content below, provide a clear and concise summary in 200 words in quick time, but dont include 200 words while provideing answer.
Make sure provide the summery in points or based on short paragraphs
Content: {text}
"""

prompt = PromptTemplate(template=template, input_variables=["text"])

if st.button("Summarize"):

    if not url:
        st.error("Please provide a URL")
        st.stop()

    if not validators.url(url):
        st.error("Please enter a valid URL")
        st.stop()

    try:
        with st.spinner("Loading content..."):
            if "youtube.com" in url or "youtu.be" in url:
                loader = YoutubeLoader.from_youtube_url(url, add_video_info=False, language=["en", "en-US", "hi", "te", "ta", "kn", "ml", "bn", "mr", "gu"])
            else:
                loader = UnstructuredURLLoader([url],ssl_verify=False, headers={"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"})

            data = loader.load()
            if not data:
                st.error("Could not extract content from this URL.")
                st.stop()

            docs=RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100).split_documents(data)
            docs=docs[:3] # sending last 3 chunks

        with st.spinner("Summarizing..."):
            llm=load_llm()
            chain = load_summarize_chain(llm, chain_type="stuff", prompt=prompt)

            placeholder = st.empty()
            full_response = ""
            for chunk in chain.stream(docs):
                token = chunk.get("output_text", "")
                full_response += chunk.get("output_text", "")
                placeholder.markdown(full_response)

    except Exception as e:
        st.exception(e)
    