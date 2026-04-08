from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import validators
from langchain_ollama import OllamaLLM
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from functools import lru_cache


app = FastAPI(title="URL Summarizer API", version="1.0.0")


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"detail": str(exc)}
    )


class URLRequest(BaseModel):
    url: str


@lru_cache(maxsize=1)
def load_llm():
    return OllamaLLM(
        model="gemma3:1b",
        temperature=0.1,
        num_predict=300,
        num_ctx=2048,
    )


def get_loader(url: str):
    if "youtube.com" in url or "youtu.be" in url:
        return YoutubeLoader.from_youtube_url(
            url,
            add_video_info=False,
            language=["en", "en-US", "hi", "te", "ta", "kn", "ml", "bn", "mr", "gu"],
        )
    else:
        return UnstructuredURLLoader(
            [url],
            ssl_verify=False,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
            },
        )


@app.get("/")
def root():
    return {"message": "URL Summarizer API is running"}


@app.post("/summarize")
def summarize(request: URLRequest):
    url = request.url

    if not validators.url(url):
        raise HTTPException(status_code=400, detail="Invalid URL")

    try:
        # Load content
        loader = get_loader(url)
        data = loader.load()

        if not data:
            raise HTTPException(status_code=422, detail="Could not extract content from URL")

        # Split into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=3000,
            chunk_overlap=100,
        )
        docs = text_splitter.split_documents(data)
        docs = docs[:3]

        # prompt
        prompt = PromptTemplate(
            template="Summarize the following content clearly in 150 words:\n{text}",
            input_variables=["text"],
        )

        # Summarize
        llm = load_llm()
        chain = load_summarize_chain(llm, chain_type="stuff", prompt=prompt)
        result = chain.invoke(docs)

        # Return response
        return {
            "url": url,
            "summary": result["output_text"]
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    



