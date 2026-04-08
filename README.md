# 🔗 URL & YouTube Summarizer API

## 🚀 Overview

Most people spend hours reading long articles or watching entire YouTube videos just to extract a single key insight.

This project solves that problem.

The **URL & YouTube Summarizer API** allows you to input any **website link or YouTube URL** and get a **concise, structured summary in seconds**.

---

## 🎯 Features

- 🔍 Extracts content from:
  - YouTube videos
  - Web articles
- ✨ Generates clean, readable summaries
- ⚡ High-performance API built with FastAPI
- 🧠 Runs locally using Ollama (Gemma3:1b)
- 🛡️ Robust error handling
- 📄 Auto-generated Swagger API documentation
- ✅ Fully tested using Postman

---

## 🏗️ Tech Stack

- Python
- FastAPI
- LangChain
- Ollama (Gemma3:1b)
- Uvicorn

---

## ⚙️ How It Works

1. User provides a URL (YouTube or Website)
2. LangChain loads and processes the content
3. Text is passed to the local LLM (Gemma via Ollama)
4. Model generates a concise summary
5. API returns structured output

---

## 📡 API Endpoint

### POST /summarize

#### Request Body

```json
{
  "url": "https://example.com/article-or-youtube-link"
}
```

#### Response

```json
{
  "summary": "Your generated summary appears here..."
}
```

---

## 🧪 Testing

- Tested end-to-end using Postman
- Handles invalid URLs, unsupported content, and empty inputs




