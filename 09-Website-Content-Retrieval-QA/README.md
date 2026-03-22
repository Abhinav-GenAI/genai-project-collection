# Project 09: Website Content Retrieval Q&A

## Overview
A specialized RAG application designed to scrape, index, and answer questions based on the content of any provided website URL.

## Key Features
- **Web Scraping**: Custom logic to crawl and extract clean text from web pages.
- **Dynamic Context**: Indexes website content on-the-fly for immediate Q&A.
- **Grounding**: Ensures answers are directly derived from the website's text.

## Tech Stack
- **Scraping**: BeautifulSoup (BS4) / Playwright
- **Framework**: LangChain
- **LLM**: Gemini / GPT-4o-mini
- **Retrieval**: RecursiveCharacterTextSplitter for optimal chunking.

## Workflow
1. **URL Input**: User provides a target link.
2. **HTML Parsing**: Extract headings and paragraphs.
3. **Indexing**: Store vectors in a temporary FAISS index.
4. **Chat**: User interacts with the website content.
