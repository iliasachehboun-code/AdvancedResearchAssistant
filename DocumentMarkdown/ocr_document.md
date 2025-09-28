# A Study on Al-Powered Document Analysis 


#### Abstract

This study explores the use of artificial intelligence techniques, including OCR and large language models, to automatically analyze and summarize research papers. The objective is to reduce the time researchers spend reviewing documents while improving information retrieval accuracy.


## Methodology

Our approach consists of three main steps: 1) OCR processing of scanned PDFs using Mistral OCR, 2) building a vector database of extracted markdown content, 3) answering user queries through a GPT-4o-mini powered agent with external search fallback using Semantic Scholar API.

## Key Findings

The system successfully produced accurate summaries of academic papers and was able to answer $87 \%$ of factual user questions correctly without hallucination. Fallback to external sources improved coverage by $10 \%$.