# Policy Genius Search

## Executive Summary

Policy Genius Search is a document intelligence application that lets users upload PDFs and scanned images, ask questions in plain English, and receive answers grounded in the uploaded source material. The app is designed to make policy, product, rider, and reference documents easier to search, understand, and validate.

The key goal is simple: reduce the time spent manually searching through long documents while keeping answers traceable through citations.

## Why This Application Was Created

Insurance and financial product documents often contain dense details spread across multiple pages, tables, riders, disclosures, and footnotes. Users may need quick answers to questions such as issue ages, benefit amounts, eligibility rules, policy features, and exclusions.

Traditional keyword search can find pages, but it does not always answer the user’s question directly. Policy Genius Search was created to bridge that gap by combining document search, OCR, retrieval, and grounded answer generation in one workflow.

## How It Helps Penn Mutual

- Faster document review: Users can ask direct questions instead of manually scanning long PDFs.
- Better source transparency: Answers include citations so users can verify the supporting document text.
- Support for scanned content: OCR allows the app to work with image-based documents and screenshots.
- Lower risk of unsupported answers: The app refuses questions when the answer is not found in the uploaded sources.
- Better advisor and operations support: Product details, rider provisions, amounts, ages, and eligibility information can be located quickly.
- Repeatable workflow: The same upload, process, search, and citation flow can be used across many document types.

## Application Capabilities

- Upload PDF and image files from the Streamlit interface.
- Extract text from normal PDFs.
- Use OCR for scanned images and scanned PDF pages.
- Break documents into searchable chunks.
- Store document chunks in a vector database.
- Search using both semantic meaning and keyword relevance.
- Generate concise answers from retrieved source text.
- Show citations with file name and page number.
- Refuse unrelated or unsupported questions.
- Validate numeric and factual claims against source evidence.

Standard refusal message:

```text
I could not find this answer in the provided documents.
```

## High-Level Architecture

```text
User Upload
   |
   v
Streamlit UI
   |
   v
Document Processing
   |-- PDF text extraction
   |-- OCR for scanned pages/images
   |
   v
Chunking and Metadata
   |
   v
Embeddings and Vector Storage
   |
   v
Hybrid Retrieval
   |-- Semantic search
   |-- Keyword matching
   |-- File/section matching
   |
   v
Grounded Answer Generation
   |
   v
Answer + Source Citations
```

## Processing Workflow

1. The user uploads PDFs or image files on the Documents page.
2. The app saves uploaded files in the application upload folder.
3. The user clicks Process Documents.
4. The app extracts text from each document.
5. If a page or file is image-based, OCR is applied.
6. Extracted text is split into chunks with metadata.
7. Chunks are embedded and stored in ChromaDB.
8. The user asks a question on the Search page.
9. The app retrieves the most relevant chunks.
10. The app generates an answer and displays citations.

## Tech Stack

- Frontend/UI: Streamlit
- Backend language: Python
- PDF extraction: PyMuPDF
- Image processing: Pillow
- OCR engine: RapidOCR with ONNX Runtime
- OCR fallback option: Tesseract wrapper
- Embeddings: Sentence Transformers
- Embedding model: `all-MiniLM-L6-v2`
- Vector database: ChromaDB
- LLM model configured: `llama3.2` through Ollama
- Supporting libraries: NumPy, Requests, Transformers, Torch

## PDF Handling

The app first tries to extract embedded text directly from PDF pages using PyMuPDF. This works well for digitally generated PDFs.

If a page does not contain enough readable embedded text, the page can be rendered as an image and processed through OCR. This allows the same workflow to support both text PDFs and scanned PDFs.

Page numbers, file names, extraction method, and other metadata are preserved so answers can point back to the original source.

## OCR Implementation

OCR is used for uploaded image files and scanned PDF pages.

OCR steps:

- Convert the image to a consistent RGB format.
- Convert to grayscale.
- Apply auto-contrast.
- Upscale smaller images to improve readability.
- Sharpen the image.
- Run RapidOCR.
- Run an alternate OCR pass and merge useful results.
- Store OCR text, confidence, detected lines, regions, and source metadata.

This allows the app to answer questions from screenshots, scanned pages, and image-only documents.

## Chunking Strategy

The app does not search full documents as one large block. Instead, it breaks text into smaller chunks that are easier to retrieve accurately.

Current chunk configuration:

- Chunk size: `900` characters
- Chunk overlap: `150` characters

Why this matters:

- Smaller chunks improve retrieval precision.
- Overlap helps preserve context across chunk boundaries.
- Section-aware chunking helps keep related facts together.
- Rider-style documents are split by rider sections to reduce cross-section confusion.
- OCR pages can be chunked using detected OCR regions when available.

## Search And Retrieval

The app uses a hybrid retrieval approach:

- Semantic search finds text with similar meaning.
- Keyword matching catches exact terms, amounts, names, and phrases.
- File and section matching help keep answers tied to the correct document area.
- Product and rider matching improve insurance-specific questions.
- Out-of-scope checks help identify questions that are not supported by the uploaded documents.

This approach gives better results than keyword search alone, especially when the user asks a question in natural language.

## Answer Generation And Grounding

The app is designed to answer from uploaded source text only. The answer layer uses retrieved chunks and produces a concise response with citations.

Grounding rules:

- Use only retrieved source text.
- Cite factual answers.
- Refuse unsupported questions.
- Avoid unsupported outside knowledge.
- Validate numeric claims against source evidence.
- Keep source citations visible for review.

The configured LLM model for natural-language response generation is:

```text
llama3.2
```

The application also includes deterministic validation logic for high-value facts such as amounts, issue ages, rider names, policy details, and OCR count questions.

## User Experience

The app has three main pages:

- Documents: Upload files, save files, process documents, and rebuild the index.
- Search: Ask questions and view answers, citations, and source text.
- About: General information about the application.

The search result includes:

- Answer text.
- Source citations.
- Matching source chunks.
- File references.
- Page numbers where available.

## Demo Flow

Recommended presentation flow:

1. Open the Streamlit application.
2. Go to the Documents page.
3. Upload an approved PDF or scanned image.
4. Save the uploaded file.
5. Process the document.
6. Confirm that chunks were indexed.
7. Go to the Search page.
8. Ask factual, numeric, and yes/no questions.
9. Show the answer and citation panel.
10. Ask an unrelated question to show correct refusal behavior.

## Example Question Types

The app can support questions such as:

- What is this document about?
- What options or features are available?
- What are the issue ages?
- What amount or limit is listed?
- Is a specific benefit included?
- What does the scanned image say?
- Does the document mention a specific unrelated topic?

When the uploaded source does not contain the answer, the app should refuse rather than guess.

## Security And Data Handling

- The app is intended for approved demo or business documents.
- Uploaded files are processed through the local application workflow.
- The vector index stores searchable chunks and metadata.
- Citations help users verify answers before relying on them.
- Users should continue to follow Penn Mutual document handling and data governance policies.

## What To Highlight During The Demo

- Uploading PDFs and images from the UI.
- OCR support for scanned or image-based files.
- Natural-language search.
- Cited, source-grounded answers.
- Refusal behavior for unsupported questions.
- Numeric grounding for amounts, ages, and limits.
- Transparent source review through the citation panel.

## Future Improvements

Potential enhancements include:

- Multilingual document support and multilingual question answering.
- Support for more file formats, such as Word, Excel, and email exports.
- Side-by-side document comparison.
- User authentication and role-based access.
- Document-level permissions.
- Batch upload and bulk indexing.
- Conversation history across multiple questions.
- Feedback buttons for answer quality.
- Admin dashboard for indexed documents and usage analytics.
- Stronger table extraction for complex product grids.
- Cloud deployment option for broader internal access.
- Integration with enterprise document repositories.
- Automated evaluation reports for new document sets.

## Closing Summary

Policy Genius Search demonstrates how Penn Mutual documents can become easier to search, verify, and understand through a grounded document intelligence workflow. The app combines PDF extraction, OCR, vector search, answer generation, and citations to provide a practical foundation for faster document discovery and safer information retrieval.

