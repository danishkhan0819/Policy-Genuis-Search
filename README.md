# Policy Genius Search

Policy Genius Search is a local app for asking questions about Penn Mutual PDF documents.

You can type a normal question, like `Tell me about Penn Mutual?`, and the app searches the PDFs, finds the best source text, and gives an answer with file name and page number citations.

The app runs on your computer. It does not need OpenAI, Azure OpenAI, a paid API key, Docker, or a cloud account.

## What The App Does

- Reads PDF and scanned image files from `data/documents` and `data/uploads`.
- Extracts embedded PDF text first, then uses local OCR for scanned pages or images.
- Splits the text into smaller searchable chunks.
- Stores the chunks in a local ChromaDB database.
- Searches using both meaning-based search and keyword matching.
- Gives answers only from the retrieved source text.
- Shows citations with PDF file names and page numbers.
- Says `I could not find this answer in the provided documents.` when the answer is not found.

## Current Documents

The active documents are public Penn Mutual PDFs stored in `data/documents`.

They include:

- Accumulation Whole Life brochure
- Protection Whole Life II brochure
- Versatile Choice Whole Life brochure
- Term Life Advantage bulletin
- Guaranteed Protection UL riders document
- Survivorship Protection VUL prospectus
- 2024 Life Product Portfolio

The synthetic demo PDFs were moved to `data/synthetic_samples`. They are kept for testing, but they are not part of the active Penn Mutual document index unless you copy or generate them again.

## Important Safety Notes

Use only public, approved, or safe demo documents.

Do not upload confidential customer documents, private policy documents, or internal company files unless you have permission.

This app is only a demo. It is not legal, financial, underwriting, tax, or insurance advice. Always check the cited PDF and page before trusting an answer.

## Tech Stack

- Python
- Streamlit
- ChromaDB
- PyMuPDF
- RapidOCR
- Pillow
- Sentence Transformers
- Optional Ollama local LLM

## How Answers Are Generated

The app first retrieves the most relevant PDF chunks.

Retrieval uses:

- Semantic search from local embeddings
- Keyword matching
- File and section matching
- Extra checks for product names, riders, company overview questions, and out-of-scope questions

If Ollama is running, the app can use the local `llama3.2` model to write the final answer.

If Ollama is not running, the app still works. It uses a built-in grounded answer generator that selects the best source sentences from the retrieved chunks.

No paid LLM API is required.

## Install On Windows

Open PowerShell in the `policy-genius-search` folder.

If you are setting up a new virtual environment inside this folder, run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If PowerShell blocks activation scripts, you do not need to activate the environment. You can run Python directly with the `.venv\Scripts\python.exe` path.

If you do want to allow activation, run:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

## Run This App In This Workspace

In this workspace, the virtual environment is one folder above the app folder.

From the `policy-genius-search` folder, run:

```powershell
..\.venv\Scripts\python.exe ingest.py --clear
```

Then start Streamlit:

```powershell
..\.venv\Scripts\python.exe -m streamlit run app.py --server.headless true --browser.gatherUsageStats false
```

Open the local URL shown in the terminal. It is usually:

```text
http://localhost:8501
```

## Run With A Local `.venv` Instead

If your `.venv` is inside the `policy-genius-search` folder, use these commands instead:

```powershell
.\.venv\Scripts\python.exe ingest.py --clear
.\.venv\Scripts\python.exe -m streamlit run app.py --server.headless true --browser.gatherUsageStats false
```

## Daily Use

1. Start the app.
2. Open the Documents page.
3. Add PDFs or scanned images if needed.
4. Click Process Documents if you added or changed documents.
5. Open the Search page.
6. Ask a question.
7. Read the answer and check the cited source pages.

You do not need to run ingestion every time. Run ingestion again only when you add, remove, or change PDFs.

## Uploading Documents

You can upload PDFs or scanned image files from the Documents page.

Uploaded files are saved in `data/uploads`.

If a file with the same name already exists, the app renames the new upload instead of overwriting the old one.

Supported upload types are `pdf`, `png`, `jpg`, `jpeg`, `tif`, `tiff`, and `bmp`.

## OCR For Scanned Documents

OCR runs locally and does not use AWS, Azure, Google Vision, or any paid OCR API.

The app uses normal PyMuPDF text extraction first. If a PDF page has no useful embedded text, the page is rendered as an image and processed with local OCR. Uploaded image files are processed with OCR as single-page documents.

The preferred OCR engine is RapidOCR because it is free and installed through Python dependencies. Tesseract is included as a fallback wrapper if you install the Tesseract desktop app separately.

## Rebuilding The Index

Use this when documents changed or the search index needs a fresh rebuild:

```powershell
..\.venv\Scripts\python.exe ingest.py --clear
```

Or, if your `.venv` is inside this folder:

```powershell
.\.venv\Scripts\python.exe ingest.py --clear
```

## Run Regression Tests

Phase 4 adds regression tests for intent classification, entity extraction, answerability gates, and the core RAG questions from the validation report.

From the `policy-genius-search` folder, run:

```powershell
..\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Or, if your `.venv` is inside this folder:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The end-to-end RAG tests use the local Chroma index. If the index is missing, rebuild it first with `ingest.py --clear`.

## Optional: Use Ollama

Ollama is optional.

If you want local LLM-generated answers, install Ollama and pull the model:

```powershell
ollama pull llama3.2
```

Start Ollama, then use the Search page with `Use Ollama if available` checked.

If Ollama is not installed or not running, the app uses the built-in grounded answer generator.

## API Limits

Normal searching does not call a paid API.

The embedding model runs locally after it is downloaded. ChromaDB is local. Ollama is local if you use it.

The first run may download the `all-MiniLM-L6-v2` embedding model from Hugging Face. After it is cached, normal searches should not keep hitting Hugging Face.

## Good Test Questions

Try these:

```text
Tell me about Penn Mutual?
What is The Penn Mutual Advantage?
What is Penn Mutual's mutuality commitment?
What does Penn Mutual say about financial strength?

What is Accumulation Whole Life?
What are the benefits of Accumulation Whole Life?
Can I take a policy loan from Accumulation Whole Life?

What is Protection Whole Life II?
What is Versatile Choice Whole Life?
What dividend options are available?

What term life products are available?
What is Convertible Term?

What riders are available on Guaranteed Protection UL?
What does the Accelerated Death Benefit Rider do?
What does the Chronic Illness Accelerated Benefit Rider do?
What does the Children's Term Insurance Rider do?

What is Survivorship Protection VUL?
Can I take a policy loan?
What happens if a policy loan is not repaid?
What are variable investment options?

Does this policy cover auto insurance claims?
Can Penn Mutual insure my house against fire?
What is the capital of France?
```

The last three questions should return:

```text
I could not find this answer in the provided documents.
```

## Troubleshooting

No PDFs found:

- Add PDFs to `data/documents` or upload PDFs from the Documents page.

Question returns no answer:

- Make sure documents were processed.
- Ask a question that is answered in the PDFs.
- Open the debug section on the Search page to see which chunks were retrieved.

Answer looks wrong:

- Check the cited PDF and page.
- Rebuild the index with `ingest.py --clear`.
- Make sure unrelated or duplicate PDFs are not mixed into `data/documents` or `data/uploads`.

Scanned PDF or image has no text:

- Make sure dependencies from `requirements.txt` are installed.
- The OCR engine works best with clear, high-resolution scans.
- Very blurry, handwritten, or low-contrast scans may still produce incomplete text.

Ollama is not detected:

- This is okay.
- The built-in answer generator still works without Ollama.

Streamlit asks for an email:

- Run Streamlit with:

```powershell
..\.venv\Scripts\python.exe -m streamlit run app.py --server.headless true --browser.gatherUsageStats false
```

Port already in use:

- Stop the old Streamlit terminal, or run Streamlit on another port:

```powershell
..\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502 --server.headless true --browser.gatherUsageStats false
```
