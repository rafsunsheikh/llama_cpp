# Chat with PDFs on a laptop

A small Streamlit app from 2024. You upload PDFs, ask a question, and Flan-T5 answers from the pages that match. Both models run on your own computer: no API key and no graphics card.

Project page: https://rafsunsheikh.github.io/llama_cpp/

The repo is called `llama_cpp` because it started as notebooks that tried Llama 2 through llama.cpp. Those runs took more than 20 minutes per answer on a laptop, so the app moved to Flan-T5.

## How it works

1. pypdf reads the text of each PDF.
2. A splitter cuts the text into pieces of 1,000 characters (200 overlap).
3. `sentence-transformers/all-MiniLM-L6-v2` turns each piece into numbers, and FAISS finds the 4 pieces closest to your question.
4. `google/flan-t5-base` writes the answer from those pieces, with the chat so far (LangChain `ConversationalRetrievalChain`).

## Run it

Python 3.13 works.

```bash
git clone https://github.com/rafsunsheikh/llama_cpp.git
cd llama_cpp
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run ask_multiple_pdfs.py
```

The first run downloads about 1 GB of models from Hugging Face. Upload a PDF, press Process, then ask.

Options, set as environment variables:

- `LLM_MODEL` (default `google/flan-t5-base`), for example `google/flan-t5-large`.
- `EMBED_MODEL` (default `sentence-transformers/all-MiniLM-L6-v2`).

`transformers` is held below version 5, because version 5 removed the text-to-text pipeline this app uses.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q                       # fast tests, no model download
RUN_MODEL_TESTS=1 pytest -q     # also runs one real question through the models
```

In December 2026 on an Apple silicon Mac: 6 passed and 1 skipped in under a second; with `RUN_MODEL_TESTS=1`, 7 passed in about 19 seconds.

## What to expect

A real run on the sample paper in `data/` (19 pages, 72 pieces):

| Question | Answer | Right? |
|---|---|---|
| Which journal published this article? | Fahd and Miah Journal of Big Data (2023) 10:159 | Yes |
| What research method does the paper use? | DSR methodology from IS and Design based research (DBR) methodology | Yes |
| What does the paper try to predict? | BDAS as a DSR artefact | No |
| Who are the authors? | Text from the reference list | No |
| What is the capital of France? | Provence-Alpes-Côte-d'Azur | No |

Short facts printed on the page come back well. Questions that need the whole paper, or knowledge outside it, do not.

## Other files

- `llama_cpp_script.py`: a short llama.cpp test. Set `LLAMA_MODEL_PATH` to any GGUF file. It ran with Qwen2.5-0.5B-Instruct (Q4_K_M) through `llama-cpp-python` (in `requirements-dev.txt`).
- The notebooks are the 2024 experiments. They were not run again: they need a Llama 2 7B GGUF file, local model folders, a Hugging Face token or an OpenAI key.

## Related projects

- [Chat with your PDFs](https://rafsunsheikh.github.io/chat_with_multiple_docs/) calls Mistral-7B over the internet with a token.
- [Document chat with LlamaCPP](https://rafsunsheikh.github.io/learning_llm/) reads one text file with a chat model in llama.cpp.
- This one keeps everything local and uses Flan-T5.

## Credits

- App layout and chat templates follow Alejandro AO's tutorial [ask-multiple-pdfs](https://github.com/alejandro-ao/ask-multiple-pdfs).
- Sample PDF: Kiran Fahd and Shah J. Miah, "Designing and evaluating a big data analytics approach for predicting students' success factors", Journal of Big Data 10, 159 (2023), https://doi.org/10.1186/s40537-023-00835-z, open access under CC BY 4.0.
- Models: [google/flan-t5-base](https://huggingface.co/google/flan-t5-base) (Apache 2.0), [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache 2.0).
- Libraries: Streamlit, LangChain, FAISS, Hugging Face Transformers, sentence-transformers, pypdf, llama-cpp-python.
- Wikipedia text: `faiss/` holds a search index built from the English Wikipedia article "Muhammad Yunus" (https://en.wikipedia.org/wiki/Muhammad_Yunus), by Wikipedia contributors, CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). The index is shared under the same licence.
- Page font: Jost by indestructible type*, SIL Open Font License (`docs/assets/fonts/OFL-Jost.txt`).

## Licence

The code is under the MIT licence (see [LICENSE](LICENSE)). The licence covers the code only. The sample PDF, the models, the Wikipedia text and the font keep their own licences, listed above.
