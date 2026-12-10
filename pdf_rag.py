"""The steps behind the "Chat with multiple PDFs" app, kept apart from Streamlit
so they can be tested on their own.

1. get_pdf_text      read the text out of every page of every PDF
2. get_text_chunks   cut that text into overlapping pieces
3. get_vectorstore   turn each piece into numbers and keep them in FAISS
4. get_conversation_chain  join FAISS, Flan-T5 and a chat memory
5. render_message    turn one chat message into safe HTML for the page

Both models run on your own computer. Pick other ones with the environment
variables LLM_MODEL and EMBED_MODEL (a Hugging Face name or a local folder).
"""

import html
import os

from pypdf import PdfReader  # PyPDF2 is deprecated; pypdf is its successor
from langchain_text_splitters import CharacterTextSplitter

# The 2024 version loaded flan-t5-large and instructor-base from a local
# ../model folder. These smaller defaults download by themselves.
DEFAULT_LLM_MODEL = "google/flan-t5-base"
DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def llm_model_name():
    return os.environ.get("LLM_MODEL", DEFAULT_LLM_MODEL)


def embed_model_name():
    return os.environ.get("EMBED_MODEL", DEFAULT_EMBED_MODEL)


def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            # A page with only a scanned image has no text. Older PyPDF2 and pypdf
            # versions return None for it, which used to crash the "+=".
            text += page.extract_text() or ""
    return text


def get_text_chunks(text):
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    return text_splitter.split_text(text)


def get_embeddings(model_name=None):
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name or embed_model_name(),
        model_kwargs={"device": "cpu"},
    )


def get_vectorstore(text_chunks, embeddings=None):
    if not text_chunks:
        raise ValueError(
            "No text was found in the PDFs. Scanned pages with no text layer "
            "cannot be read by this app."
        )
    from langchain_community.vectorstores import FAISS

    return FAISS.from_texts(texts=text_chunks, embedding=embeddings or get_embeddings())


def get_llm(model_name=None):
    from langchain_huggingface import HuggingFacePipeline
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

    name = model_name or llm_model_name()
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name)
    # Same settings as 2024, minus temperature=0 and top_p=0.95: those only
    # matter when sampling is on, and it was off, so they did nothing.
    pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_length=512,
        repetition_penalty=1.15,
        device="cpu",
    )
    return HuggingFacePipeline(pipeline=pipe)


def get_conversation_chain(vectorstore, llm=None):
    from langchain_classic.chains import ConversationalRetrievalChain
    from langchain_classic.memory import ConversationBufferMemory

    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    return ConversationalRetrievalChain.from_llm(
        llm=llm or get_llm(),
        retriever=vectorstore.as_retriever(),
        memory=memory,
    )


def render_message(template, content):
    # The answer can repeat text from the PDF. Escape it so a PDF that holds
    # "<script>" or "<img onerror=...>" shows as text, not as live HTML.
    return template.replace("{{MSG}}", html.escape(content))
