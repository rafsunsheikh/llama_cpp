import streamlit as st

from htmlTemplates import bot_template, css, user_template
from pdf_rag import (
    get_conversation_chain,
    get_pdf_text,
    get_text_chunks,
    get_vectorstore,
    llm_model_name,
    render_message,
)


def handle_userinput(user_question):
    if st.session_state.conversation is None:
        # Without this check, asking before "Process" crashed with a TypeError.
        st.warning("Upload your PDFs and click 'Process' first.")
        return
    response = st.session_state.conversation.invoke({"question": user_question})
    st.session_state.chat_history = response["chat_history"]

    for i, message in enumerate(st.session_state.chat_history):
        template = user_template if i % 2 == 0 else bot_template
        st.write(render_message(template, message.content), unsafe_allow_html=True)


def main():
    st.set_page_config(page_title="Chat with multiple PDFs", page_icon=":books:")
    st.write(css, unsafe_allow_html=True)

    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = None

    st.header("Chat with multiple PDFs :books:")
    st.caption(f"Runs on your computer with {llm_model_name()}. No API key needed.")
    user_question = st.text_input("Ask a question about your documents:")
    if user_question:
        handle_userinput(user_question)

    with st.sidebar:
        st.subheader("Your documents")
        pdf_docs = st.file_uploader(
            "Upload your PDFs here and click on 'Process'",
            type="pdf",
            accept_multiple_files=True,
        )
        if st.button("Process"):
            if not pdf_docs:
                st.warning("Choose at least one PDF first.")
                return
            with st.spinner("Processing"):
                st.write("It will take a while based on your cpu and number of documents...")
                raw_text = get_pdf_text(pdf_docs)
                text_chunks = get_text_chunks(raw_text)
                try:
                    vectorstore = get_vectorstore(text_chunks)
                except ValueError as err:
                    st.error(str(err))
                    return
                st.session_state.conversation = get_conversation_chain(vectorstore)
                st.success(
                    f"Documents processed successfully! {len(text_chunks)} chunks are ready."
                )


if __name__ == "__main__":
    main()
