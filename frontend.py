import streamlit as st
from rag_backend import process_pdf, answer_question

# Page configuration
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 RAG Chatbot")
st.write("Upload your Document and ask questions about it!")

# Initialize session state
if "index" not in st.session_state:
    st.session_state.index = None

if "chunks" not in st.session_state:
    st.session_state.chunks = None

if "metadata" not in st.session_state:
    st.session_state.metadata = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# PDF upload section
st.sidebar.header("📄 Upload Document")

uploaded_file = st.sidebar.file_uploader(
    "Choose your PDF",
    type=["pdf"]
)

if st.sidebar.button("Process PDF"):

    if uploaded_file is not None:

        with st.spinner("Processing your Document..."):

            try:
                index, chunks, metadata = process_pdf(
                    uploaded_file.getvalue()
                )

                st.session_state.index = index
                st.session_state.chunks = chunks
                st.session_state.metadata = metadata
                st.session_state.messages = []

                st.sidebar.success("Document processed successfully!")

            except Exception as e:
                st.sidebar.error(f"Error: {e}")

    else:
        st.sidebar.warning("Please upload a PDF first.")


# Display processing status
if st.session_state.index is not None:

    st.success("Your document is ready! Ask me anything.")

else:
    st.info("Upload and process your document to start chatting.")


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat input
if st.session_state.index is not None:

    question = st.chat_input("Ask something about your document...")

    if question:

        # Display user question
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        # Generate AI answer
        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                try:
                    answer, sources = answer_question(
                        question,
                        st.session_state.index,
                        st.session_state.chunks,
                        st.session_state.metadata
                    )

                    st.markdown(answer)

                    if sources:
                        with st.expander("📚 Retrieved Sources"):
                            for source in sources:
                                st.write(
                                    f"**Section:** {source['section']}"
                                )
                                st.write(source["content"])

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:
                    st.error(f"Error generating answer: {e}")