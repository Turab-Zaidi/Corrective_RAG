import streamlit as st
import asyncio
import os
from src.retriever import PDFRetriever
from src.evaluator import RetrievalEvaluator
from src.web_search import WebSearchTool
from src.generator import ResponseGenerator
from src.config import Config
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import time

def clean_context_content(content: str) -> str:

    if "---UI_SEPARATOR---" in content:
        parts = content.split("---UI_SEPARATOR---")
        return parts[1].strip() if len(parts) > 1 else content
    return content

st.set_page_config(page_title="Architectural CRAG Assistant", page_icon="🏗️")
st.title("🏗️ Architectural CRAG Assistant")
st.markdown("Modular Corrective RAG system with HyDE and Table-aware Evaluation.")

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vector_db1 = Chroma(
    persist_directory="./chroma_db", 
    embedding_function=embeddings,
    collection_name="architectural_manuals" 
)

if "retriever" not in st.session_state:
    st.session_state.retriever = PDFRetriever(vector_db=vector_db1)
    st.session_state.evaluator = RetrievalEvaluator()
    st.session_state.web_tool = WebSearchTool()
    st.session_state.generator = ResponseGenerator()
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


if prompt := st.chat_input("Ask a technical aviation question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status = st.status("🏗️ Processing CRAG Pipeline...", expanded=True)
        start_time = time.perf_counter()
        
        # 1. HyDE & Retrieval Latency
        step_start = time.perf_counter()
        local_docs = asyncio.run(st.session_state.retriever.retrieve_and_rerank(prompt))
        hyde_latency = time.perf_counter() - step_start
        status.write(f"⏱️ HyDE & Retrieval: {hyde_latency:.2f}s")
        
        # 2. Evaluation Latency
        step_start = time.perf_counter()
        eval_results = asyncio.run(st.session_state.evaluator.evaluate_retrieval(prompt, local_docs))
        action = st.session_state.evaluator.get_crag_action(eval_results)
        eval_latency = time.perf_counter() - step_start
        status.write(f"⏱️ Evaluation ({action}): {eval_latency:.2f}s")
        
        # 3. Web Search Latency (Conditional)
        web_latency = 0
        final_context_list = []
        valid_docs_for_sidebar = [] # Stores (original_doc, display_id)

        for i, doc in enumerate(local_docs[:Config.MAX_EVAL_CHUNKS]):
            score = doc.metadata.get("relevance_score", 0.0)
            if score >= Config.THRESHOLD_AMBIGUOUS:
                display_id = len(final_context_list) + 1
                cleaned = clean_context_content(doc.page_content)
                final_context_list.append(f"Source [{display_id}]: {cleaned}")
                valid_docs_for_sidebar.append((doc, display_id))

        if action in ["AMBIGUOUS", "INCORRECT"]:
            step_start = time.perf_counter()
            web_query = asyncio.run(st.session_state.web_tool.rewrite_query(st.session_state.generator.client, prompt))
            web_context = asyncio.run(st.session_state.web_tool.get_web_context(web_query))
            final_context_list.append(f"Source [Web]: {web_context}")
            web_latency = time.perf_counter() - step_start
            status.write(f"⏱️ Web Search: {web_latency:.2f}s")

        context_for_generator = "\n\n".join(final_context_list)
        
        step_start = time.perf_counter()
        response_placeholder = st.empty()
        full_response = ""
        
        async def stream_output():
            global full_response
            async for chunk in st.session_state.generator.get_response(prompt, context_for_generator):
                full_response += chunk
                response_placeholder.markdown(full_response + "▌")
            response_placeholder.markdown(full_response)

        asyncio.run(stream_output())
        gen_latency = time.perf_counter() - step_start
        total_latency = time.perf_counter() - start_time
        
        status.update(label=f"✅ Done in {total_latency:.2f}s", state="complete")

        cols = st.columns(4)
        cols[0].metric("HyDE", f"{hyde_latency:.1f}s")
        cols[1].metric("Eval", f"{eval_latency:.1f}s")
        cols[2].metric("Web", f"{web_latency:.1f}s")
        cols[3].metric("Gen", f"{gen_latency:.1f}s")

        st.session_state.messages.append({"role": "assistant", "content": full_response})

    with st.sidebar:
        st.header("📋 Source Citations")
        for doc, display_id in valid_docs_for_sidebar:
            with st.expander(f"[{display_id}] Page {doc.metadata.get('page_number', 'N/A')}"):
                st.write(f"Score: {doc.metadata.get('relevance_score'):.2f}")
                st.info(clean_context_content(doc.page_content))