"""
DocuMind AI - Enterprise Document Intelligence Platform
Beautiful, Production-Ready RAG System with Premium UI

PRODUCTION FEATURES:
- Premium modern UI with animations
- Multi-document analysis
- Persistent vector storage
- Advanced analytics dashboard
- Export functionality
- Real-time processing metrics
"""

# ============================================================================
# IMPORTS
# ============================================================================

import streamlit as st
import os
from pathlib import Path
import tempfile
from datetime import datetime
import time
import plotly.graph_objects as go
import plotly.express as px

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')
import logging
logging.getLogger('chromadb').setLevel(logging.ERROR)

# LangChain imports
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

from dotenv import load_dotenv

# ============================================================================
# CONFIGURATION
# ============================================================================

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("⚠️ GROQ_API_KEY not found! Please add it to your .env file")
    st.stop()

DOCS_DIR = Path("documents")
DOCS_DIR.mkdir(exist_ok=True)

VECTOR_STORE_DIR = Path("vector_store")
VECTOR_STORE_DIR.mkdir(exist_ok=True)

# ============================================================================
# PREMIUM UI CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="DocuMind AI - Document Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium CSS with modern design
st.markdown("""
    <style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    /* Global Styles */
    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Main background with gradient */
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Main content area */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        background: rgba(255, 255, 255, 0.95);
        border-radius: 20px;
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(10px);
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.5rem;
        letter-spacing: -1px;
    }
    
    .sub-header {
        text-align: center;
        color: #666;
        font-size: 1.1rem;
        margin-bottom: 2rem;
        font-weight: 500;
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        margin: 0.5rem 0;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 40px rgba(102, 126, 234, 0.4);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }
    
    .metric-label {
        font-size: 0.9rem;
        opacity: 0.9;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    
    section[data-testid="stSidebar"] .stMarkdown {
        color: white;
    }
    
    section[data-testid="stSidebar"] h1, 
    section[data-testid="stSidebar"] h2, 
    section[data-testid="stSidebar"] h3 {
        color: white !important;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 25px rgba(102, 126, 234, 0.4);
    }
    
    /* Chat messages */
    .stChatMessage {
        background: rgba(255, 255, 255, 0.9);
        border-radius: 15px;
        padding: 1rem;
        margin: 0.5rem 0;
        box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1);
    }
    
    /* File uploader */
    .stFileUploader {
        background: rgba(255, 255, 255, 0.9);
        border-radius: 15px;
        padding: 1.5rem;
        border: 2px dashed #667eea;
    }
    
    /* Info boxes */
    .stAlert {
        border-radius: 15px;
        border: none;
        box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1);
    }
    
    /* Success message */
    .success-box {
        background: linear-gradient(135deg, #56ab2f 0%, #a8e063 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        font-weight: 600;
        margin: 1rem 0;
    }
    
    /* Feature cards */
    .feature-card {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 5px 20px rgba(0, 0, 0, 0.1);
        margin: 1rem 0;
        border-left: 4px solid #667eea;
        transition: transform 0.3s ease;
    }
    
    .feature-card:hover {
        transform: translateX(5px);
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white !important;
        border-radius: 10px;
        font-weight: 600;
    }
    
    /* Progress bar */
    .stProgress > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Download button */
    .stDownloadButton > button {
        background: linear-gradient(135deg, #56ab2f 0%, #a8e063 100%);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 600;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px 10px 0 0;
        font-weight: 600;
    }
    
    /* Metric containers */
    div[data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
        color: #667eea;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def create_metric_card(label, value, icon):
    """Create a beautiful metric card"""
    return f"""
    <div class="metric-card">
        <div style="font-size: 2rem; margin-bottom: 0.5rem;">{icon}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
    </div>
    """


def process_single_document(file_path, file_name):
    """Process a single PDF document"""
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    
    for doc in documents:
        doc.metadata['source_file'] = file_name
        doc.metadata['upload_time'] = datetime.now().isoformat()
    
    return documents


def process_multiple_documents(uploaded_files):
    """Process multiple documents with progress tracking"""
    
    all_documents = []
    doc_info = {}
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for idx, uploaded_file in enumerate(uploaded_files):
        progress = (idx + 1) / len(uploaded_files)
        progress_bar.progress(progress)
        status_text.markdown(f"<div class='success-box'>📄 Processing {uploaded_file.name}... ({idx + 1}/{len(uploaded_files)})</div>", unsafe_allow_html=True)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name
        
        try:
            documents = process_single_document(tmp_path, uploaded_file.name)
            all_documents.extend(documents)
            
            doc_info[uploaded_file.name] = {
                'num_pages': len(documents),
                'upload_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'size_kb': round(uploaded_file.size / 1024, 2)
            }
            
        finally:
            os.unlink(tmp_path)
    
    progress_bar.empty()
    status_text.empty()
    
    # Split documents
    st.info("✂️ Splitting documents into intelligent chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(all_documents)
    
    st.markdown(f"<div class='success-box'>✅ Created {len(chunks)} intelligent chunks from {len(uploaded_files)} documents</div>", unsafe_allow_html=True)
    
    # Create embeddings
    st.info("🔢 Generating vector embeddings with neural networks...")
    start_time = time.time()
    
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    
    # Create persistent vector store
    st.info("💾 Building persistent vector database...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(VECTOR_STORE_DIR)
    )
    
    processing_time = round(time.time() - start_time, 2)
    
    st.markdown(f"<div class='success-box'>🎉 Vector database created in {processing_time}s! Ready for intelligent queries.</div>", unsafe_allow_html=True)
    
    return vectorstore, doc_info, len(chunks), processing_time


def get_qa_chain(vectorstore, search_k=4):
    """Create QA chain"""
    
    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name="llama-3.3-70b-versatile",
        temperature=0.1,
        max_tokens=2048
    )
    
    prompt_template = """You are DocuMind AI, an expert document analyst. Provide comprehensive, accurate answers based on the context.

INSTRUCTIONS:
1. Answer thoroughly with specific details
2. Always cite document sources
3. For multi-document queries, compare and contrast
4. If information is missing, clearly state it
5. Use professional language

Context from documents:
{context}

Question: {question}

Detailed Answer (with citations):"""

    PROMPT = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": search_k}
        ),
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )
    
    return qa_chain


def export_chat_history(chat_history, doc_info):
    """Export chat history"""
    
    export_text = "=" * 80 + "\n"
    export_text += "DOCUMIND AI - CHAT HISTORY EXPORT\n"
    export_text += "=" * 80 + "\n\n"
    
    export_text += f"Export Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    
    export_text += "ANALYZED DOCUMENTS:\n"
    export_text += "-" * 80 + "\n"
    for doc_name, info in doc_info.items():
        export_text += f"• {doc_name}\n"
        export_text += f"  Pages: {info['num_pages']} | Size: {info['size_kb']} KB | Uploaded: {info['upload_time']}\n"
    export_text += "\n"
    
    export_text += "Q&A SESSION:\n"
    export_text += "=" * 80 + "\n\n"
    
    for i, (question, answer) in enumerate(chat_history, 1):
        export_text += f"QUESTION {i}:\n{question}\n"
        export_text += "-" * 80 + "\n"
        export_text += f"ANSWER {i}:\n{answer}\n"
        export_text += "\n" + "=" * 80 + "\n\n"
    
    return export_text


def create_analytics_chart(doc_info):
    """Create analytics visualization"""
    
    doc_names = list(doc_info.keys())
    pages = [info['num_pages'] for info in doc_info.values()]
    sizes = [info['size_kb'] for info in doc_info.values()]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=doc_names,
        y=pages,
        name='Pages',
        marker=dict(
            color='rgb(102, 126, 234)',
            line=dict(color='rgb(118, 75, 162)', width=2)
        )
    ))
    
    fig.update_layout(
        title='Document Analysis',
        xaxis_title='Documents',
        yaxis_title='Number of Pages',
        template='plotly_white',
        height=400,
        showlegend=True
    )
    
    return fig


# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    """Main application with premium UI"""
    
    # Hero Header
    st.markdown('<h1 class="main-header">🧠 DocuMind AI</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Enterprise Document Intelligence Platform | Powered by Advanced RAG + LLM Technology</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 📁 Document Upload Center")
        
        uploaded_files = st.file_uploader(
            "Upload PDF Documents",
            type=['pdf'],
            accept_multiple_files=True,
            help="Select one or more PDF files for analysis"
        )
        
        st.markdown("---")
        
        with st.expander("⚙️ Advanced Settings", expanded=False):
            search_k = st.slider(
                "Retrieval Depth",
                min_value=2,
                max_value=8,
                value=4,
                help="Number of document chunks to retrieve per query"
            )
            
            st.info("💡 Higher depth = More context but slower processing")
        
        st.markdown("---")
        
        st.markdown("""
        ### ✨ Platform Features
        
        🚀 **Performance**
        - Multi-document processing
        - Persistent vector storage
        - Lightning-fast retrieval
        
        🎯 **Intelligence**
        - Cross-document analysis
        - Source attribution
        - Context-aware responses
        
        📊 **Analytics**
        - Processing metrics
        - Usage statistics
        - Export functionality
        
        🔒 **Enterprise Ready**
        - Secure API key management
        - Scalable architecture
        - Production-grade code
        """)
        
        st.markdown("---")
        st.markdown("**Tech Stack:**")
        st.markdown("• LLM: Llama 3.3 70B")
        st.markdown("• Framework: LangChain")
        st.markdown("• Vector DB: ChromaDB")
        st.markdown("• UI: Streamlit")
    
    # Initialize session state
    if 'vectorstore' not in st.session_state:
        st.session_state.vectorstore = None
    if 'doc_info' not in st.session_state:
        st.session_state.doc_info = {}
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'processing_stats' not in st.session_state:
        st.session_state.processing_stats = {}
    
    # Document upload section
    if uploaded_files:
        st.markdown(f"<div class='success-box'>✅ {len(uploaded_files)} document(s) ready for processing</div>", unsafe_allow_html=True)
        
        with st.expander("📄 Uploaded Files", expanded=True):
            cols = st.columns(min(len(uploaded_files), 4))
            for idx, file in enumerate(uploaded_files):
                with cols[idx % len(cols)]:
                    st.markdown(f"""
                    <div class='feature-card'>
                        <div style='font-size: 2rem; text-align: center;'>📄</div>
                        <div style='font-weight: 600; margin: 0.5rem 0;'>{file.name}</div>
                        <div style='color: #666; font-size: 0.9rem;'>{round(file.size/1024, 2)} KB</div>
                    </div>
                    """, unsafe_allow_html=True)
        
        if st.button("🚀 Process All Documents", type="primary", use_container_width=True):
            with st.spinner("🔮 Processing documents with AI..."):
                try:
                    vectorstore, doc_info, num_chunks, proc_time = process_multiple_documents(uploaded_files)
                    
                    st.session_state.vectorstore = vectorstore
                    st.session_state.doc_info = doc_info
                    st.session_state.chat_history = []
                    st.session_state.processing_stats = {
                        'num_documents': len(uploaded_files),
                        'num_chunks': num_chunks,
                        'processing_time': proc_time,
                        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    }
                    
                    st.balloons()
                    time.sleep(1)
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Processing Error: {str(e)}")
                    return
    
    # Analytics Dashboard
    if st.session_state.processing_stats:
        st.markdown("### 📊 Processing Analytics Dashboard")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(
                create_metric_card(
                    "Documents Processed",
                    st.session_state.processing_stats['num_documents'],
                    "📚"
                ),
                unsafe_allow_html=True
            )
        
        with col2:
            st.markdown(
                create_metric_card(
                    "Vector Chunks",
                    st.session_state.processing_stats['num_chunks'],
                    "🔢"
                ),
                unsafe_allow_html=True
            )
        
        with col3:
            st.markdown(
                create_metric_card(
                    "Processing Time",
                    f"{st.session_state.processing_stats['processing_time']}s",
                    "⚡"
                ),
                unsafe_allow_html=True
            )
        
        with col4:
            st.markdown(
                create_metric_card(
                    "Questions Asked",
                    len(st.session_state.chat_history),
                    "💬"
                ),
                unsafe_allow_html=True
            )
        
        st.markdown("---")
        
        # Document analytics chart
        if st.session_state.doc_info:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                fig = create_analytics_chart(st.session_state.doc_info)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("### 📋 Document Details")
                for doc_name, info in st.session_state.doc_info.items():
                    st.markdown(f"""
                    <div class='feature-card'>
                        <div style='font-weight: 600; margin-bottom: 0.5rem;'>📄 {doc_name}</div>
                        <div style='color: #666; font-size: 0.9rem;'>
                            Pages: {info['num_pages']}<br>
                            Size: {info['size_kb']} KB<br>
                            Uploaded: {info['upload_time']}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
    
    # Q&A Interface
    if st.session_state.vectorstore:
        st.markdown("---")
        st.markdown("### 💬 Intelligent Q&A Interface")
        
        # Sample questions
        with st.expander("💡 Example Questions", expanded=False):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("""
                **Single Document:**
                - What is the main topic?
                - Summarize key findings
                - Explain specific concepts
                """)
            with col2:
                st.markdown("""
                **Multi-Document:**
                - Compare all documents
                - Find common themes
                - Identify contradictions
                """)
        
        # Chat history
        for i, (question, answer) in enumerate(st.session_state.chat_history):
            with st.chat_message("user"):
                st.markdown(f"**Q{i+1}:** {question}")
            with st.chat_message("assistant", avatar="🧠"):
                st.markdown(answer)
        
        # Question input
        user_question = st.chat_input("Ask anything about your documents...")
        
        if user_question:
            st.session_state.chat_history.append((user_question, None))
            
            with st.chat_message("user"):
                st.markdown(f"**Q{len(st.session_state.chat_history)}:** {user_question}")
            
            with st.chat_message("assistant", avatar="🧠"):
                with st.spinner("🤔 Analyzing documents with AI..."):
                    try:
                        start_time = time.time()
                        qa_chain = get_qa_chain(st.session_state.vectorstore, search_k)
                        result = qa_chain({"query": user_question})
                        response_time = round(time.time() - start_time, 2)
                        
                        answer = result['result']
                        source_docs = result['source_documents']
                        
                        st.markdown(answer)
                        st.caption(f"⚡ Response generated in {response_time}s")
                        
                        with st.expander(f"📚 View {len(source_docs)} Source References"):
                            for i, doc in enumerate(source_docs, 1):
                                source_file = doc.metadata.get('source_file', 'Unknown')
                                st.markdown(f"""
                                <div class='feature-card'>
                                    <strong>Source {i}: {source_file}</strong><br>
                                    <div style='margin-top: 0.5rem; color: #666;'>
                                        {doc.page_content[:400]}...
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)
                        
                        st.session_state.chat_history[-1] = (user_question, answer)
                        
                    except Exception as e:
                        error_msg = f"❌ Error: {str(e)}"
                        st.error(error_msg)
                        st.session_state.chat_history[-1] = (user_question, error_msg)
        
        # Export section
        if st.session_state.chat_history:
            st.markdown("---")
            col1, col2, col3 = st.columns([2, 1, 1])
            
            with col1:
                st.markdown(f"<div class='success-box'>💬 {len(st.session_state.chat_history)} Q&A pairs | Ready to export</div>", unsafe_allow_html=True)
            
            with col3:
                if st.button("📥 Export Chat History", use_container_width=True):
                    export_text = export_chat_history(
                        st.session_state.chat_history,
                        st.session_state.doc_info
                    )
                    st.download_button(
                        label="⬇️ Download Report",
                        data=export_text,
                        file_name=f"DocuMind_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                        mime="text/plain",
                        use_container_width=True
                    )
    
    else:
        # Welcome screen
        st.markdown("### 👋 Welcome to DocuMind AI")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class='feature-card'>
                <div style='font-size: 3rem; text-align: center;'>📤</div>
                <h3 style='text-align: center;'>Upload</h3>
                <p>Upload one or more PDF documents from the sidebar</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class='feature-card'>
                <div style='font-size: 3rem; text-align: center;'>🔮</div>
                <h3 style='text-align: center;'>Process</h3>
                <p>AI processes and creates vector embeddings</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class='feature-card'>
                <div style='font-size: 3rem; text-align: center;'>💬</div>
                <h3 style='text-align: center;'>Ask</h3>
                <p>Ask questions and get intelligent answers</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        st.markdown("### 🎯 Perfect For:")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            - 📄 Research paper analysis
            - 📋 Contract review & comparison
            - 📊 Financial document analysis
            - 📚 Legal document review
            """)
        
        with col2:
            st.markdown("""
            - 🔍 Technical documentation Q&A
            - 📖 Academic literature review
            - 📑 Policy document analysis
            - 🎓 Study material summarization
            """)


if __name__ == "__main__":
    main()