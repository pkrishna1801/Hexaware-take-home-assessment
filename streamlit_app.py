import streamlit as st
import requests
import json
from datetime import datetime

# Page config
st.set_page_config(
    page_title="Document Search",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for toggle-like appearance
st.markdown(
    """
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
        margin-bottom: 1.5rem;
    }
    .search-container {
        background-color: #1e1e2e;
        padding: 1.25rem;
        border-radius: 10px;
        margin-bottom: 1.25rem;
    }
    .status-indicator {
        display: flex; align-items: center; justify-content: center;
        gap: 0.5rem; padding: 0.5rem; border-radius: 6px; margin: 0.25rem 0 0.5rem 0;
        font-weight: 600;
    }
    .status-green  { background-color: #22c55e20; color: #22c55e; }
    .status-orange { background-color: #f59e0b20; color: #f59e0b; }
    .status-red    { background-color: #ef444420; color: #ef4444; }
    div[data-testid="metric-container"] {
        background-color: #262626;
        border: 1px solid #404040;
        padding: 0.75rem;
        border-radius: 8px;
    }
    .small-muted { opacity: 0.7; font-size: 0.85rem; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace; }
</style>
""",
    unsafe_allow_html=True,
)

def main():
    # Title
    st.markdown('<div class="main-header">', unsafe_allow_html=True)
    st.title("🔍 Document Search")
    st.markdown("Search through your indexed documents with AI-powered retrieval")
    st.markdown('</div>', unsafe_allow_html=True)
    
    # API Base URL
    API_BASE = "http://127.0.0.1:8000"
    
    # Check API health
    try:
        health_response = requests.get(f"{API_BASE}/health", timeout=5)
        health_data = health_response.json()
        api_status = "healthy" if health_data.get("status") == "healthy" else "degraded"
        assistant_ready = health_data.get("assistant_ready", False)
        es_connected = health_data.get("elasticsearch_connected", False)
    except:
        api_status = "offline"
        assistant_ready = False
        es_connected = False
    
    # Status indicators
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if api_status == "healthy":
            st.markdown('<div class="status-indicator status-green">🟢 API Online</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="status-indicator status-red">🔴 API Offline</div>', unsafe_allow_html=True)
    
    with col2:
        if assistant_ready:
            st.markdown('<div class="status-indicator status-green">🧠 Assistant Ready</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="status-indicator status-orange">⚠️ Assistant Loading</div>', unsafe_allow_html=True)
    
    with col3:
        if es_connected:
            st.markdown('<div class="status-indicator status-green">⚡ ES Connected</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="status-indicator status-red">❌ ES Disconnected</div>', unsafe_allow_html=True)

    if not assistant_ready:
        st.warning("⚠️ Assistant is not ready. Please wait for initialization to complete.")
        st.stop()

    # Main search interface
    with st.container():
        # Search Mode Toggle (Custom Radio Buttons)
        st.markdown("### Search Mode")
        
        # Create toggle-like radio buttons
        col1, col2 = st.columns(2)
        
        with col1:
            elser_selected = st.button(
                "🧠 ELSER", 
                key="elser_btn",
                help="Elastic Learned Sparse EncodeR - Advanced semantic understanding",
                use_container_width=True,
                type="secondary" if st.session_state.get("search_mode", "hybrid") != "elser" else "primary"
            )
            
        with col2:
            hybrid_selected = st.button(
                "⚡ Hybrid", 
                key="hybrid_btn",
                help="Hybrid search combining semantic and keyword matching",
                use_container_width=True,
                type="secondary" if st.session_state.get("search_mode", "hybrid") != "hybrid" else "primary"
            )
        
        # Handle mode selection
        if elser_selected:
            st.session_state.search_mode = "elser"
        elif hybrid_selected:
            st.session_state.search_mode = "hybrid"
        elif "search_mode" not in st.session_state:
            st.session_state.search_mode = "hybrid"
        
        # Show current mode
        current_mode = st.session_state.search_mode
        mode_emoji = "🧠" if current_mode == "elser" else "⚡"
        st.info(f"{mode_emoji} **Current Mode:** {current_mode.upper()}")
        
        st.markdown("---")
        
        # Question input
        st.markdown("### Your Question")
        question = st.text_area(
            "What would you like to know?",
            placeholder="What are the main themes in Harry Potter?",
            height=100,
            label_visibility="collapsed"
        )
        
        # Results slider
        st.markdown("### Number of Results")
        k = st.slider("Number of clusters (K)", min_value=1, max_value=10, value=5, label_visibility="collapsed")
        
        # Search button
        search_clicked = st.button(
            "🔍 Search Documents", 
            type="primary", 
            use_container_width=True,
            disabled=not question.strip()
        )
        
        # Perform search
        if search_clicked and question.strip():
            with st.spinner("Searching documents..."):
                try:
                    # Call your FastAPI backend
                    search_params = {
                        "question": question,
                        "mode": current_mode,
                        "k": k
                    }
                    
                    response = requests.get(
                        f"{API_BASE}/query",
                        params=search_params,
                        timeout=30
                    )
                    
                    if response.status_code == 200:
                        result = response.json()
                        
                        # Display results
                        st.markdown("---")
                        st.markdown("## 📋 Search Results")
                        
                        # Answer
                        with st.expander("🎯 **Answer**", expanded=True):
                            st.markdown(result.get("answer", "No answer provided"))
                        
                        # Citations
                        citations = result.get("citations", [])
                        if citations:
                            with st.expander(f"📚 **Citations** ({len(citations)})", expanded=False):
                                for i, citation in enumerate(citations, 1):
                                    st.markdown(f"**{i}.** {citation}")
                        
                        # Metadata
                        metadata = result.get("metadata", {})
                        if metadata:
                            with st.expander("📊 **Search Details**", expanded=False):
                                col1, col2, col3 = st.columns(3)
                                
                                with col1:
                                    st.metric("Mode", metadata.get("mode", "unknown").upper())
                                
                                with col2:
                                    st.metric("Processing Time", f"{result.get('processing_time', 0):.2f}s")
                                
                                with col3:
                                    st.metric("Chunks Found", metadata.get("total_chunks_found", 0))
                        
                    else:
                        st.error(f"Search failed with status {response.status_code}")
                        if response.text:
                            st.code(response.text)
                            
                except requests.exceptions.ConnectionError:
                    st.error("❌ Cannot connect to FastAPI service. Make sure it's running on http://127.0.0.1:8000")
                except requests.exceptions.Timeout:
                    st.error("⏰ Search timed out. The query might be too complex.")
                except Exception as e:
                    st.error(f"❌ Search failed: {str(e)}")

    # Sidebar with additional controls
    with st.sidebar:
        st.markdown("## 🔧 Tools")
        
        # Ingestion controls
        st.markdown("### Document Ingestion")
        
        if st.button("📥 Start Ingestion", help="Begin processing new documents"):
            with st.spinner("Starting ingestion..."):
                try:
                    response = requests.post(f"{API_BASE}/ingest", timeout=10)
                    if response.status_code == 200:
                        data = response.json()
                        st.success(f"✅ Ingestion started!\nTask ID: {data['task_id']}")
                        st.session_state.last_task_id = data['task_id']
                    else:
                        st.error("❌ Failed to start ingestion")
                except Exception as e:
                    st.error(f"❌ Error: {e}")
        
        # Check ingestion status
        if st.button("📊 Check Ingestion Status"):
            task_id = st.session_state.get('last_task_id')
            if task_id:
                try:
                    response = requests.get(f"{API_BASE}/ingest/status/{task_id}")
                    if response.status_code == 200:
                        data = response.json()
                        status = data.get('status', 'unknown')
                        
                        if status == "completed":
                            st.success(f"✅ Ingestion completed!\n"
                                     f"Files processed: {data.get('files_processed', 0)}\n"
                                     f"Files failed: {data.get('files_failed', 0)}")
                        elif status == "failed":
                            st.error(f"❌ Ingestion failed: {data.get('error', 'Unknown error')}")
                        else:
                            st.info(f"🔄 Status: {status}\n"
                                   f"Progress: {data.get('files_processed', 0)} processed")
                    else:
                        st.error("Failed to get status")
                except Exception as e:
                    st.error(f"Error checking status: {e}")
            else:
                st.warning("No recent ingestion task found")
        
        # System info
        st.markdown("---")
        st.markdown("### 📈 System Info")
        st.markdown(f"**API Endpoint:** `{API_BASE}`")
        st.markdown(f"**Current Time:** {datetime.now().strftime('%H:%M:%S')}")
        
        if st.button("🔄 Refresh Status"):
            st.rerun()

if __name__ == "__main__":
    main()