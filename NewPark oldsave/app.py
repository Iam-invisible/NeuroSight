import streamlit as st
import os
import ssl
from ui.styles import inject_custom_css
from ui.vocal import vocal_dashboard
from ui.retinal import retinal_dashboard
from ui.unified import integrated_dashboard

# Ensure ffmpeg can be found by pydub/librosa on Apple Silicon Macs
os.environ["PATH"] += os.pathsep + "/opt/homebrew/bin" + os.pathsep + "/usr/local/bin"

# Fix for potential SSL certificate verification issues on macOS
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

def main():
    st.set_page_config(
        page_title="NeuroSight Multi-Modal AI", 
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    inject_custom_css()
    
    # --- Sidebar ---
    with st.sidebar:
        st.markdown("# 🧠 NeuroSight")
        st.caption("Multi-Modal Parkinson's Detection Engine")
        st.divider()
        
        mode = st.radio(
            "Diagnostic Mode", 
            ["🧩 Integrated Diagnosis", "🎙️ Vocal Biomarkers", "👁️ Retinal Analysis"],
            label_visibility="collapsed"
        )

        
        st.divider()
        st.markdown(
            "<div style='text-align:center; opacity:0.4; font-size:0.75rem;'>"
            "NeuroSight v2.0 — Research Use Only<br>"
            "Not for Clinical Diagnosis"
            "</div>", 
            unsafe_allow_html=True
        )
        st.write("")
        import streamlit.components.v1 as components
        components.html(
            """
            <button onclick="
                var p = window.parent.document;
                if (!p.fullscreenElement) p.documentElement.requestFullscreen();
                else p.exitFullscreen();
            " style="
                width: 100%; padding: 8px; border-radius: 6px; 
                border: 1px solid rgba(255,255,255,0.2); 
                background: transparent; color: inherit; cursor: pointer;
                font-family: inherit; margin-top: 10px;
            ">⛶ Toggle Full Screen</button>
            <script>
                // Inherit color from parent Streamlit theme if possible
                var isDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
                document.querySelector('button').style.color = isDark ? 'white' : 'black';
                document.querySelector('button').style.borderColor = isDark ? 'rgba(255,255,255,0.3)' : 'rgba(0,0,0,0.3)';
                window.frameElement.allow = 'fullscreen';
            </script>
            """,
            height=50
        )
    
    # --- Main Content ---
    if mode == "🎙️ Vocal Biomarkers":
        vocal_dashboard()
    elif mode == "👁️ Retinal Analysis":
        retinal_dashboard()
    else: 
        integrated_dashboard()

if __name__ == "__main__":
    main()
