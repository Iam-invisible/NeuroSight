import streamlit as st

def inject_custom_css():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        
        /* === Global === */
        * { font-family: 'Inter', sans-serif; }
        .main { background: linear-gradient(135deg, #0f0c29 0%, #141e30 50%, #0f0c29 100%); color: #e0e0e0; }
        
        /* === Headings === */
        h1 { 
            color: #ffffff;
            font-weight: 700;
        }
        h2, h3 { color: #87c2ff; font-weight: 600; }
        
        /* === Sidebar === */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
            border-right: 1px solid rgba(255,255,255,0.05);
        }
        [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2 { 
            color: #ffffff !important; 
            -webkit-text-fill-color: #ffffff !important;
        }
        
        /* === Metric Cards === */
        [data-testid="stMetric"] {
            background: rgba(255,255,255,0.05);
            padding: 18px;
            border-radius: 12px;
            border: 1px solid rgba(255,255,255,0.08);
            backdrop-filter: blur(10px);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        [data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(0, 210, 255, 0.15);
        }
        [data-testid="stMetricLabel"] { color: #87c2ff !important; font-size: 0.85rem; }
        [data-testid="stMetricValue"] { color: #ffffff !important; font-weight: 600; }
        
        /* === Custom Cards === */
        .metric-card {
            background: rgba(255,255,255,0.05);
            padding: 20px;
            border-radius: 14px;
            border-left: 4px solid #87c2ff;
            margin-bottom: 12px;
            backdrop-filter: blur(12px);
            border: 1px solid rgba(255,255,255,0.08);
            transition: transform 0.2s ease;
        }
        .metric-card:hover { transform: translateY(-2px); }
        .metric-card h4 { color: #87c2ff; margin: 0 0 8px 0; font-size: 0.85rem; }
        .metric-card p { color: #ffffff; font-size: 1.4rem; font-weight: 700; margin: 0; }
        
        .diagnosis-card {
            padding: 35px;
            border-radius: 20px;
            text-align: center;
            color: white;
            box-shadow: 0 12px 35px rgba(0,0,0,0.3);
            backdrop-filter: blur(10px);
            transition: transform 0.3s ease;
        }
        .diagnosis-card:hover { transform: scale(1.02); }
        .diagnosis-card h1 { 
            -webkit-text-fill-color: white !important; 
            font-size: 3rem; margin: 0;
        }
        .diagnosis-card p { font-size: 0.9rem; opacity: 0.9; margin: 8px 0 0 0; }
        
        /* === Stat Badge === */
        .stat-badge {
            display: inline-block;
            background: rgba(135, 194, 255, 0.15);
            color: #87c2ff;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 0.8rem;
            font-weight: 500;
            margin: 2px;
        }
        .stat-badge.warning {
            background: rgba(255, 165, 0, 0.15);
            color: #ffa500;
        }
        .stat-badge.danger {
            background: rgba(255, 75, 75, 0.15);
            color: #ff4b4b;
        }
        .stat-badge.success {
            background: rgba(46, 204, 113, 0.15);
            color: #2ecc71;
        }
        
        /* === File Uploaders === */
        [data-testid="stFileUploader"] {
            background: rgba(255,255,255,0.03);
            border: 1px dashed rgba(255,255,255,0.15);
            border-radius: 12px;
            padding: 10px;
        }
        
        /* === Buttons === */
        .stButton > button {
            background: #87c2ff;
            color: #0f0c29;
            border: none;
            border-radius: 10px;
            padding: 10px 24px;
            font-weight: 600;
            transition: all 0.3s ease;
        }
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(135, 194, 255, 0.3);
            color: #ffffff;
        }
        
        /* === Dividers === */
        hr { border-color: rgba(255,255,255,0.08) !important; }
        
        /* === Info/Warning/Error/Success Boxes === */
        [data-testid="stAlert"] { border-radius: 10px; }
        
        /* === Checkbox === */
        .stCheckbox label { color: #ffffff !important; }
        
        /* === Tabs === */
        .stTabs [data-baseweb="tab"] { color: #87c2ff; }
        .stTabs [aria-selected="true"] { color: #ffffff !important; }
        </style>
    """, unsafe_allow_html=True)
