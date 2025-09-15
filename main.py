import streamlit as st
from parameters import PAGES

# Configure page settings with custom theme
st.set_page_config(
    page_title="🚦 IndAINagar - Smart Traffic Analytics",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/your-repo',
        'Report a bug': "https://github.com/your-repo/issues",
        'About': "# IndAINagar v2.0\nSmart Traffic Analytics Platform powered by AI"
    }
)

# Custom CSS for modern styling
st.markdown("""
<style>
    /* Main theme colors */
    :root {
        --primary-color: #1f77b4;
        --secondary-color: #ff7f0e;
        --success-color: #2ca02c;
        --warning-color: #d62728;
        --info-color: #17becf;
        --background-color: #0e1117;
        --surface-color: #262730;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Custom header styling */
    .main-header {
        background: linear-gradient(90deg, #1f77b4 0%, #17becf 100%);
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }

    .main-header h1 {
        margin: 0;
        font-size: 2.5rem;
        font-weight: 700;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }

    .main-header p {
        margin: 0.5rem 0 0 0;
        font-size: 1.2rem;
        opacity: 0.9;
    }

    /* Navigation styling */
    .nav-container {
        background: var(--surface-color);
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 1rem;
        border: 1px solid #404040;
    }

    /* Card styling for sections */
    .metric-card {
        background: var(--surface-color);
        padding: 1.5rem;
        border-radius: 10px;
        border: 1px solid #404040;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s ease;
    }

    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
    }

    /* Button styling */
    .stButton > button {
        background: linear-gradient(90deg, #1f77b4 0%, #17becf 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
    }

    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
        background: linear-gradient(90deg, #17becf 0%, #1f77b4 100%);
    }

    /* Sidebar styling */
    .css-1d391kg {
        background: var(--surface-color);
    }

    /* Status indicators */
    .status-indicator {
        display: inline-block;
        width: 12px;
        height: 12px;
        border-radius: 50%;
        margin-right: 8px;
    }

    .status-online { background-color: var(--success-color); }
    .status-offline { background-color: var(--warning-color); }
    .status-processing { background-color: var(--info-color); }

    /* Expander styling */
    .streamlit-expanderHeader {
        background: var(--surface-color);
        border-radius: 8px;
        border: 1px solid #404040;
    }

    /* Progress bar styling */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #1f77b4 0%, #17becf 100%);
    }
</style>
""", unsafe_allow_html=True)

# Main header
st.markdown("""
<div class="main-header">
    <h1>🚦 IndAINagar v2.0</h1>
    <p>Advanced AI-Powered Traffic Analytics & Monitoring System</p>
</div>
""", unsafe_allow_html=True)

# System status indicator
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown('<span class="status-indicator status-online"></span>**System Online**', unsafe_allow_html=True)
with col2:
    st.markdown('<span class="status-indicator status-processing"></span>**AI Models Ready**', unsafe_allow_html=True)
with col3:
    st.markdown('<span class="status-indicator status-online"></span>**Camera Connected**', unsafe_allow_html=True)
with col4:
    st.markdown('<span class="status-indicator status-processing"></span>**Analytics Active**', unsafe_allow_html=True)

st.markdown("---")

pages = PAGES

pg = st.navigation(pages)
pg.run()