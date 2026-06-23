import re

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# -----------------------------------------------------------------------
# Page config
# -----------------------------------------------------------------------
st.set_page_config(
    page_title="NewsLens AI",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------
# Custom CSS — modern dark, gradient, glassmorphism
# -----------------------------------------------------------------------
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}

        .stApp {
            background: radial-gradient(circle at top left, #1b1f3b 0%, #0d0f1c 55%, #05060c 100%);
        }

        .hero {
            padding: 2.5rem 2rem;
            border-radius: 20px;
            background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #ec4899 100%);
            margin-bottom: 2rem;
            box-shadow: 0 20px 40px -10px rgba(99, 102, 241, 0.4);
        }
        .hero h1 {
            color: white;
            font-weight: 800;
            font-size: 2.3rem;
            margin: 0;
        }
        .hero p {
            color: rgba(255,255,255,0.88);
            font-size: 1.05rem;
            margin-top: 0.5rem;
        }

        .result-card {
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px;
            padding: 1.8rem 2rem;
            backdrop-filter: blur(10px);
            box-shadow: 0 8px 30px rgba(0,0,0,0.25);
            margin-top: 1rem;
        }
        .result-card h3 {
            color: #c4b5fd;
            margin-top: 0;
            font-weight: 700;
        }
        .result-card ul {
            margin: 0.5rem 0 0 0;
            padding-left: 1.2rem;
        }
        .result-card li {
            color: #e5e7eb;
            line-height: 1.8;
            margin-bottom: 0.4rem;
        }
        .result-card p {
            color: #e5e7eb;
            line-height: 1.7;
        }
        .result-card strong {
            color: #f5d0fe;
            font-weight: 700;
        }
        .result-card .summary-heading {
            color: #f0abfc;
            font-weight: 700;
            font-size: 1.02rem;
            margin: 1.1rem 0 0.4rem 0;
            letter-spacing: 0.2px;
        }
        .result-card .summary-heading:first-of-type {
            margin-top: 0;
        }

        .stButton > button {
            background: linear-gradient(135deg, #6366f1, #8b5cf6);
            color: white;
            border: none;
            border-radius: 12px;
            padding: 0.6rem 1.5rem;
            font-weight: 600;
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px -5px rgba(99, 102, 241, 0.5);
        }

        .stTextInput > div > div > input {
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.1);
            border-radius: 12px;
            color: white;
            padding: 0.7rem 1rem;
        }

        section[data-testid="stSidebar"] {
            background: #0d0f1c;
            border-right: 1px solid rgba(255,255,255,0.08);
        }

        .history-chip {
            display: inline-block;
            padding: 0.35rem 0.8rem;
            margin: 0.2rem 0.2rem 0.2rem 0;
            border-radius: 999px;
            background: rgba(139, 92, 246, 0.15);
            color: #c4b5fd;
            font-size: 0.85rem;
            border: 1px solid rgba(139, 92, 246, 0.3);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_HEADING_RE = re.compile(r"^[\*\-]\s*\*\*(.+?)\*\*:?\s*$")


def _inline_bold(text: str) -> str:
    """Turn **text** into <strong>text</strong>."""
    return _BOLD_RE.sub(r"<strong>\1</strong>", text)


def bullets_to_html(text: str) -> str:
    """Convert the LLM's markdown (bullets + **bold**) into clean HTML so
    it renders correctly inside a custom styled <div> card.

    - "* **Category**:" style lines (entirely bold) become small section
      headings, like ChatGPT's grouped list style, instead of a bullet.
    - Regular "* " / "- " lines become real <li> bullets.
    - "**bold**" anywhere else is converted to real <strong> bold text.
    """
    lines = [line.strip() for line in text.strip().split("\n") if line.strip()]
    html_parts = []
    in_list = False

    for line in lines:
        heading_match = _HEADING_RE.match(line)
        if heading_match:
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            html_parts.append(f'<div class="summary-heading">{heading_match.group(1)}</div>')
            continue

        if line.startswith("- ") or line.startswith("* "):
            if not in_list:
                html_parts.append("<ul>")
                in_list = True
            html_parts.append(f"<li>{_inline_bold(line[2:].strip())}</li>")
        else:
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            html_parts.append(f"<p>{_inline_bold(line)}</p>")

    if in_list:
        html_parts.append("</ul>")
    return "\n".join(html_parts)


@st.cache_resource(show_spinner=False)
def load_pipeline(num_results: int):
    search_tool = TavilySearchResults(max_results=num_results)
    llm = ChatMistralAI(model="mistral-small-2506")
    prompt = ChatPromptTemplate.from_template(
        """
You are a helpful assistant.

Summarize the following news into clear, concise bullet points.
Use markdown bullet points ("- ") and keep each point short.

{news}
"""
    )
    chain = prompt | llm | StrOutputParser()
    return search_tool, chain


# -----------------------------------------------------------------------
# Session state
# -----------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []  # list of (query, result)

# -----------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    num_results = st.slider("Number of sources to search", min_value=2, max_value=10, value=5)
    st.markdown("---")
    st.markdown("### 🕒 Recent searches")
    if st.session_state.history:
        for q, _ in reversed(st.session_state.history[-8:]):
            st.markdown(f'<span class="history-chip">{q}</span>', unsafe_allow_html=True)
    else:
        st.caption("Your search history will show up here.")
    st.markdown("---")
    st.caption("Built with LangChain · Tavily · Mistral AI")

# -----------------------------------------------------------------------
# Hero header
# -----------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>📰 NewsLens AI</h1>
        <p>Ask about anything happening in the world — get a clean, bullet-point summary in seconds.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------
# Search bar
# -----------------------------------------------------------------------
col1, col2 = st.columns([5, 1])
with col1:
    query = st.text_input(
        "Search query",
        placeholder="e.g. is travelling to Dubai safe in 2026",
        label_visibility="collapsed",
    )
with col2:
    search_clicked = st.button("Summarize 🚀", use_container_width=True)

# -----------------------------------------------------------------------
# Run pipeline
# -----------------------------------------------------------------------
if search_clicked and query.strip():
    search_tool, chain = load_pipeline(num_results)
    result = None
    with st.spinner("🔎 Searching the web and summarizing..."):
        try:
            news_result = search_tool.run(query)
            result = chain.invoke({"news": news_result})
            st.session_state.history.append((query, result))
        except Exception as e:
            st.error(f"Something went wrong: {e}")

    if result:
        st.markdown(
            f"""
            <div class="result-card">
                <h3>Summary for: "{query}"</h3>
                {bullets_to_html(result)}
            </div>
            """,
            unsafe_allow_html=True,
        )
elif search_clicked:
    st.warning("Please enter a query first.")

# -----------------------------------------------------------------------
# Past results
# -----------------------------------------------------------------------
if len(st.session_state.history) > 1:
    st.markdown("### 📚 Past summaries")
    for q, r in reversed(st.session_state.history[:-1]):
        with st.expander(q):
            st.markdown(r)