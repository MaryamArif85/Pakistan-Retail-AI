import os, streamlit as st
import os, streamlit as st
try:
    for k in ["GROQ_API_KEY","GROQ_MODEL"]:
        if k in st.secrets: os.environ[k]=st.secrets[k]
except Exception:
    pass
from src.agents import ManagerAgent
from src.agents import ManagerAgent
st.set_page_config(page_title="Pakistan Retail AI", layout="wide")
st.title("Pakistan Retail AI")
@st.cache_resource
def load(): return ManagerAgent()
try:
    mgr=load(); st.success("Groq Ready" if mgr.llm.is_configured() else "Offline mode")
except Exception as e:
    st.error(f"Startup error: {e}"); st.stop()
q=st.text_input("Ask a question", placeholder="What is the company's refund policy?")
if st.button("Ask") and q.strip():
    with st.spinner("Agents working..."):
        r=mgr.ask(q.strip())
    st.write(r.get("answer") or r.get("response") or r)
    with st.expander("Details"): st.json(r)