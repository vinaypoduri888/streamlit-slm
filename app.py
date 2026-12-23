import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "vinaypoduri/vinayslm-small"

st.set_page_config(page_title="VinaySLM Demo", page_icon="🤖")


@st.cache_resource(show_spinner="Loading model...")
def load():
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True)
    model.eval()
    return tok, model


tok, model = load()

st.title("VinaySLM-small")
st.caption("A small language model I trained from scratch. Ask it about Vinay Poduri.")

examples = [
    "Who is Vinay Poduri?",
    "Where does Vinay work?",
    "What is Vinay's degree?",
]
choice = st.selectbox("Example questions", ["(custom)"] + examples)
question = st.text_input("Your question", "" if choice == "(custom)" else choice)

with st.sidebar:
    st.header("Generation settings")
    max_new = st.slider("Max new tokens", 10, 150, 60)
    sample = st.checkbox("Sample (random)", value=False)
    temp = st.slider("Temperature", 0.1, 1.5, 0.7, disabled=not sample)

if st.button("Generate", type="primary") and question.strip():
    prompt = f"Q:{question.strip()} A:"
    ids = tok(prompt, return_tensors="pt")
    kwargs = dict(max_new_tokens=max_new, do_sample=sample)
    if sample:
        kwargs["temperature"] = temp
    out = model.generate(**ids, **kwargs)
    text = tok.decode(out[0], skip_special_tokens=True)
    st.subheader("Output")
    st.write(text)
    st.caption(f"Prompt sent: `{prompt}`")
