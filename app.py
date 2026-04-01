import streamlit as st
import torch
import torch.nn.functional as F
st.set_page_config(page_title="Mini-Llama Shakespeare", page_icon="✍️")

@st.cache_resource
def load_model():
    checkpoint = torch.load('model.pth', map_location='cpu')
    chars = checkpoint['vocab']
    v_to_id = {c: i for i, c in enumerate(chars)}
    id_to_v = {i: c for i, c in enumerate(chars)}
    
    from train import MiniLLM 
    model = MiniLLM(**checkpoint['config'])
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    return model, v_to_id, id_to_v

model, v_to_id, id_to_v = load_model()

st.title("Shakespearean Mini-LLM")
st.write("A modern Transformer featuring RoPE, GQA, and SwiGLU.")

prompt = st.text_input("Enter starting text:", "ROMEO:")
temp = st.slider("Temperature (Randomness)", 0.1, 1.5, 0.8)
length = st.number_input("Tokens to generate", 50, 1000, 200)

if st.button("Generate"):
    context = torch.tensor([v_to_id.get(c, 0) for c in prompt], dtype=torch.long).unsqueeze(0)
    res_display = st.empty()
    generated_text = prompt
    
    for _ in range(length):
        logits, _ = model(context[:, -256:])
        logits = logits[:, -1, :] / temp
        probs = F.softmax(logits, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1)
        context = torch.cat((context, next_tok), dim=1)
        
        char = id_to_v[next_tok.item()]
        generated_text += char
        res_display.text_area("Output:", value=generated_text, height=400)