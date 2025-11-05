import streamlit as st
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from gtts import gTTS
import io
import base64
import time

# Modern page setup
st.set_page_config(
    page_title="AI Translator",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="auto"
)

# Supported languages
LANGUAGES = {
    "English": "en",
    "Hindi": "hi",
    "Marathi": "mr",
    "Tamil": "ta",
    "Telugu": "te",
    "Bengali": "bn",
    "Gujarati": "gu",
    "Kannada": "kn",
    "Malayalam": "ml",
    "Punjabi": "pa",
    "Urdu": "ur"
}

# Modern dark theme with purple accents
st.markdown("""
<style>
    /* Global styles */
    .stApp {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        color: white;
    }
    
    /* Hide default elements */
    .stDeployButton, #MainMenu, header {
        display: none;
    }
    
    /* Main container */
    .main-container {
        max-width: 900px;
        margin: 0 auto;
        padding: 2rem;
    }
    
    /* Header styling */
    .app-header {
        text-align: center;
        padding: 2rem 0;
        margin-bottom: 2rem;
    }
    
    .app-title {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(90deg, #00d2ff, #3a7bd5, #00d2ff);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: shine 3s linear infinite;
        margin-bottom: 0.5rem;
    }
    
    @keyframes shine {
        to { background-position: 200% center; }
    }
    
    .app-subtitle {
        color: #b8d4f1;
        font-size: 1.2rem;
        font-weight: 300;
    }
    
    /* Card styling */
    .card {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 2rem;
        margin: 1.5rem 0;
        border: 1px solid rgba(255, 255, 255, 0.2);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
    }
    
    /* Language selector styling */
    .language-selector {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 2rem;
        margin: 2rem 0;
    }
    
    .language-box {
        background: rgba(255, 255, 255, 0.15);
        border-radius: 15px;
        padding: 1.5rem;
        min-width: 200px;
        text-align: center;
        border: 1px solid rgba(255, 255, 255, 0.3);
        transition: all 0.3s ease;
    }
    
    .language-box:hover {
        background: rgba(255, 255, 255, 0.2);
        transform: translateY(-5px);
    }
    
    .language-label {
        font-size: 0.9rem;
        color: #b8d4f1;
        margin-bottom: 0.5rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .language-value {
        font-size: 1.2rem;
        font-weight: 600;
        color: white;
    }
    
    /* Swap button */
    .swap-btn {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border: none;
        border-radius: 50%;
        width: 60px;
        height: 60px;
        display: flex;
        align-items: center;
        justify-content: center;
        cursor: pointer;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        font-size: 1.5rem;
        color: white;
    }
    
    .swap-btn:hover {
        transform: rotate(180deg);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    /* Text area styling */
    .stTextArea > div > div > textarea {
        background: rgba(255, 255, 255, 0.1) !important;
        border: 1px solid rgba(255, 255, 255, 0.3) !important;
        border-radius: 15px !important;
        color: white !important;
        font-size: 1.1rem !important;
        padding: 1rem !important;
    }
    
    .stTextArea > div > div > textarea::placeholder {
        color: rgba(255, 255, 255, 0.6) !important;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border: none;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        color: white;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #00d2ff 0%, #3a7bd5 100%);
        box-shadow: 0 4px 15px rgba(0, 210, 255, 0.4);
    }
    
    .stButton > button[kind="primary"]:hover {
        box-shadow: 0 6px 20px rgba(0, 210, 255, 0.6);
    }
    
    /* Selectbox styling */
    .stSelectbox > div > div > select {
        background: rgba(255, 255, 255, 0.1) !important;
        border: 1px solid rgba(255, 255, 255, 0.3) !important;
        border-radius: 10px !important;
        color: white !important;
        padding: 0.75rem !important;
    }
    
    /* Translation result styling */
    .translation-result {
        background: rgba(255, 255, 255, 0.15);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        border-left: 4px solid #00d2ff;
        font-size: 1.1rem;
        line-height: 1.6;
        color: white;
    }
    
    /* Status messages */
    .stSuccess {
        background: rgba(76, 175, 80, 0.2) !important;
        border: 1px solid rgba(76, 175, 80, 0.5) !important;
        border-radius: 10px !important;
        color: white !important;
    }
    
    .stError {
        background: rgba(244, 67, 54, 0.2) !important;
        border: 1px solid rgba(244, 67, 54, 0.5) !important;
        border-radius: 10px !important;
        color: white !important;
    }
    
    .stWarning {
        background: rgba(255, 152, 0, 0.2) !important;
        border: 1px solid rgba(255, 152, 0, 0.5) !important;
        border-radius: 10px !important;
        color: white !important;
    }
    
    .stInfo {
        background: rgba(33, 150, 243, 0.2) !important;
        border: 1px solid rgba(33, 150, 243, 0.5) !important;
        border-radius: 10px !important;
        color: white !important;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 2rem;
        color: #b8d4f1;
        font-size: 0.9rem;
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: white;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    /* Action buttons container */
    .action-buttons {
        display: flex;
        justify-content: center;
        gap: 1rem;
        margin: 2rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Main container
st.markdown('<div class="main-container">', unsafe_allow_html=True)

# Animated header
st.markdown("""
<div class="app-header">
    <h1 class="app-title">🌐 AI Language Translator</h1>
    <p class="app-subtitle">Break language barriers with advanced AI technology</p>
</div>
""", unsafe_allow_html=True)

# Language selection with modern design
st.markdown("""
<div class="card">
    <div class="language-selector">
        <div class="language-box">
            <div class="language-label">From</div>
            <div class="language-value">English</div>
        </div>
        <div class="swap-btn">⇄</div>
        <div class="language-box">
            <div class="language-label">To</div>
            <div class="language-value">Hindi</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Actual language selectors (hidden but functional)
col1, col2, col3 = st.columns([1, 0.5, 1])

with col1:
    source_lang = st.selectbox(
        "Source Language",
        list(LANGUAGES.keys()),
        index=0,
        key="source_lang",
        label_visibility="collapsed"
    )

with col3:
    target_lang_options = [lang for lang in LANGUAGES.keys() if lang != source_lang]
    target_lang = st.selectbox(
        "Target Language",
        target_lang_options,
        index=0,
        key="target_lang",
        label_visibility="collapsed"
    )

# Swap functionality
if st.button("", key="swap_hidden"):
    st.session_state.swap_lang = True
    st.rerun()

if "swap_lang" in st.session_state and st.session_state.swap_lang:
    st.session_state.swap_lang = False
    temp = source_lang
    source_lang = target_lang
    target_lang = temp

# Input section
st.markdown("""
<div class="card">
    <div class="section-header">
        <span>📝</span>
        <span>Enter Your Text</span>
    </div>
</div>
""", unsafe_allow_html=True)

input_text = st.text_area(
    "",
    height=150,
    placeholder="Type or paste your text here...",
    key="input_text",
    label_visibility="collapsed"
)

# Action buttons
st.markdown('<div class="action-buttons">', unsafe_allow_html=True)
col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    translate_button = st.button("🔤 Translate", type="primary", use_container_width=True)

with col2:
    clear_button = st.button("🗑️ Clear", use_container_width=True)

with col3:
    copy_button = st.button("📋 Copy", use_container_width=True)

st.markdown('</div>', unsafe_allow_html=True)

# Translation logic
if translate_button and input_text:
    with st.spinner("🔄 Translating..."):
        try:
            # Get the right model
            source_code = LANGUAGES[source_lang]
            target_code = LANGUAGES[target_lang]
            
            # Model selection
            if source_code == "en" and target_code in ["hi", "mr", "ta", "te", "bn", "gu", "kn", "ml", "pa", "ur"]:
                model_name = f"Helsinki-NLP/opus-mt-en-{target_code}"
            elif target_code == "en" and source_code in ["hi", "mr", "ta", "te", "bn", "gu", "kn", "ml", "pa", "ur"]:
                model_name = f"Helsinki-NLP/opus-mt-{source_code}-en"
            else:
                model_name = "facebook/m2m100_418M"
            
            # Translate
            if model_name == "facebook/m2m100_418M":
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
                tokenizer.src_lang = source_code
                encoded_text = tokenizer(input_text, return_tensors="pt")
                generated_tokens = model.generate(**encoded_text, forced_bos_token_id=tokenizer.lang_code_to_id[target_code])
                translation = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
            else:
                translator = pipeline("translation", model=model_name)
                result = translator(input_text)
                translation = result[0]['translation_text']
            
            # Store and show result
            st.session_state.translation = translation
            st.success("✅ Translation completed successfully!")
            
        except Exception as e:
            st.error(f"❌ Translation failed: {str(e)}")

# Show translation result
if "translation" in st.session_state:
    st.markdown("""
    <div class="card">
        <div class="section-header">
            <span>✨</span>
            <span>Translation Result</span>
        </div>
        <div class="translation-result">
    """, unsafe_allow_html=True)
    
    st.write(st.session_state.translation)
    
    st.markdown("""
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Additional actions
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📋 Copy Translation", use_container_width=True):
            st.code(st.session_state.translation)
            st.info("📋 Text copied! Use Ctrl+C to copy to clipboard.")
    
    with col2:
        if st.button("🔊 Speak Translation", use_container_width=True):
            try:
                target_code = LANGUAGES[target_lang]
                if target_code in ["mr", "ta", "te", "bn", "gu", "kn", "ml", "pa", "ur"]:
                    target_code = "hi"
                
                tts = gTTS(text=st.session_state.translation, lang=target_code, slow=False)
                mp3_fp = io.BytesIO()
                tts.write_to_fp(mp3_fp)
                mp3_fp.seek(0)
                b64 = base64.b64encode(mp3_fp.read()).decode()
                
                st.markdown(f"""
                <div style="text-align: center; margin: 1rem 0;">
                    <audio controls autoplay>
                        <source src="data:audio/mp3;base64,{b64}" type="audio/mp3">
                    </audio>
                </div>
                """, unsafe_allow_html=True)
            except Exception as e:
                st.error(f"❌ Audio generation failed: {str(e)}")

# Clear functionality
if clear_button:
    st.session_state.input_text = ""
    if "translation" in st.session_state:
        del st.session_state.translation
    st.rerun()

# Footer
st.markdown("""
<div class="footer">
    <p> Made with by Bug Detectors Team | Powered by AI</p>
</div>
""", unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)