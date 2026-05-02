import streamlit as st
import pickle
import numpy as np

# --- PAGE SETUP ---
st.set_page_config(page_title="HealthPredict AI", page_icon="🩺", layout="wide")

# --- CLEAN & STYLISH CSS ---
st.markdown("""
    <style>
    /* 1. Main Background */
    .stApp {
        background-color: #0a192f;
    }
    
    /* 2. Professional Sidebar */
    [data-testid="stSidebar"] {
        background-color: #112240;
        border-right: 1px solid #233554;
    }

    /* 3. Title and Headers */
    h1, h2, h3 {
        color: #64ffda !important;
        font-family: 'Inter', sans-serif;
    }

    /* 4. White Text for clarity */
    .stMarkdown, p, b, label {
        color: #ccd6f6 !important;
    }

    /* 5. Clean Input Boxes */
    input, select {
        background-color: #112240 !important;
        color: #64ffda !important;
        border: 1px solid #233554 !important;
    }

    /* 6. Action Button */
    .stButton>button {
        background-color: #64ffda;
        color: #0a192f !important;
        font-weight: bold;
        border-radius: 5px;
        border: none;
        padding: 10px 25px;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #48d1cc;
        transform: scale(1.02);
    }
    </style>
    """, unsafe_allow_html=True)

# --- MODEL LOADING ---
@st.cache_resource
def load_data():
    with open('disease_model.pkl', 'rb') as f:
        return pickle.load(f)

res = load_data()
model, symptoms = res['model'], res['symptoms']

# --- SESSION LOGIC ---
if 'flow' not in st.session_state: st.session_state.flow = "reg"

def set_flow(target):
    st.session_state.flow = target
    st.rerun()

# --- MAIN UI ---
st.title("🩺 HealthPredict AI Dashboard")
st.markdown("---")

# STEP 1: PATIENT REGISTRATION
if st.session_state.flow == "reg":
    st.subheader("Phase 1: Patient Entry")
    
    col1, col2 = st.columns([1, 1])
    with col1:
        name = st.text_input("Full Name", placeholder="e.g. John Doe")
        age = st.number_input("Age", 1, 115, 25)
    with col2:
        blood = st.selectbox("Blood Group", ["A+", "A-", "B+", "B-", "O+", "O-", "AB+", "AB-"])
        st.write("Please ensure the above information is accurate for the medical report.")

    if st.button("Submit Patient Data"):
        if name:
            st.session_state.p_data = {"name": name, "age": age, "blood": blood}
            set_flow("confirm")
        else:
            st.error("Missing Field: Patient Name is required.")

# STEP 2: CONFIRMATION
elif st.session_state.flow == "confirm":
    st.subheader("Phase 2: Data Verification")
    
    p = st.session_state.p_data
    st.markdown(f"""
    ### Review Details:
    * **Name:** {p['name']}
    * **Age:** {p['age']}
    * **Blood Type:** {p['blood']}
    """)
    
    c1, c2 = st.columns([0.2, 1])
    with c1:
        if st.button("Back"): set_flow("reg")
    with c2:
        if st.button("Confirm & Proceed to Symptoms"): set_flow("diag")

# STEP 3: SYMPTOM SELECTION & RESULT
elif st.session_state.flow == "diag":
    st.subheader("Phase 3: Clinical Symptoms")
    st.write(f"Evaluating Patient: **{st.session_state.p_data['name']}**")
    
    display_list = [s.replace('_', ' ').title() for s in symptoms]
    selected = st.multiselect("Select all symptoms being reported:", display_list)
    
    if st.button("Generate Diagnostic Result"):
        if selected:
            vec = np.zeros(len(symptoms))
            for s in selected:
                orig = s.replace(' ', '_').lower()
                if orig in symptoms: vec[symptoms.index(orig)] = 1
            
            prediction = model.predict([vec])[0]
            
            st.markdown("---")
            st.success(f"### Result: The model predicts {prediction}")
            st.warning("Educational Purpose Only: Please consult a physician for official medical advice.")
            
            if st.button("Check Another Patient"):
                st.session_state.clear()
                st.rerun()
        else:
            st.error("Action Required: Please select at least one symptom.")