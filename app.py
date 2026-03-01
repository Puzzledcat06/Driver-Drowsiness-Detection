import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import os
import yaml

# Page Config
st.set_page_config(page_title="Driver Drowsiness Detector", page_icon="🚗", layout="wide")

# Constants
MODEL_PATH = "models/mobilenetv2_ft.h5"
CONFIG_PATH = "configs/config.yaml"

# Load Config
@st.cache_resource
def load_config(path=CONFIG_PATH):
    with open(path, "r") as f:
        return yaml.safe_load(f)

# Load Model
@st.cache_resource
def load_model(path=MODEL_PATH):
    if not os.path.exists(path):
        return None
    return tf.keras.models.load_model(path)

config = load_config()
classes = config['data']['classes']
alert_mapping = config['fusion']['alert_mapping']
model = load_model()

# Header
st.title("🚗 Driver Drowsiness Detection System")
st.markdown("An industry-grade Computer Vision pipeline built to monitor facial landmarks and infer driver fatigue in real-time.")

with st.expander("ℹ️ About the Project"):
    st.write("""
        This application utilizes a fine-tuned MobileNetV2 architecture to classify facial states into 4 categories:
        - `Open`: Eyes open and alert.
        - `Closed`: Eyes closed.
        - `Yawn`: Driver is actively yawning.
        - `No Yawn`: Neutral mouth state.
        
        The model achieved an **84% Accuracy** and **0.82 F1-Score** during its evaluation.
    """)

# Main Input Layout
col1, col2 = st.columns([1, 1])

with col1:
    st.header("1. Upload Image")
    uploaded_file = st.file_uploader("Upload a facial frame of a driver (jpg, png)", type=["jpg", "png", "jpeg"])
    
    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption="Uploaded Image", use_container_width=True)
            
            # Predict Button
            if st.button("Analyze Drowsiness Level", use_container_width=True, type="primary"):
                if model is None:
                    st.error(f"Error: Could not load model at `{MODEL_PATH}`.")
                else:
                    with st.spinner("Analyzing frame..."):
                        # Preprocess Image
                        # Preprocess Image to match training exact interpolation
                        img_array = tf.keras.utils.img_to_array(image)
                        img_resized = tf.image.resize(img_array, config['data']['image_size'])
                        img_array = img_resized / 255.0  # Normalize to [0, 1] 
                        img_array = np.expand_dims(img_array, axis=0) # Add batch dimension
                        
                        # Infer
                        predictions = model.predict(img_array)
                        class_idx = np.argmax(predictions[0])
                        confidence = np.max(predictions[0])
                        class_name = classes[class_idx]
                        
                        # Fusion Logic Mapping
                        state = "Alert"
                        if class_name in ['Open', 'no_yawn']:
                            state_idx = 0
                        elif class_name == 'yawn':
                            state_idx = 1
                        else:  # 'Closed'
                            state_idx = 2
                        
                        fatigue_state = alert_mapping.get(state_idx, "Unknown")
                        
                        # Display Results
                        with col2:
                            st.header("2. Inference Results")
                            
                            st.write("##### Raw Neural Network Output")
                            st.info(f"**Predicted Class:** `{class_name}` \\n**Confidence:** `{confidence:.2%}`")
                            
                            st.write("##### Inferred Fatigue State")
                            if fatigue_state == "Alert":
                                st.success(f"🟢 **{fatigue_state.upper()}** - Driver is focused.")
                            elif fatigue_state == "Mild":
                                st.warning(f"🟡 **{fatigue_state.upper()}** - Warning: Driver is showing signs of fatigue.")
                            else:
                                st.error(f"🔴 **{fatigue_state.upper()}** - CRITICAL: Driver is dangerously drowsy!")
                                
        except Exception as e:
            st.error(f"Error processing image: {e}")

# Dashboard Data 
st.markdown("---")
st.header("📊 Model Metrics Dashboard")
dash_col1, dash_col2 = st.columns(2)

with dash_col1:
    st.subheader("Confusion Matrix")
    cm_path = "reports/confusion_matrices/mobilenetv2_cm.png"
    if os.path.exists(cm_path):
        st.image(cm_path, caption="MobileNetV2 Validation Set Confusion Matrix", use_container_width=True)
    else:
        st.warning("Confusion matrix not found. Run model evaluation first.")

with dash_col2:
    st.subheader("Fatigue Progression Over Time")
    curve_path = "reports/fatigue_curve.png"
    if os.path.exists(curve_path):
        st.image(curve_path, caption="Simulated 30-minute Driving Fatigue Progression", use_container_width=True)
    else:
        st.warning("Fatigue curve not found. Run progression simulation first.")

st.markdown("---")
st.caption("Developed by Prabhakar | Powered by TensorFlow & Streamlit")
