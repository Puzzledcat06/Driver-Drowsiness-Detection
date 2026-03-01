import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import os
import yaml
import cv2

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
                        
                        # Preprocess Image: Convert PIL to OpenCV format
                        open_cv_image = np.array(image)
                        # RGB to BGR for OpenCV
                        open_cv_image = open_cv_image[:, :, ::-1].copy() 
                        
                        # Initialize Face Detector
                        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
                        gray = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2GRAY)
                        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
                        
                        if len(faces) > 0:
                            # Use the first detected face found
                            (x, y, w, h) = faces[0]
                            st.success(f"Face detected! Analyzing facial features independently...")
                            face_roi = open_cv_image[y:y+h, x:x+w]
                            
                            # Geometrically extract regions (Top Left, Top Right, Bottom Center)
                            left_eye_roi = face_roi[int(h*0.15):int(h*0.55), int(w*0.1):int(w*0.5)]
                            right_eye_roi = face_roi[int(h*0.15):int(h*0.55), int(w*0.5):int(w*0.9)]
                            mouth_roi = face_roi[int(h*0.6):int(h*1.0), int(w*0.2):int(w*0.8)]
                            
                            # Show the cropped regions on the UI
                            st.image([left_eye_roi[:, :, ::-1], right_eye_roi[:, :, ::-1], mouth_roi[:, :, ::-1]], 
                                     caption=["Left Eye", "Right Eye", "Mouth"], width=100)
                            
                            rois = {
                                "Left Eye": left_eye_roi, 
                                "Right Eye": right_eye_roi, 
                                "Mouth": mouth_roi
                            }
                        else:
                            st.warning("No clear face detected in the image. Falling back to analyzing the entire frame.")
                            rois = {"Full Frame": np.array(image)[:, :, ::-1]} # BGR format
                        
                        predictions = {}
                        for name, roi in rois.items():
                            if roi.size == 0: continue
                            
                            # Resize exact interpolation used during training
                            # Convert BGR back to RGB for tf.image
                            img_tensor = tf.convert_to_tensor(roi[:, :, ::-1], dtype=tf.float32)
                            img_resized = tf.image.resize(img_tensor, config['data']['image_size'])
                            
                            # Scale properly [0, 1]
                            img_scaled = img_resized / 255.0 
                            img_batch = tf.expand_dims(img_scaled, axis=0) # Add batch dimension
                            
                            # Infer
                            preds = model.predict(img_batch)[0]
                            
                            # Mask predictions to feature-specific domains
                            if "Eye" in name:
                                allowed = ['Open', 'Closed']
                            elif "Mouth" in name:
                                allowed = ['yawn', 'no_yawn']
                            else:
                                allowed = classes
                                
                            filtered_preds = {c: preds[classes.index(c)] for c in allowed}
                            best_class = max(filtered_preds, key=filtered_preds.get)
                            
                            # Normalize confidence (relative to allowed classes)
                            total_prob = sum(filtered_preds.values())
                            confidence = filtered_preds[best_class] / total_prob if total_prob > 0 else 0
                            
                            predictions[name] = {
                                "class": best_class,
                                "confidence": confidence
                            }
                        
                        # Aggregation Logic
                        is_yawning = any(p["class"] == "yawn" for p in predictions.values())
                        is_closed = any(p["class"] == "Closed" for p in predictions.values())
                        
                        if is_closed:
                            fatigue_state = "Severe"
                        elif is_yawning:
                            fatigue_state = "Mild"
                        else:
                            fatigue_state = "Alert"
                        
                        # Display Results
                        with col2:
                            st.header("2. Inference Results")
                            
                            st.write("##### Independent Feature Analysis")
                            for feature, data in predictions.items():
                                st.info(f"**{feature}:** `{data['class']}` ({data['confidence']:.2%})")
                            
                            st.write("##### Aggregated Fatigue State")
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
