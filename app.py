import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image

# --- 1. CONFIGURATION & SETUP ---
st.set_page_config(page_title="Stop Sign Detector", page_icon="🛑")

# Title and Description
st.title("🛑 AI Stop Sign Detector")
st.markdown("""
    Upload an image or use your camera to detect objects.
    **Toggle the sidebar options** to filter for Stop Signs only!
""")

# --- 2. LOAD MODEL (Cached for speed) ---
@st.cache_resource
def load_model():
    # Downloads yolov8n.pt automatically if not present
    return YOLO("yolov8n.pt")

try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")

# --- 3. SIDEBAR SETTINGS ---
st.sidebar.header("Settings")
confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)
detection_mode = st.sidebar.radio("Detection Mode", ["Only Stop Signs", "Detect Everything"])

# --- 4. DETECTION LOGIC ---
def process_image(uploaded_image):
    # Convert PIL Image to numpy array (OpenCV format)
    image_np = np.array(uploaded_image)
    
    # Run YOLO detection
    results = model(image_np)

    # We will draw on a copy of the image
    output_image = image_np.copy()
    
    # Get the names of classes (0: person, 11: stop sign, etc.)
    names = model.names
    
    stop_sign_detected = False
    count = 0

    for result in results:
        boxes = result.boxes
        for box in boxes:
            # Get attributes
            x1, y1, x2, y2 = box.xyxy[0] # Coordinates
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            class_name = names[cls]

            # --- FILTERING LOGIC ---
            # Check Confidence Threshold first
            if conf < confidence_threshold:
                continue

            # Check Class based on user selection
            is_stop_sign = (class_name == "stop sign")
            
            if detection_mode == "Only Stop Signs" and not is_stop_sign:
                continue # Skip this object if it's not a stop sign

            # --- DRAWING ---
            count += 1
            if is_stop_sign:
                stop_sign_detected = True
                color = (255, 0, 0) # Red for Stop Sign
                label = f"STOP SIGN {int(conf*100)}%"
            else:
                color = (0, 255, 0) # Green for others
                label = f"{class_name.upper()} {int(conf*100)}%"

            # Draw Box
            cv2.rectangle(output_image, (x1, y1), (x2, y2), color, 3)
            
            # Draw Label Background
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(output_image, (x1, y1 - 20), (x1 + w, y1), color, -1)
            
            # Draw Text
            cv2.putText(output_image, label, (x1, y1 - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return output_image, count, stop_sign_detected

# --- 5. INPUT HANDLING ---
tab1, tab2 = st.tabs(["🖼️ Upload Image", "📸 Camera Input"])

input_image = None

with tab1:
    uploaded_file = st.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png'])
    if uploaded_file is not None:
        input_image = Image.open(uploaded_file)

with tab2:
    camera_file = st.camera_input("Take a picture")
    if camera_file is not None:
        input_image = Image.open(camera_file)

# --- 6. DISPLAY RESULTS ---
if input_image is not None:
    st.divider()
    st.write("### Detection Results")
    
    # Process
    result_img, count, found_stop = process_image(input_image)
    
    # Display the processed image
    st.image(result_img, caption="Processed Image", use_container_width=True)
    
    # Metrics
    if found_stop:
        st.success(f"✅ **STOP SIGN DETECTED!** (Confidence > {confidence_threshold})")
    else:
        if detection_mode == "Only Stop Signs":
            st.warning("No Stop Signs detected.")
        else:
            st.info(f"Detected {count} objects.")