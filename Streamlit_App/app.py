# Streamlit NYRA - refined app.py
import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
import time
import os
import re

# Try to import Google Gemini client; handle absent package gracefully
try:
    import google.generativeai as genai
    HAVE_GENAI = True
except Exception:
    HAVE_GENAI = False

# --- Configuration / Setup ---
st.set_page_config(
    page_title="NYRA",
    page_icon="💄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Ensure capture directory exists
CAPTURE_DIR = "Captured_Images"
os.makedirs(CAPTURE_DIR, exist_ok=True)

# Initialize Mediapipe face mesh safely
mp_face_mesh = mp.solutions.face_mesh
# Create face_mesh inside try/except so app won't completely crash on mediapipe issues
try:
    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)
except Exception:
    # Fallback to safer config if Graph parsing fails on some systems
    try:
        face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=False)
        st.warning("Mediapipe refined landmarks not available on this system; using fallback (no iris refinement).")
    except Exception:
        face_mesh = None
        st.error("Mediapipe FaceMesh failed to initialize. Some features will be disabled.")

# -- Landmark constants --
LEFT_CHEEK_CONTOUR = [234, 93, 132, 58, 172, 136, 150]
RIGHT_CHEEK_CONTOUR = [454, 323, 361, 288, 397, 365, 379]
UPPER_LIP = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 308, 415, 310, 312, 13, 82, 81, 80, 191, 78]
LOWER_LIP = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 402, 317, 14, 87, 178, 88, 95, 78, 61]
LEFT_EYESHADOW = [226, 247, 30, 29, 27, 28, 56, 190, 243, 173, 157, 158, 159, 160, 161, 246, 33, 130, 226]
RIGHT_EYESHADOW = [463, 414, 286, 258, 257, 259, 260, 467, 446, 359, 263, 466, 388, 387, 386, 385, 384, 398, 362, 463]

# Key landmark indices used for color extraction
SKIN_LANDMARK = 10
LEFT_IRIS = 468
RIGHT_IRIS = 473
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291]

# --- Utility functions ---
def bgr_to_hex(color):
    """Convert BGR tuple to HEX string."""
    return "#{:02x}{:02x}{:02x}".format(int(color[2]), int(color[1]), int(color[0]))

def hex_to_bgr(hex_color):
    hex_color = hex_color.lstrip("#")
    r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    return (b, g, r)

def color_swatch(hex_code):
    return f'<div style="display:inline-block;width:20px;height:20px;background-color:{hex_code};border-radius:3px;margin-right:5px;border:1px solid #ddd;"></div>'

def get_average_skin_tone(frame, points):
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(points, dtype=np.int32)], 255)
    mean_val = cv2.mean(frame, mask=mask)
    return (int(mean_val[0]), int(mean_val[1]), int(mean_val[2]))

# --- Sidebar UI (controls) ---
st.sidebar.title("📷 Webcam Controls")
if "webcam_enabled" not in st.session_state:
    st.session_state.webcam_enabled = False

if st.sidebar.button("🎥 Start Webcam" if not st.session_state.webcam_enabled else "🛑 Stop Webcam"):
    st.session_state.webcam_enabled = not st.session_state.webcam_enabled

if st.session_state.webcam_enabled:
    st.sidebar.success("Webcam is ON")
else:
    st.sidebar.error("Webcam is OFF")

# Capture button
if "capture_image" not in st.session_state:
    st.session_state.capture_image = False
if st.sidebar.button("📸 Capture & Save Image"):
    st.session_state.capture_image = True

st.sidebar.markdown("---")

# API key handling: Prefer st.secrets, else allow UI input (but don't require it)
api_key_from_secrets = None
try:
    api_key_from_secrets = st.secrets.get("GEMINI_API_KEY")
except Exception:
    api_key_from_secrets = None

st.sidebar.title("🌈 AI Color Analysis")
api_key_ui = st.sidebar.text_input("Enter Google Gemini API Key (optional)", type="password")
# Final effective key: secrets take precedence, otherwise UI input
effective_api_key = api_key_from_secrets or (api_key_ui if api_key_ui else None)

# Configure genai client if available and key present
if effective_api_key and HAVE_GENAI:
    try:
        genai.configure(api_key=effective_api_key)
    except Exception as e:
        st.sidebar.error("Failed to configure Gemini client. Check key and library.")
elif effective_api_key and not HAVE_GENAI:
    st.sidebar.warning("Gemini client library not installed; AI analysis will not run.")

if "analysis_done" not in st.session_state:
    st.session_state.analysis_done = False

generate_analysis = st.sidebar.button("Generate Color Analysis")
if st.sidebar.button("🔄 Reset AI Analysis", key="reset_ai_analysis"):
    st.session_state.analysis_done = False

st.sidebar.markdown("---")

# Makeup controls
st.sidebar.title("💄 Makeup Controls")
# Blush
if "blush_enabled" not in st.session_state:
    st.session_state.blush_enabled = False
if st.sidebar.button("Enable Blush" if not st.session_state.blush_enabled else "❌ Disable Blush"):
    st.session_state.blush_enabled = not st.session_state.blush_enabled
opacity_blush = st.sidebar.slider("Blush Intensity", 0.1, 1.0, 0.5)

predefined_skin_tones = {
    "Light Beige": "#FAD7B6",
    "Medium Beige": "#D2A679",
    "Olive": "#A67B5B",
    "Tan": "#C68642",
    "Deep Bronze": "#8D5524"
}

if "blush_color" not in st.session_state:
    st.session_state.blush_color = "#8D5524"
blush_color_mode = st.sidebar.radio("Blush Color Mode", ["Match Skin Tone", "Predefined Color", "Custom Color"])
if blush_color_mode == "Predefined Color":
    st.sidebar.markdown("**Choose a Skin Tone:**")
    cols = st.sidebar.columns(2)
    for idx, (name, hx) in enumerate(predefined_skin_tones.items()):
        with cols[idx % 2]:
            if st.button(name, key=f"blush_{name}"):
                st.session_state.blush_color = hx
            st.markdown(f'<div style="display:inline-block;background:{hx};width:24px;height:24px;border:1px solid #000;margin:4px;"></div>', unsafe_allow_html=True)
elif blush_color_mode == "Custom Color":
    st.session_state.blush_color = st.sidebar.color_picker("Choose Blush Color", st.session_state.blush_color)
blush_color = st.session_state.blush_color

# Lipstick
if "lipstick_enabled" not in st.session_state:
    st.session_state.lipstick_enabled = False
if st.sidebar.button("Enable Lipstick" if not st.session_state.lipstick_enabled else "❌ Disable Lipstick"):
    st.session_state.lipstick_enabled = not st.session_state.lipstick_enabled
lipstick_opacity = st.sidebar.slider("Lipstick Intensity", 0.1, 0.5, 0.2)
predefined_lipstick_colors = {
    "Classic Red": "#FF0000",
    "Berry Pink": "#C71585",
    "Nude": "#E3AA94",
    "Coral": "#FF7F50",
    "Wine": "#722F37"
}
if "lipstick_color" not in st.session_state:
    st.session_state.lipstick_color = "#FF0000"
lipstick_color_mode = st.sidebar.radio("Lipstick Color Mode", ["Predefined Color", "Custom Color"])
if lipstick_color_mode == "Predefined Color":
    st.sidebar.markdown("**Choose a Lipstick Shade:**")
    cols = st.sidebar.columns(2)
    for idx, (name, hx) in enumerate(predefined_lipstick_colors.items()):
        with cols[idx % 2]:
            if st.button(name, key=f"lip_{name}"):
                st.session_state.lipstick_color = hx
            st.markdown(f'<div style="display:inline-block;background:{hx};width:24px;height:24px;border:1px solid #000;margin:4px;"></div>', unsafe_allow_html=True)
else:
    st.session_state.lipstick_color = st.sidebar.color_picker("Choose Custom Lipstick Color", st.session_state.lipstick_color)
lipstick_color = st.session_state.lipstick_color

# Eyeshadow
if "eyeshadow_enabled" not in st.session_state:
    st.session_state.eyeshadow_enabled = False
if st.sidebar.button("Enable Eyeshadow" if not st.session_state.eyeshadow_enabled else "❌ Disable Eyeshadow"):
    st.session_state.eyeshadow_enabled = not st.session_state.eyeshadow_enabled
eyeshadow_color = st.sidebar.color_picker("Eyeshadow Color", "#FF69B4")
eyeshadow_opacity = st.sidebar.slider("Eyeshadow Intensity", 0.1, 0.3, 0.2)

# Enhancements
st.sidebar.markdown("---")
st.sidebar.title("✨ Face Enhancements")
smoothing_intensity = st.sidebar.slider("Smooth Skin Level", 0, 100, 30)
brightness_increase = st.sidebar.slider("Increase Brightness", 0, 100, 30)

# Demo fallback option (upload sample image)
use_sample_image = st.sidebar.checkbox("Use sample image (no webcam)", False)
sample_image_path = None
if use_sample_image:
    uploaded = st.sidebar.file_uploader("Upload a face image (optional)", type=["png", "jpg", "jpeg"])
    if uploaded is not None:
        # Save to temporary path
        sample_image_path = os.path.join(CAPTURE_DIR, f"sample_{int(time.time())}.png")
        with open(sample_image_path, "wb") as f:
            f.write(uploaded.getbuffer())

# --- Main UI ---
st.title("NYRA - Virtual AI Makeup Assistant")
FRAME_WINDOW = st.image(np.zeros((480, 640, 3), dtype=np.uint8), channels="RGB")

# --- Webcam / Processing loop ---
def safe_imwrite(path, frame_rgb):
    try:
        # convert RGB to BGR
        bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        return cv2.imwrite(path, bgr)
    except Exception:
        return False

# Helper to run AI analysis (non-blocking wrapper)
def run_gemini_analysis(skin_hex, iris_hex, lips_hex):
    # returns (success, analysis_text, hex_codes)
    if not HAVE_GENAI:
        return False, "Gemini client not installed", []
    if not effective_api_key:
        return False, "No Gemini API key configured", []
    if not all([skin_hex, iris_hex, lips_hex]):
        return False, "Missing detected colors", []
    prompt = (
        f"Provide an in-depth fashion, makeup, and color palette analysis for someone with "
        f"skin tone {skin_hex}, iris color {iris_hex}, and lip color {lips_hex}. "
        f"Suggest suitable clothing colors, makeup shades, and hair colors based on seasonal color theory. "
        f"Include HEX color codes for each recommendation in bullet points."
    )
    try:
        model = genai.GenerativeModel("gemini-2.5-flash")
        response = model.generate_content(prompt)
        analysis = getattr(response, "text", str(response))
        hex_codes = re.findall(r'#(?:[0-9a-fA-F]{3}){1,2}', analysis)
        return True, analysis, hex_codes
    except Exception as e:
        return False, f"AI error: {e}", []

# Start either webcam or sample image loop
display_frame = None  # ensure exists
skin_hex = iris_hex = lips_hex = None

# choose source: sample image or webcam
if use_sample_image and sample_image_path:
    # single-frame processing for demo image
    frame_bgr = cv2.imread(sample_image_path)
    if frame_bgr is None:
        st.error("Could not read uploaded sample image.")
    else:
        frame = frame_bgr.copy()
        # run detection once (mirror of loop body below) for static image
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if face_mesh:
            results = face_mesh.process(frame_rgb)
        else:
            results = None

        if results and results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                h, w, _ = frame.shape
                # extract colors with safe indexing
                try:
                    point = face_landmarks.landmark[SKIN_LANDMARK]
                    sx, sy = int(point.x * w), int(point.y * h)
                    skin_color = frame[sy, sx]
                    skin_hex = bgr_to_hex(skin_color)
                except Exception:
                    skin_hex = None
                try:
                    ip = face_landmarks.landmark[LEFT_IRIS]
                    ix, iy = int(ip.x * w), int(ip.y * h)
                    iris_color = frame[iy, ix]
                    iris_hex = bgr_to_hex(iris_color)
                except Exception:
                    iris_hex = None
                try:
                    lip_pts = np.array([[int(face_landmarks.landmark[i].x * w), int(face_landmarks.landmark[i].y * h)] for i in LIPS], np.int32)
                    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                    cv2.fillPoly(mask, [lip_pts], 255)
                    mean_lip = cv2.mean(frame, mask=mask)[:3]
                    lips_hex = bgr_to_hex((int(mean_lip[0]), int(mean_lip[1]), int(mean_lip[2])))
                except Exception:
                    lips_hex = None
        # Display the sample image (apply no makeup pipeline for speed)
        display_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        FRAME_WINDOW.image(display_frame)
else:
    # Webcam real-time loop
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("❌ Could not access the webcam.")
    else:
        try:
            while st.session_state.webcam_enabled:
                display_frame = None
                ret, frame = cap.read()
                if not ret or frame is None:
                    st.warning("Waiting for webcam frame...")
                    time.sleep(0.05)
                    continue

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = None
                if face_mesh:
                    try:
                        results = face_mesh.process(frame_rgb)
                    except Exception:
                        results = None

                # reset masks & detection color vars for each frame
                mask = np.zeros_like(frame, dtype=np.uint8)
                smoothed_frame = None
                brightened_frame = None

                if results and results.multi_face_landmarks:
                    for face_landmarks in results.multi_face_landmarks:
                        h, w, _ = frame.shape
                        # Extract skin, iris, lips safely
                        try:
                            sp = face_landmarks.landmark[SKIN_LANDMARK]
                            sx, sy = int(sp.x * w), int(sp.y * h)
                            skin_color = frame[sy, sx]
                            skin_hex = bgr_to_hex(skin_color)
                        except Exception:
                            skin_hex = None
                        try:
                            ip = face_landmarks.landmark[LEFT_IRIS]
                            ix, iy = int(ip.x * w), int(ip.y * h)
                            iris_color = frame[iy, ix]
                            iris_hex = bgr_to_hex(iris_color)
                        except Exception:
                            iris_hex = None
                        try:
                            lip_points = np.array([[int(face_landmarks.landmark[i].x * w), int(face_landmarks.landmark[i].y * h)] for i in LIPS], np.int32)
                            lip_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                            cv2.fillPoly(lip_mask, [lip_points], 255)
                            mean_lip = cv2.mean(frame, mask=lip_mask)[:3]
                            lips_hex = bgr_to_hex((int(mean_lip[0]), int(mean_lip[1]), int(mean_lip[2])))
                        except Exception:
                            lips_hex = None

                        # Apply blush
                        if st.session_state.blush_enabled:
                            try:
                                left_cheek_points = np.array([[int(face_landmarks.landmark[i].x * w), int(face_landmarks.landmark[i].y * h)] for i in LEFT_CHEEK_CONTOUR], np.int32)
                                right_cheek_points = np.array([[int(face_landmarks.landmark[i].x * w), int(face_landmarks.landmark[i].y * h)] for i in RIGHT_CHEEK_CONTOUR], np.int32)
                                if blush_color_mode == "Match Skin Tone" and skin_hex:
                                    left_cheek_color = get_average_skin_tone(frame, left_cheek_points)
                                    right_cheek_color = get_average_skin_tone(frame, right_cheek_points)
                                else:
                                    left_cheek_color = hex_to_bgr(blush_color)
                                    right_cheek_color = hex_to_bgr(blush_color)
                                blush_overlay = frame.copy()
                                cv2.fillPoly(blush_overlay, [left_cheek_points], left_cheek_color)
                                cv2.fillPoly(blush_overlay, [right_cheek_points], right_cheek_color)
                                blush_overlay = cv2.GaussianBlur(blush_overlay, (35, 35), 10)
                                mask_blush = np.zeros_like(frame, dtype=np.uint8)
                                cv2.fillPoly(mask_blush, [left_cheek_points], (255,255,255))
                                cv2.fillPoly(mask_blush, [right_cheek_points], (255,255,255))
                                mask_blush = cv2.GaussianBlur(mask_blush, (35,35), 10)
                                mask_blush = mask_blush.astype(float)/255
                                for c in range(3):
                                    frame[:,:,c] = frame[:,:,c] * (1 - mask_blush[:,:,c]*opacity_blush) + blush_overlay[:,:,c] * (mask_blush[:,:,c]*opacity_blush)
                            except Exception:
                                # swallow per-frame errors and continue
                                pass

                        # Apply lipstick & eyeshadow masks
                        try:
                            if st.session_state.lipstick_enabled:
                                upper_lip_points = np.array([[int(face_landmarks.landmark[i].x * w), int(face_landmarks.landmark[i].y * h)] for i in UPPER_LIP], np.int32)
                                lower_lip_points = np.array([[int(face_landmarks.landmark[i].x * w), int(face_landmarks.landmark[i].y * h)] for i in LOWER_LIP], np.int32)
                                lipstick_bgr = hex_to_bgr(lipstick_color)
                                cv2.fillPoly(mask, [upper_lip_points], lipstick_bgr)
                                cv2.fillPoly(mask, [lower_lip_points], lipstick_bgr)
                                if st.session_state.eyeshadow_enabled:
                                    eyeshadow_points = [
                                        np.array([[int(face_landmarks.landmark[i].x * w), int(face_landmarks.landmark[i].y * h)] for i in LEFT_EYESHADOW], np.int32),
                                        np.array([[int(face_landmarks.landmark[i].x * w), int(face_landmarks.landmark[i].y * h)] for i in RIGHT_EYESHADOW], np.int32)
                                    ]
                                    eye_bgr = hex_to_bgr(eyeshadow_color)
                                    for ep in eyeshadow_points:
                                        cv2.fillPoly(mask, [ep], eye_bgr)
                        except Exception:
                            pass

                # Blend & postprocess if mask or changes applied
                try:
                    # Blend masks onto the frame
                    frame = cv2.addWeighted(frame, 1, mask, lipstick_opacity, 0)
                    frame = cv2.addWeighted(frame, 1, mask, eyeshadow_opacity, 0)
                except Exception:
                    pass

                if frame is not None:
                    try:
                        smoothed_frame = cv2.bilateralFilter(frame, d=9, sigmaColor=smoothing_intensity, sigmaSpace=smoothing_intensity)
                    except Exception:
                        smoothed_frame = frame.copy()

                    try:
                        brightness_matrix = np.ones_like(smoothed_frame, dtype="uint8") * int(brightness_increase)
                        brightened_frame = cv2.add(smoothed_frame, brightness_matrix)
                    except Exception:
                        brightened_frame = smoothed_frame.copy()

                    # Convert to RGB for display if valid
                    try:
                        if brightened_frame is not None:
                            display_frame = cv2.cvtColor(brightened_frame, cv2.COLOR_BGR2RGB)
                        else:
                            display_frame = cv2.cvtColor(smoothed_frame, cv2.COLOR_BGR2RGB)
                    except Exception:
                        display_frame = None
                else:
                    display_frame = None

                # Save image if requested (only once per click)
                if st.session_state.capture_image and display_frame is not None:
                    timestamp = time.strftime("%Y%m%d-%H%M%S")
                    image_filename = os.path.join(CAPTURE_DIR, f"makeup_applied_{timestamp}.png")
                    success = safe_imwrite(image_filename, display_frame)
                    if success:
                        st.success(f"✅ Image saved as {image_filename}")
                    else:
                        st.error("❌ Failed to save the image.")
                    st.session_state.capture_image = False

                # Display the frame (or a friendly message)
                if display_frame is not None:
                    FRAME_WINDOW.image(display_frame, channels="RGB")
                else:
                    # show a placeholder if no frame
                    FRAME_WINDOW.image(np.zeros((480,640,3), dtype=np.uint8), channels="RGB")
                    # short sleep to avoid tight loop if camera has issues
                    time.sleep(0.03)

                # Trigger AI analysis if requested
                if generate_analysis and effective_api_key and not st.session_state.analysis_done:
                    if skin_hex and iris_hex and lips_hex:
                        ok, analysis, hex_codes = run_gemini_analysis(skin_hex, iris_hex, lips_hex)
                        if ok:
                            st.subheader("🌈 AI Color Analysis Result")
                            st.markdown(f"**Skin Color:** {color_swatch(skin_hex)} {skin_hex}", unsafe_allow_html=True)
                            st.markdown(f"**Iris Color:** {color_swatch(iris_hex)} {iris_hex}", unsafe_allow_html=True)
                            st.markdown(f"**Lip Color:** {color_swatch(lips_hex)} {lips_hex}", unsafe_allow_html=True)
                            st.markdown(analysis)
                            if hex_codes:
                                swatches = "".join([f'<div style="display:inline-block;margin:4px;">{color_swatch(h)}</div>' for h in hex_codes])
                                st.markdown(swatches, unsafe_allow_html=True)
                            st.session_state.analysis_done = True
                        else:
                            st.error(f"AI analysis failed: {analysis}")
                    else:
                        st.info("AI analysis requires detected skin, iris and lip colors. Make sure a face is visible.")

        finally:
            cap.release()
            st.session_state.analysis_done = False

# End of file
