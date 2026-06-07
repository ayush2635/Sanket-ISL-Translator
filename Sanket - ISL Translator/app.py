import warnings
import os

# Suppress harmless warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*nested tensors.*")
os.environ["GRPC_VERBOSITY"] = "ERROR"

import streamlit as st
import torch
import tempfile
from transformers import AutoTokenizer
import cv2
import mediapipe as mp

from architecture import DualStreamGMTFormer
from extract_features import process_continuous_video
from gemini_nlp import construct_sentence

# ----------------------------------------------------------------------
# 1. Page Configuration
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Sanket | Sign Language Translator",
    page_icon="🖐️",
    layout="wide"  # Using wide layout for maximum screen real estate
)

# Custom CSS for a beautiful AI aesthetic
st.markdown("""
    <style>
    .big-font {
        font-size: 50px !important;
        font-weight: bold;
        color: #4CAF50;
        text-align: center;
        margin-top: -20px;
    }
    .sub-text {
        text-align: center;
        color: #888888;
        font-size: 20px;
        margin-bottom: 30px;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<p class="big-font">Sanket Demo</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-text">Live Dual-Stream Vision-to-Text Translation</p>', unsafe_allow_html=True)
st.divider()

# ----------------------------------------------------------------------
# 2. Lazy-Load the Massive 1.3GB Model
# ----------------------------------------------------------------------
@st.cache_resource
def load_ai_engine():
    model_path = "weights/model_best.pth"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    cache_dir = os.path.join(os.path.dirname(__file__), 'cache')
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(cache_dir, 't5-base'))
    
    if not os.path.exists(model_path):
        return None, None, device
    
    model = DualStreamGMTFormer(t5_model_name='t5-base')
    checkpoint = torch.load(model_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    else:
        model.load_state_dict(checkpoint, strict=False)
        
    model.to(device)
    model.eval()
    return model, tokenizer, device

model, tokenizer, device = load_ai_engine()

if model is None:
    st.error("🚨 `weights/model_best.pth` was not found! Please place your 1.3GB trained checkpoint from AWS into the `/weights/` folder before launching.")
    st.stop()


def record_webcam_video(output_path="temp_recorded.mp4"):
    """
    Natively opens the laptop webcam utilizing OpenCV, rendering an infinite live mirror window.
    Wait dynamically for the user to press SPACEBAR to begin the physical MP4 tensor recording.
    Pressing SPACEBAR again logically terminates the array sequence and launches the AI inference Pipeline.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("🚨 CRITICAL: Hardware Webcam could not be accessed! Ensure your laptop lid is fully open.")
        return False

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = 30 # Standard recording framerate
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = None

    is_recording = False
    
    mp_holistic = mp.solutions.holistic
    mp_drawing = mp.solutions.drawing_utils
    
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while True:
            ret, frame = cap.read()
            if not ret: break
                
            # Mirror effect
            mirror_frame = cv2.flip(frame, 1)
            # CRITICAL: We legally mathematically MUST isolate a 100% clean copy of the frame!
            # The neural model has NOT been trained on bright green mathematical skeleton drawings! 
            # If we pass skeleton drawings to TimeSformer, it will hallucinate and crash.
            clean_frame = mirror_frame.copy() 
            
            # Draw MediaPipe UI
            rgb_frame = cv2.cvtColor(mirror_frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb_frame)
            mp_drawing.draw_landmarks(mirror_frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
            mp_drawing.draw_landmarks(mirror_frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(mirror_frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            
            if is_recording:
                # ONLY save the clean tensor copy to disk
                out.write(clean_frame)
                
                # Render recording text directly on the glass display
                cv2.putText(mirror_frame, "🔴 RECORDING...", (30, 50), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 0, 255), 2)
                cv2.putText(mirror_frame, "[SPACEBAR TO TRANSLATE]", (30, 90), cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 0, 255), 2)
                cv2.rectangle(mirror_frame, (0, 0), (width-1, height-1), (0, 0, 255), 10)
            else:
                cv2.putText(mirror_frame, "🟢 READY [PRESS SPACEBAR TO START]", (30, 60), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 0), 2)

            cv2.imshow("Sanket Live AI Vision", mirror_frame)

            key = cv2.waitKey(1) & 0xFF
            
            if key == 32: # SPACEBAR (ASCII 32)
                is_recording = not is_recording
                if is_recording:
                    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
                else:
                    break # Finished recording! Break the mathematical loop matrix instantly.
                    
            if key == 27: # ESC key abort
                if out: out.release()
                cap.release()
                cv2.destroyAllWindows()
                return False

    cap.release()
    if out: out.release()
    cv2.destroyAllWindows()
    return True

# ----------------------------------------------------------------------
# 3. The Live Interface
# ----------------------------------------------------------------------

if 'active_video' not in st.session_state:
    st.session_state['active_video'] = None

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("### 🎥 Launch Spacebar Engine")
    st.info("Because web browsers cannot natively capture the physical **Spacebar** key to control an AI pipeline cleanly, the camera will launch a hardware window!")
    
    if st.button("Open Camera", use_container_width=True, type="primary"):
        temp_recording_path = "temp_recorded.mp4"
        success = record_webcam_video(temp_recording_path)
        
        if success:
            st.success("✅ Phrase captured! Starting auto-translation...")
            st.session_state['active_video'] = temp_recording_path
            
            # Immediately trigger a streamlit rerun to physically force column 2 to execute!
            st.rerun() 

with col2:
    st.markdown("### 🧠 Live Translation Engine")
    
    if st.session_state['active_video'] is None:
        st.write("👈 Waiting for you to record a sign language phrase...")

    # Instantly trigger Neural Translation mathematically avoiding UI buttons
    if st.session_state['active_video'] is not None:
        
        with st.spinner('Extracting 3D Skeletons & Spatial Frames...'):
            try:
                chunked_tensors = process_continuous_video(st.session_state['active_video'], frames_per_chunk=8)
            except Exception as e:
                st.error(f"Error extracting geometry: {e}")
                st.stop()
                
            # Clean up the mp4
            if os.path.exists(st.session_state['active_video']):
                try:
                    os.remove(st.session_state['active_video'])
                except:
                    pass
            # Clear state so it doesn't loop infinitely
            st.session_state['active_video'] = None
            
        with st.spinner('Sanket Neural Brain is decoding...'):
            raw_translations = []

            for chunk_idx, (video_tensor, pose_tensor) in enumerate(chunked_tensors):
                v_tensor = video_tensor.to(device)
                p_tensor = pose_tensor.to(device)

                # Test-Time Augmentation: Run 3 passes per chunk and pick most common prediction
                tta_predictions = []
                from torchvision.transforms.functional import hflip, adjust_brightness

                # Pass 1: Original
                with torch.no_grad():
                    pred1 = model.generate_translation(
                        video_frames=v_tensor, pose_data=p_tensor,
                        tokenizer=tokenizer, max_length=15
                    )
                if pred1.strip(): tta_predictions.append(pred1.strip())

                # Pass 2: Horizontally Flipped (mirror)
                try:
                    v_flipped = hflip(v_tensor.squeeze(0)).unsqueeze(0)
                    with torch.no_grad():
                        pred2 = model.generate_translation(
                            video_frames=v_flipped, pose_data=p_tensor,
                            tokenizer=tokenizer, max_length=15
                        )
                    if pred2.strip(): tta_predictions.append(pred2.strip())
                except Exception:
                    pass

                # Pass 3: Slightly Brightened
                try:
                    v_bright = adjust_brightness(v_tensor.squeeze(0), brightness_factor=1.2).unsqueeze(0)
                    with torch.no_grad():
                        pred3 = model.generate_translation(
                            video_frames=v_bright, pose_data=p_tensor,
                            tokenizer=tokenizer, max_length=15
                        )
                    if pred3.strip(): tta_predictions.append(pred3.strip())
                except Exception:
                    pass

                # Majority voting: pick most common prediction across 3 passes
                if tta_predictions:
                    from collections import Counter
                    chunk_text = Counter(tta_predictions).most_common(1)[0][0]
                    raw_translations.append(chunk_text)

            # Majority voting across adjacent duplicate chunks (sliding window dedup)
            deduped = []
            for word in raw_translations:
                if not deduped or word != deduped[-1]:
                    deduped.append(word)

            final_raw_string = " ".join(deduped).strip()

            if not final_raw_string:
                final_raw_string = "NO WORDS PREDICTED BY THE UNTRAINED .PTH MODEL"
        
        # Show T5 raw output IMMEDIATELY
        st.markdown(f"""
<div style="background-color: #f0f2f6; padding: 20px; border-radius: 10px; text-align: center; margin-top: 20px;">
<p style="color: #555555; text-transform: uppercase; font-size: 12px; letter-spacing: 2px;">T5 Raw Sequence Output</p>
<p style="color: grey; font-size: 16px;">[{final_raw_string}]</p>
</div>
""", unsafe_allow_html=True)

        # Now run Gemini (result appears below once ready)
        gemini_placeholder = st.empty()
        gemini_placeholder.info("⏳ Gemini Syntax Engine is polishing English grammar...")
        
        vocab_list = model.vocab_list if hasattr(model, 'vocab_list') else None
        final_fluent_sentence = construct_sentence(final_raw_string, vocab_list=vocab_list)
        
        gemini_placeholder.markdown(f"""
<div style="background-color: #e8f5e9; padding: 20px; border-radius: 10px; text-align: center; margin-top: 10px;">
<p style="color: #4CAF50; text-transform: uppercase; font-size: 14px; font-weight: bold; letter-spacing: 2px;">Gemini Syntax Builder</p>
<p style="color: black; font-size: 32px; font-weight: bold; line-height: 1.4;">"{final_fluent_sentence}"</p>
</div>
""", unsafe_allow_html=True)

