# 🖐️ Sanket - ISL Translator: Live Sign Language Translation Demo

This folder contains the live inference engine for **Sanket - ISL Translator**, a dual-stream vision-to-text model that translates Indian Sign Language (ISL) gestures into fluent English sentences.

---

## 🚀 Quick Start

### 1. Prerequisites
Ensure you have **Python 3.9+** installed on your system. A GPU (NVIDIA) is highly recommended for real-time performance, but the system will fallback to CPU if necessary.

### 2. Activate Virtual Environment & Install Dependencies
This project uses a single shared virtual environment located at the root of the repository. Before running any scripts in this folder, ensure you have activated it:

**Windows:**
```bash
cd ..
venv\Scripts\activate
cd "Sanket - ISL Translator"
pip install -r requirements.txt
```

**Linux/Mac:**
```bash
cd ..
source venv/bin/activate
cd "Sanket - ISL Translator"
pip install -r requirements.txt
```

### 3. Model Weights & Cache (Mandatory)
The model requires specific pre-trained weights to function. Ensure you complete both steps:

1. **Main Checkpoint**: Download `model_best.pth` from our **[Hugging Face Repository](https://huggingface.co/ayush2635/sanket-isl-translator)** and place it inside the `Sanket - ISL Translator/weights/` folder.
2. **Local Cache**: The system requires the base Hugging Face models (`t5-base` and `timesformer`) to be pre-downloaded to your `cache/` folder to ensure fast offline loading. 
    - Open your terminal (with the venv activated) and run: `python setup_cache.py`
3. **Dataset Labels**: The system relies on `INCLUDE_Labels.csv` (located in this folder) to load the vocabulary for constrained decoding.

### 4. Configuration
Create or edit the `.env` file in this directory:
```env
GEMINI_API_KEY="your_api_key_here"
```
*Note: This key is used by the Gemini NLP engine to polish the raw sign language output into fluent English.*

---

## 🎮 How to Run

Launch the Streamlit dashboard:
```bash
streamlit run app.py
```

### 📸 Usage Instructions
1.  **Open Camera**: Click the "Open Camera" button in the dashboard.
2.  **Ready State**: A hardware window will appear showing your webcam feed with a 3D skeleton overlay.
3.  **Start Recording**: Press the **SPACEBAR** once to start recording your signs.
4.  **End Recording**: Press the **SPACEBAR** again when finished. 
    *   The system uses **Dynamic Chunk Boundary Detection** (wrist-drop logic) to automatically split your recording into individual words.
5.  **Inference**: The AI will process the video, decode the gestures using the Sanket - ISL Translator architecture, and then use Gemini to fix the grammar.

---

## 🧠 Architecture Overview
- **Vision Stream**: TimeSformer handles the 3D spatial-temporal RGB features.
- **Pose Stream**: A custom Transformer Encoder processes MediaPipe skeleton coordinates.
- **Fusion**: Gated Cross-Modal Fusion dynamically weights the importance of RGB vs. Pose data.
- **Decoder**: A T5-base model generates the final text sequence.
- **NLP Polish**: Google Gemini 1.5 Flash (via API) converts "gloss" outputs into natural English sentences.

---

## ⚠️ Troubleshooting
- **Camera not opening**: Ensure no other app (like Zoom or Teams) is using your webcam.
- **Low FPS**: If running on a CPU, the skeleton extraction may be slow. Ensure your laptop is plugged in and set to "High Performance" mode.
- **Missing Weights Error**: If you see a "Weights not found" error, verify the path `weights/model_best.pth` exists.
