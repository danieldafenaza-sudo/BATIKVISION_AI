
import json
import html
import hashlib
import base64
from pathlib import Path
from datetime import datetime
import streamlit as st
import numpy as np
import tensorflow as tf
import pandas as pd
from PIL import Image

# ==========================================================
# BATIKVISION AI - CONFIGURATION
# ==========================================================
BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
CSS_PATH = ASSETS_DIR / "css" / "style.css"
JS_PATH = ASSETS_DIR / "js" / "script.js"
MODEL_PATH = BASE_DIR / "batikvision_mobilenetv2.keras"
METADATA_PATH = BASE_DIR / "metadata.json"
CONFUSION_MATRIX_PATH = BASE_DIR / "confusion_matrix.npy"
IMAGE_SIZE = (128, 128)
MAX_HISTORY = 50

st.set_page_config(
    page_title="BATIKVISION AI | Intelligence Dashboard",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# LOAD CSS AND FONTS
# ==========================================================
def load_css():
    if CSS_PATH.exists():
        css_content = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(
            f"<style>{css_content}</style>",
            unsafe_allow_html=True
        )
    else:
        st.warning("File assets/css/style.css tidak ditemukan.")

def load_fonts():
    st.markdown(
        """
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap" rel="stylesheet">
        """,
        unsafe_allow_html=True
    )

load_css()
load_fonts()

# ==========================================================
# LOAD MODEL AND METADATA
# ==========================================================
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PATH}")
    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

@st.cache_data
def load_metadata():
    if not METADATA_PATH.exists():
        raise FileNotFoundError("metadata.json tidak ditemukan.")
    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)

try:
    model = load_model()
    metadata = load_metadata()
    CLASSES = metadata["classes"]

    if not isinstance(CLASSES, list) or len(CLASSES) == 0:
        raise ValueError("Daftar kelas pada metadata tidak valid.")

    NUM_CLASSES = len(CLASSES)
    MODEL_NAME = metadata.get("model_name", "MobileNetV2")
    MODEL_VERSION = metadata.get("version", "1.0")
    TEST_ACCURACY = float(metadata.get("test_accuracy", 0))

    if not 0 <= TEST_ACCURACY <= 1:
        raise ValueError("test_accuracy harus berada antara 0 dan 1.")

    output_shape = model.output_shape

    if isinstance(output_shape, list):
        raise ValueError("Model harus memiliki satu output.")

    if output_shape[-1] is None:
        raise ValueError("Jumlah output model tidak dapat ditentukan.")

    if int(output_shape[-1]) != NUM_CLASSES:
        raise ValueError(
            "Jumlah output model tidak sesuai dengan jumlah kelas metadata."
        )

except Exception as error:
    st.error(f"Gagal memuat sistem BATIKVISION AI: {error}")
    st.stop()

# ==========================================================
# SESSION STATE
# ==========================================================
DEFAULT_STATE = {
    "prediction_history": [],
    "last_prediction": None,
    "last_upload_id": None,
    "main_navigation": "Dashboard"
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value

# Pastikan nilai navigasi valid sebelum widget dibuat.
MENU_ITEMS = {
    "Dashboard": "⌂",
    "AI Scanner": "⌕",
    "Motif Archive": "▦",
    "Model Intelligence": "◈",
    "Model Evaluation": "▥",
    "Prediction History": "◷"
}

if st.session_state.main_navigation not in MENU_ITEMS:
    st.session_state.main_navigation = "Dashboard"

# ==========================================================
# NAVIGATION CALLBACK
# ==========================================================
def navigate_to(page):
    # Callback dijalankan sebelum widget radio dibuat ulang.
    st.session_state.main_navigation = page

# ==========================================================
# HELPER FUNCTIONS
# ==========================================================
def format_name(name):
    return str(name).replace("_", " ").title()

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.LANCZOS
    )
    image_array = np.asarray(
        image,
        dtype=np.float32
    )
    return np.expand_dims(image_array, axis=0)

def predict_image(image):
    processed_image = preprocess_image(image)
    probabilities = model.predict(
        processed_image,
        verbose=0
    )[0]

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    if probabilities.ndim != 1:
        raise ValueError("Output prediksi model tidak valid.")

    if len(probabilities) != NUM_CLASSES:
        raise ValueError("Jumlah probabilitas tidak sesuai dengan kelas.")

    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Model menghasilkan nilai prediksi tidak valid.")

    top_indices = np.argsort(probabilities)[::-1][:min(3, NUM_CLASSES)]

    results = []
    for index in top_indices:
        results.append({
            "class": CLASSES[int(index)],
            "confidence": float(probabilities[index] * 100)
        })

    return results

def add_history(filename, results):
    record = {
        "filename": filename,
        "motif": results[0]["class"],
        "confidence": results[0]["confidence"],
        "timestamp": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
        "top3": results
    }

    st.session_state.prediction_history.insert(0, record)
    st.session_state.prediction_history = (
        st.session_state.prediction_history[:MAX_HISTORY]
    )

    return record

def section_header(eyebrow, title, description):
    st.markdown(
        f"""
        <div class="bv-section-heading">
            <div class="bv-eyebrow">{html.escape(str(eyebrow))}</div>
            <h2>{html.escape(str(title))}</h2>
            <p>{html.escape(str(description))}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

def stat_card(label, value, description):
    st.markdown(
        f"""
        <div class="bv-stat-card">
            <span>{html.escape(str(label))}</span>
            <strong>{html.escape(str(value))}</strong>
            <small>{html.escape(str(description))}</small>
        </div>
        """,
        unsafe_allow_html=True
    )

# ==========================================================
# JAVASCRIPT CANVAS
# ==========================================================
def render_canvas():
    if not JS_PATH.exists():
        return

    try:
        js_code = JS_PATH.read_text(encoding="utf-8")
        encoded_js = base64.b64encode(
            js_code.encode("utf-8")
        ).decode("ascii")

        canvas_html = f"""
        <div style="width:100%;height:250px;overflow:hidden;border-radius:12px;">
            <canvas
                id="bv-heritage-canvas"
                style="width:100%;height:250px;display:block;"
            ></canvas>
        </div>
        <script>
        (function() {{
            const encoded = "{encoded_js}";
            const decoded = atob(encoded);
            const script = document.createElement("script");
            script.textContent = decoded;
            document.body.appendChild(script);
        }})();
        </script>
        """

        st.iframe(
            canvas_html,
            height=260,
            width="stretch",
            alt="BATIKVISION heritage canvas animation"
        )

    except Exception as error:
        st.warning(f"Canvas animation tidak dapat dimuat: {error}")

# ==========================================================
# MODEL EVALUATION METRICS
# ==========================================================
@st.cache_data
def load_confusion_matrix():
    if not CONFUSION_MATRIX_PATH.exists():
        return None

    try:
        matrix = np.load(
            CONFUSION_MATRIX_PATH,
            allow_pickle=False
        )

        if matrix.shape != (NUM_CLASSES, NUM_CLASSES):
            return None

        if not np.all(np.isfinite(matrix)):
            return None

        if np.any(matrix < 0):
            return None

        return matrix

    except Exception:
        return None

def get_evaluation_metrics():
    matrix = load_confusion_matrix()

    if matrix is None:
        return None

    total = int(matrix.sum())

    if total <= 0:
        return None

    correct = int(np.trace(matrix))

    return {
        "matrix": matrix,
        "total": total,
        "correct": correct,
        "accuracy": correct / total
    }

# ==========================================================
# SIDEBAR NAVIGATION
# ==========================================================
with st.sidebar:
    st.markdown(
        """
        <div class="bv-sidebar-brand">
            <div class="bv-brand-symbol">✳</div>
            <div>
                <div class="bv-brand-name">BATIKVISION</div>
                <div class="bv-brand-caption">AI INTELLIGENCE SYSTEM</div>
            </div>
        </div>
        <div class="bv-sidebar-divider"></div>
        <div class="bv-sidebar-label">WORKSPACE</div>
        """,
        unsafe_allow_html=True
    )

    selected_page = st.radio(
        "Navigasi utama",
        list(MENU_ITEMS.keys()),
        format_func=lambda item: f"{MENU_ITEMS[item]}   {item}",
        label_visibility="collapsed",
        key="main_navigation"
    )

    st.markdown(
        """
        <div class="bv-sidebar-bottom">
            <div class="bv-sidebar-divider"></div>
            <div class="bv-system-indicator">
                <span class="bv-status-dot"></span>
                SYSTEM OPERATIONAL
            </div>
            <div class="bv-sidebar-version">BATIKVISION AI · VERSION 1.0</div>
            <div class="bv-sidebar-version">INDONESIAN BATIK CLASSIFICATION</div>
        </div>
        """,
        unsafe_allow_html=True
    )

# ==========================================================
# TOP BAR
# ==========================================================
st.markdown(
    f"""
    <div class="bv-topbar">
        <div>
            <span class="bv-topbar-label">BATIKVISION / WORKSPACE</span>
            <span class="bv-topbar-current">{html.escape(selected_page)}</span>
        </div>
        <div class="bv-topbar-status">MODEL READY</div>
    </div>
    """,
    unsafe_allow_html=True
)

# ==========================================================
# PAGE: DASHBOARD
# ==========================================================
if selected_page == "Dashboard":
    st.markdown(
        """
        <div class="bv-hero">
            <div class="bv-hero-content">
                <div class="bv-eyebrow">DIGITAL HERITAGE · ARTIFICIAL INTELLIGENCE</div>
                <h1>Discover the Art<br>Behind <em>Every Motif.</em></h1>
                <p>Teknologi kecerdasan buatan untuk mengenali dan mengeksplorasi kekayaan motif batik Indonesia.</p>
            </div>
            <div class="bv-hero-art">
                <div class="bv-hero-art-circle">✳</div>
                <div class="bv-hero-art-caption">PRESERVING HERITAGE<br>THROUGH TECHNOLOGY</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    render_canvas()

    section_header(
        "SYSTEM OVERVIEW",
        "Dashboard Overview",
        "Ringkasan performa dan informasi sistem klasifikasi motif batik."
    )

    history = st.session_state.prediction_history
    total_predictions = len(history)
    motif_detected = len(set(item["motif"] for item in history))

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        stat_card("TOTAL MOTIF", NUM_CLASSES, "Kelas klasifikasi")

    with c2:
        stat_card(
            "MODEL ACCURACY",
            f"{TEST_ACCURACY * 100:.2f}%",
            "Pengujian model"
        )

    with c3:
        stat_card(
            "TOTAL ANALYSIS",
            total_predictions,
            "Sesi prediksi saat ini"
        )

    with c4:
        stat_card(
            "MOTIF IDENTIFIED",
            motif_detected,
            "Motif berbeda terdeteksi"
        )

    st.markdown("<div class='bv-section-gap'></div>", unsafe_allow_html=True)

    section_header(
        "GET STARTED",
        "Explore BATIKVISION",
        "Pilih fitur untuk mulai menggunakan sistem."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="bv-feature-card">
                <div class="bv-feature-icon">⌕</div>
                <div class="bv-feature-kicker">IMAGE CLASSIFICATION</div>
                <h3>AI Scanner</h3>
                <p>Identifikasi motif batik melalui gambar menggunakan model deep learning.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.button(
            "Open AI Scanner →",
            key="dashboard_scanner",
            use_container_width=True,
            on_click=navigate_to,
            args=("AI Scanner",)
        )

    with col2:
        st.markdown(
            """
            <div class="bv-feature-card">
                <div class="bv-feature-icon">▦</div>
                <div class="bv-feature-kicker">CULTURAL COLLECTION</div>
                <h3>Motif Archive</h3>
                <p>Jelajahi kumpulan kelas motif yang dikenali oleh sistem BATIKVISION.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.button(
            "Explore Motifs →",
            key="dashboard_archive",
            use_container_width=True,
            on_click=navigate_to,
            args=("Motif Archive",)
        )

    st.markdown("<div class='bv-section-gap'></div>", unsafe_allow_html=True)

    section_header(
        "RECENT ACTIVITY",
        "Latest Predictions",
        "Aktivitas klasifikasi terbaru pada sesi aplikasi ini."
    )

    if history:
        for item in history[:5]:
            st.markdown(
                f"""
                <div class="bv-history-item">
                    <div>
                        <strong>{html.escape(format_name(item["motif"]))}</strong>
                        <small>{html.escape(item["filename"])} · {html.escape(item["timestamp"])}</small>
                    </div>
                    <span>{item["confidence"]:.2f}%</span>
                </div>
                """,
                unsafe_allow_html=True
            )
    else:
        st.info("Belum ada aktivitas klasifikasi. Buka AI Scanner untuk memulai.")

# ==========================================================
# PAGE: AI SCANNER
# ==========================================================
elif selected_page == "AI Scanner":
    section_header(
        "IMAGE CLASSIFICATION",
        "AI Batik Scanner",
        "Unggah gambar batik untuk mendapatkan hasil identifikasi motif menggunakan MobileNetV2."
    )

    left, right = st.columns([1.05, 0.95], gap="large")

    with left:
        st.markdown(
            '<div class="bv-panel-title">01 / IMAGE INPUT</div>',
            unsafe_allow_html=True
        )

        uploaded_file = st.file_uploader(
            "Pilih gambar batik",
            type=["jpg", "jpeg", "png"],
            help="Gunakan gambar motif batik yang jelas dan tidak terlalu buram.",
            key="batik_image_uploader"
        )

        if uploaded_file is not None:
            try:
                uploaded_bytes = uploaded_file.getvalue()
                upload_id = hashlib.sha256(uploaded_bytes).hexdigest()

                if st.session_state.last_upload_id != upload_id:
                    st.session_state.last_upload_id = upload_id
                    st.session_state.last_prediction = None

                image = Image.open(
                    uploaded_file
                ).convert("RGB")

                st.image(
                    image,
                    caption=uploaded_file.name,
                    use_container_width=True
                )

                st.markdown(
                    f"""
                    <div class="bv-file-info">
                        <span>FILE NAME</span>
                        <strong>{html.escape(uploaded_file.name)}</strong>
                        <span>IMAGE SIZE</span>
                        <strong>{image.width} × {image.height} PX</strong>
                        <span>COLOR MODE</span>
                        <strong>RGB</strong>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                analyze = st.button(
                    "?  ANALYZE BATIK IMAGE",
                    type="primary",
                    use_container_width=True,
                    key="analyze_batik"
                )

                if analyze:
                    with st.spinner("MobileNetV2 sedang menganalisis gambar..."):
                        results = predict_image(image)
                        record = add_history(
                            uploaded_file.name,
                            results
                        )
                        st.session_state.last_prediction = record

                    st.success("Analisis gambar berhasil diselesaikan.")
                    st.rerun()

            except Exception as error:
                st.error(f"Gambar tidak dapat diproses: {error}")

        else:
            st.session_state.last_upload_id = None
            st.session_state.last_prediction = None

            st.markdown(
                """
                <div class="bv-upload-empty">
                    <div class="bv-upload-symbol">ï¼‹</div>
                    <h3>Upload batik image</h3>
                    <p>Masukkan gambar untuk memulai proses klasifikasi.</p>
                    <small>SUPPORTED FORMAT · JPG / JPEG / PNG</small>
                </div>
                """,
                unsafe_allow_html=True
            )

    with right:
        st.markdown(
            '<div class="bv-panel-title">02 / PREDICTION OUTPUT</div>',
            unsafe_allow_html=True
        )

        prediction = st.session_state.last_prediction

        if prediction:
            result = prediction["top3"][0]

            st.markdown(
                f"""
                <div class="bv-result-card">
                    <div class="bv-result-kicker">? CLASSIFICATION COMPLETE</div>
                    <div class="bv-result-label">PREDICTED MOTIF</div>
                    <h2>{html.escape(format_name(result["class"]))}</h2>
                    <div class="bv-result-confidence">{result["confidence"]:.2f}%</div>
                    <div class="bv-result-caption">MODEL CONFIDENCE SCORE</div>
                    <div class="bv-result-meta">
                        <span>MODEL</span>
                        <strong>{html.escape(MODEL_NAME)}</strong>
                        <span>VERSION</span>
                        <strong>{html.escape(str(MODEL_VERSION))}</strong>
                        <span>ANALYSIS</span>
                        <strong>{html.escape(prediction["timestamp"])}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown("#### Top 3 Prediction")

            for index, item in enumerate(prediction["top3"], start=1):
                confidence = max(0, min(100, item["confidence"]))

                st.markdown(
                    f"""
                    <div class="bv-prediction-row">
                        <div class="bv-prediction-heading">
                            <span>{index:02d} / {html.escape(format_name(item["class"]))}</span>
                            <strong>{item["confidence"]:.2f}%</strong>
                        </div>
                        <div class="bv-progress-track">
                            <div class="bv-progress-fill" style="width:{confidence}%"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.caption(
                "Confidence score menunjukkan tingkat keyakinan relatif model, bukan jaminan kebenaran prediksi."
            )

            if st.button(
                "Clear Result",
                key="clear_prediction",
                use_container_width=True
            ):
                st.session_state.last_prediction = None
                st.rerun()

        else:
            st.markdown(
                """
                <div class="bv-result-empty">
                    <div class="bv-result-symbol">✳</div>
                    <h3>Waiting for analysis</h3>
                    <p>Hasil klasifikasi akan ditampilkan di sini setelah gambar berhasil dianalisis.</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("<div class='bv-section-gap'></div>", unsafe_allow_html=True)

    section_header(
        "PROCESS PIPELINE",
        "How the AI Works",
        "Tahapan utama pemrosesan gambar dalam sistem klasifikasi."
    )

    p1, p2, p3, p4 = st.columns(4)

    pipeline = [
        (p1, "01", "Upload", "Input gambar batik"),
        (p2, "02", "Preprocess", "RGB dan resize 128 × 128"),
        (p3, "03", "Inference", "MobileNetV2 prediction"),
        (p4, "04", "Output", "Top 3 hasil klasifikasi")
    ]

    for column, number, title, description in pipeline:
        with column:
            st.markdown(
                f"""
                <div class="bv-process-card">
                    <span>{number}</span>
                    <strong>{title}</strong>
                    <small>{description}</small>
                </div>
                """,
                unsafe_allow_html=True
            )

# ==========================================================
# PAGE: MOTIF ARCHIVE
# ==========================================================
elif selected_page == "Motif Archive":
    section_header(
        "CULTURAL COLLECTION",
        "Motif Archive",
        "Kumpulan kelas motif yang tersedia dalam model BATIKVISION AI."
    )

    search = st.text_input(
        "⌕  Cari motif",
        placeholder="Contoh: kawung, parang, semen...",
        key="motif_search"
    )

    filtered_classes = [
        item for item in CLASSES
        if search.lower() in str(item).lower()
    ]

    st.caption(
        f"Menampilkan {len(filtered_classes)} dari {NUM_CLASSES} kelas motif."
    )

    if filtered_classes:
        columns = st.columns(3)

        for index, motif in enumerate(filtered_classes):
            with columns[index % 3]:
                st.markdown(
                    f"""
                    <div class="bv-motif-card">
                        <div class="bv-motif-number">MOTIF / {index + 1:02d}</div>
                        <div class="bv-motif-symbol">✳</div>
                        <h3>{html.escape(format_name(motif))}</h3>
                        <p>Available classification class</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
    else:
        st.warning("Motif tidak ditemukan.")

# ==========================================================
# PAGE: MODEL INTELLIGENCE
# ==========================================================
elif selected_page == "Model Intelligence":
    section_header(
        "ARTIFICIAL INTELLIGENCE",
        "Model Intelligence",
        "Informasi arsitektur, konfigurasi, dan proses kerja model klasifikasi."
    )

    st.markdown(
        """
        <div class="bv-model-hero">
            <div class="bv-model-kicker">SELECTED DEEP LEARNING MODEL</div>
            <h2>MobileNetV2</h2>
            <p>Convolutional Neural Network berbasis transfer learning yang digunakan untuk klasifikasi motif batik.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    a, b, c = st.columns(3)

    with a:
        stat_card("ARCHITECTURE", "CNN", "Convolutional Neural Network")

    with b:
        stat_card("INPUT SHAPE", "128 × 128", "RGB image")

    with c:
        stat_card("OUTPUT CLASSES", NUM_CLASSES, "Motif classification")

    st.markdown("### Model Configuration")

    config_data = {
        "Parameter": [
            "Model architecture",
            "Model version",
            "Input image size",
            "Input channels",
            "Number of classes",
            "Output layer"
        ],
        "Value": [
            MODEL_NAME,
            MODEL_VERSION,
            "128 × 128 pixels",
            "3 (RGB)",
            str(NUM_CLASSES),
            "Softmax probabilities"
        ]
    }

    st.dataframe(
        pd.DataFrame(config_data),
        hide_index=True,
        use_container_width=True
    )

    st.markdown("### Classification Workflow")

    st.markdown(
        f"""
        <div class="bv-workflow">
            <div>
                <span>01</span>
                <strong>Input Image</strong>
                <small>Gambar motif batik</small>
            </div>
            <div class="bv-workflow-arrow">→</div>
            <div>
                <span>02</span>
                <strong>Preprocessing</strong>
                <small>Resize dan RGB</small>
            </div>
            <div class="bv-workflow-arrow">→</div>
            <div>
                <span>03</span>
                <strong>MobileNetV2</strong>
                <small>Feature extraction</small>
            </div>
            <div class="bv-workflow-arrow">→</div>
            <div>
                <span>04</span>
                <strong>Prediction</strong>
                <small>{NUM_CLASSES} kelas motif</small>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# ==========================================================
# PAGE: MODEL EVALUATION
# ==========================================================
elif selected_page == "Model Evaluation":
    section_header(
        "MODEL PERFORMANCE",
        "Model Evaluation",
        "Ringkasan hasil pengujian model berdasarkan evaluasi yang telah dilakukan."
    )

    evaluation = get_evaluation_metrics()

    if evaluation:
        evaluation_accuracy = evaluation["accuracy"]
        test_total = evaluation["total"]
        correct_predictions = evaluation["correct"]
    else:
        evaluation_accuracy = TEST_ACCURACY
        test_total = metadata.get("test_samples", "Tidak tersedia")
        correct_predictions = "Tidak tersedia"

    metric1, metric2, metric3 = st.columns(3)

    with metric1:
        stat_card(
            "TEST ACCURACY",
            f"{evaluation_accuracy * 100:.2f}%",
            "Berdasarkan evaluasi tersedia"
        )

    with metric2:
        correct_value = (
            f"{correct_predictions} / {test_total}"
            if evaluation
            else "Tidak tersedia"
        )
        stat_card(
            "CORRECT PREDICTIONS",
            correct_value,
            "Berdasarkan confusion matrix"
        )

    with metric3:
        stat_card(
            "CLASS COUNT",
            NUM_CLASSES,
            "Classification categories"
        )

    st.markdown("### Evaluation Summary")

    st.markdown(
        f"""
        <div class="bv-notice">
            <strong>Important evaluation note</strong>
            <p>
                Model memiliki akurasi pengujian sebesar
                {evaluation_accuracy * 100:.2f}% berdasarkan informasi evaluasi
                yang tersedia. Nilai ini menggambarkan performa pada dataset
                pengujian, bukan jaminan hasil untuk seluruh variasi motif batik
                di dunia nyata.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### Confusion Matrix")

    if evaluation:
        matrix_df = pd.DataFrame(
            evaluation["matrix"],
            index=[format_name(x) for x in CLASSES],
            columns=[format_name(x) for x in CLASSES]
        )

        st.dataframe(
            matrix_df,
            use_container_width=True
        )

        st.download_button(
            "Download Confusion Matrix CSV",
            data=matrix_df.to_csv().encode("utf-8"),
            file_name="batikvision_confusion_matrix.csv",
            mime="text/csv"
        )

    elif CONFUSION_MATRIX_PATH.exists():
        st.warning(
            "Confusion matrix tersedia, tetapi dimensinya tidak sesuai "
            "dengan jumlah kelas model atau datanya tidak valid."
        )

    else:
        st.info("File confusion_matrix.npy belum tersedia.")

    st.markdown("### Model Comparison")

    comparison = {
        "Model": [
            "Custom CNN",
            "MobileNetV2",
            "EfficientNetB0"
        ],
        "Validation Accuracy": [
            "14.29%",
            "95.24%",
            "4.76%"
        ],
        "Training Accuracy": [
            "47.62%",
            "85.71%",
            "12.70%"
        ],
        "Status": [
            "Not selected",
            "Selected candidate",
            "Not selected"
        ]
    }

    st.dataframe(
        pd.DataFrame(comparison),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Angka perbandingan berasal dari hasil eksperimen training "
        "yang tercatat pada proyek ini."
    )

# ==========================================================
# PAGE: PREDICTION HISTORY
# ==========================================================
elif selected_page == "Prediction History":
    section_header(
        "ANALYSIS RECORDS",
        "Prediction History",
        "Riwayat prediksi yang dilakukan selama sesi aplikasi berjalan."
    )

    history = st.session_state.prediction_history

    h1, h2 = st.columns(2)

    with h1:
        stat_card(
            "TOTAL RECORDS",
            len(history),
            "Current application session"
        )

    with h2:
        unique_motifs = len(set(item["motif"] for item in history))
        stat_card(
            "UNIQUE MOTIFS",
            unique_motifs,
            "Different detected classes"
        )

    st.markdown("### Analysis Records")

    if history:
        for index, item in enumerate(history):
            with st.expander(
                f"{index + 1:02d}. {format_name(item['motif'])} "
                f"· {item['confidence']:.2f}% · {item['timestamp']}"
            ):
                st.write("**File:**", item["filename"])
                st.write("**Predicted motif:**", format_name(item["motif"]))
                st.write("**Confidence:**", f"{item['confidence']:.2f}%")
                st.write("**Analysis time:**", item["timestamp"])
                st.markdown("**Top 3 predictions**")

                for result in item["top3"]:
                    st.write(
                        f"{format_name(result['class'])}: "
                        f"{result['confidence']:.2f}%"
                    )

        st.markdown(
            "<div class='bv-section-gap'></div>",
            unsafe_allow_html=True
        )

        col_clear, col_download = st.columns(2)

        with col_clear:
            if st.button(
                "Clear All History",
                type="secondary",
                use_container_width=True,
                key="clear_all_history"
            ):
                st.session_state.prediction_history = []
                st.session_state.last_prediction = None
                st.rerun()

        with col_download:
            history_json = json.dumps(
                history,
                indent=4,
                ensure_ascii=False
            )

            st.download_button(
                "Download History JSON",
                data=history_json,
                file_name="batikvision_prediction_history.json",
                mime="application/json",
                use_container_width=True
            )

    else:
        st.info(
            "Belum ada riwayat prediksi. "
            "Lakukan analisis melalui AI Scanner."
        )

# ==========================================================
# GLOBAL FOOTER
# ==========================================================
st.markdown(
    """
    <div class="bv-footer">
        <div class="bv-footer-brand">BATIKVISION AI</div>
        <p>Preserving Indonesian cultural heritage through artificial intelligence.</p>
        <div class="bv-footer-line"></div>
        <small>BATIKVISION AI · DEEP LEARNING IMAGE CLASSIFICATION · 2026</small>
    </div>
    """,
    unsafe_allow_html=True
)

