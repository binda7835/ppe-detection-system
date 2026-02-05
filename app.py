"""
Indus AI - Professional PPE Detection System
Main Streamlit Application
"""

import streamlit as st
import cv2
import numpy as np
from pathlib import Path
import time
import threading
from PIL import Image
import json
from datetime import datetime
import base64
import io
import pandas as pd

# Plotly for charts
try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

# Import custom modules
from config import Config
from data_module import RoboflowDataManager
from train_module import PPEModelTrainer
from detection_module import PPEDetector
from utils import (
    initialize_session_state,
    get_session_value,
    set_session_value,
    save_uploaded_file,
    format_time,
    create_report,
    create_detection_summary
)

# Page configuration
st.set_page_config(
    page_title=Config.PAGE_TITLE,
    page_icon=Config.PAGE_ICON,
    layout=Config.LAYOUT,
    initial_sidebar_state="expanded"
)

# Custom CSS with dark mode support
def apply_theme():
    """Apply theme based on session state"""
    dark_mode = get_session_value('dark_mode', False)
    
    if dark_mode:
        theme_css = """
        <style>
            /* Dark Mode Styles */
            .main-header {
                font-size: 2.5rem;
                font-weight: bold;
                color: #58a6ff;
                text-align: center;
                padding: 1rem 0;
            }
            .sub-header {
                font-size: 1.2rem;
                color: #8b949e;
                text-align: center;
                padding-bottom: 2rem;
            }
            .status-box {
                padding: 1rem;
                border-radius: 0.5rem;
                margin: 1rem 0;
            }
            .status-success {
                background-color: #1a3d2d;
                border: 1px solid #2ea44f;
                color: #58f798;
            }
            .status-warning {
                background-color: #3d3216;
                border: 1px solid #d29922;
                color: #f0b958;
            }
            .status-error {
                background-color: #3d1a1f;
                border: 1px solid #da3633;
                color: #f85149;
            }
            .status-alert {
                background-color: #da3633;
                color: white;
                padding: 1rem;
                border-radius: 0.5rem;
                font-weight: bold;
                text-align: center;
                animation: pulse 2s infinite;
            }
            @keyframes pulse {
                0%, 100% { opacity: 1; }
                50% { opacity: 0.7; }
            }
            .metric-card {
                background-color: #161b22;
                padding: 1rem;
                border-radius: 0.5rem;
                border-left: 4px solid #58a6ff;
            }
            .performance-badge {
                display: inline-block;
                padding: 0.25rem 0.5rem;
                border-radius: 0.25rem;
                font-size: 0.875rem;
                font-weight: 600;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
            }
            .stApp {
                background-color: #0d1117;
                color: #c9d1d9;
            }
            .video-control-btn {
                background-color: #21262d;
                color: #c9d1d9;
                border: 1px solid #30363d;
                padding: 0.5rem 1rem;
                border-radius: 0.5rem;
                cursor: pointer;
                font-weight: 600;
                transition: all 0.2s;
            }
            .video-control-btn:hover {
                background-color: #30363d;
                border-color: #58a6ff;
            }
        </style>
        """
    else:
        theme_css = """
        <style>
            /* Light Mode Styles */
            .main-header {
                font-size: 2.5rem;
                font-weight: bold;
                color: #1f77b4;
                text-align: center;
                padding: 1rem 0;
            }
            .sub-header {
                font-size: 1.2rem;
                color: #666;
                text-align: center;
                padding-bottom: 2rem;
            }
            .status-box {
                padding: 1rem;
                border-radius: 0.5rem;
                margin: 1rem 0;
            }
            .status-success {
                background-color: #d4edda;
                border: 1px solid #c3e6cb;
                color: #155724;
            }
            .status-warning {
                background-color: #fff3cd;
                border: 1px solid #ffeaa7;
                color: #856404;
            }
            .status-error {
                background-color: #f8d7da;
                border: 1px solid #f5c6cb;
                color: #721c24;
            }
            .status-alert {
                background-color: #ff4444;
                color: white;
                padding: 1rem;
                border-radius: 0.5rem;
                font-weight: bold;
                text-align: center;
                animation: pulse 2s infinite;
            }
            @keyframes pulse {
                0%, 100% { opacity: 1; }
                50% { opacity: 0.7; }
            }
            .metric-card {
                background-color: #f8f9fa;
                padding: 1rem;
                border-radius: 0.5rem;
                border-left: 4px solid #1f77b4;
            }
            .performance-badge {
                display: inline-block;
                padding: 0.25rem 0.5rem;
                border-radius: 0.25rem;
                font-size: 0.875rem;
                font-weight: 600;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
            }
            .video-control-btn {
                background-color: #f0f0f0;
                color: #333;
                border: 1px solid #ccc;
                padding: 0.5rem 1rem;
                border-radius: 0.5rem;
                cursor: pointer;
                font-weight: 600;
                transition: all 0.2s;
            }
            .video-control-btn:hover {
                background-color: #e0e0e0;
                border-color: #1f77b4;
            }
        </style>
        """
    
    st.markdown(theme_css, unsafe_allow_html=True)

apply_theme()

# Initialize session state
initialize_session_state()


def render_header():
    """Render application header"""
    st.markdown('<div class="main-header">AI Based - PPE Detection System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Professional NVD Repair Lab Safety Monitoring System</div>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; color: #888; font-size: 0.9rem; margin-top: -10px;">Created by <strong>Muhammad Usman Arshad</strong></p>', unsafe_allow_html=True)
    st.markdown("---")


def render_sidebar():
    """Render sidebar with configuration options"""
    with st.sidebar:
        # Theme toggle at the top
        st.markdown("## 🎨 Theme")
        dark_mode = st.toggle(
            "🌙 Dark Mode",
            value=get_session_value('dark_mode', False),
            help="Toggle between dark and light themes"
        )
        if dark_mode != get_session_value('dark_mode', False):
            set_session_value('dark_mode', dark_mode)
            st.rerun()
        
        st.markdown("---")
        st.markdown("## ⚙️ Detection Settings")
        
        # Detection Configuration Section
        st.markdown("### 🔍 Confidence Threshold")
        
        confidence = st.slider(
            "Minimum Confidence",
            min_value=0.1,
            max_value=1.0,
            value=get_session_value('confidence', Config.CONFIDENCE_THRESHOLD),
            step=0.05,
            help="Minimum confidence for detections (higher = stricter)"
        )
        set_session_value('confidence', confidence)
        
        st.markdown("---")
        
        # Advanced Settings
        with st.expander("⚙️ Advanced Settings"):
            st.markdown("#### Alert System")
            enable_audio = st.checkbox("🔊 Enable Audio Alerts", value=True, help="Play sound when PPE is missing")
            enable_visual_alert = st.checkbox("🚨 Enable Visual Alerts", value=True, help="Show red banner for non-compliance")
            set_session_value('enable_audio', enable_audio)
            set_session_value('enable_visual_alert', enable_visual_alert)
            
            st.markdown("#### Performance")
            show_fps = st.checkbox("⚡ Show FPS Counter", value=True, help="Display frames per second")
            show_inference_time = st.checkbox("⏱️ Show Inference Time", value=True)
            set_session_value('show_fps', show_fps)
            set_session_value('show_inference_time', show_inference_time)
            
            st.markdown("#### Export Options")
            auto_save_history = st.checkbox("💾 Auto-save Detection History", value=False)
            set_session_value('auto_save_history', auto_save_history)
        
        # PPE Classes with emojis
        st.markdown("### Detected PPE Items")
        ppe_items = {
            "Head Cover": "🧢",
            "Gloves": "🧤",
            "Shoe Cover": "👟",
            "Labcoat": "🥼"
        }
        for class_name in Config.PPE_CLASSES:
            if class_name and class_name.strip():  # Skip empty strings
                emoji = ppe_items.get(class_name, "•")
                st.markdown(f"{emoji} {class_name}")
        
        st.markdown("---")
        
        # System Information
        st.markdown("### 📊 System Status")
        
        # Check CUDA availability
        try:
            import torch
            cuda_available = torch.cuda.is_available()
            if cuda_available:
                st.success(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
            else:
                st.info(f"💻 Running on CPU")
        except:
            st.info(f"💻 Running on CPU")
        
        # Check if model exists
        model_path = Config.get_trained_model_path()
        if model_path:
            st.success(f"✅ Model: Ready")
        else:
            st.error(f"⚠️ Model: Not Found")
        
        st.markdown("---")
        st.markdown("**Version:** 2.0.0")
        st.markdown("**Created By Muhammad Usman Arshad**")


def training_page():
    """Training page for model training"""
    st.header("🎓 Model Training")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### Dataset & Training Configuration")
        
        # Display current configuration
        api_key = get_session_value('api_key')
        project_id = get_session_value('project_id')
        version = get_session_value('version')
        epochs = get_session_value('epochs')
        batch_size = get_session_value('batch_size')
        img_size = get_session_value('img_size')
        
        # Configuration summary
        st.info(f"""
        **Current Configuration:**
        - Project ID: `{project_id}`
        - Version: `{version}`
        - Epochs: `{epochs}`
        - Batch Size: `{batch_size}`
        - Image Size: `{img_size}x{img_size}`
        """)
        
        # Training button
        if not get_session_value('training_in_progress'):
            if st.button("🚀 Train Now", type="primary", use_container_width=True):
                if not api_key:
                    st.error("❌ Please provide a Roboflow API key in the sidebar")
                else:
                    train_model(api_key, project_id, version, epochs, batch_size, img_size)
        else:
            st.warning("⏳ Training in progress... Please wait.")
            
            # Progress bar
            progress = get_session_value('training_progress', 0)
            current_epoch = get_session_value('current_epoch', 0)
            total_epochs = get_session_value('total_epochs', epochs)
            
            st.progress(progress / 100)
            st.text(f"Epoch {current_epoch}/{total_epochs} ({progress:.1f}%)")
    
    with col2:
        st.markdown("### Training Logs")
        log_container = st.container()
        
        with log_container:
            if get_session_value('training_logs'):
                for log in get_session_value('training_logs', [])[-15:]:
                    st.text(log)
            else:
                st.info("Training logs will appear here...")
    
    # Training results
    if get_session_value('training_complete'):
        st.success("✅ Training completed successfully!")
        
        results = get_session_value('training_results')
        if results:
            st.markdown("### 📊 Training Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Training Time", format_time(results.get('training_time', 0)))
            
            with col2:
                st.metric("Epochs Completed", results.get('epochs', 0))
            
            with col3:
                st.metric("Model Path", "✅ Saved")
            
            if results.get('best_model_path'):
                st.code(results['best_model_path'], language=None)


def train_model(api_key, project_id, version, epochs, batch_size, img_size):
    """Train the PPE detection model"""
    set_session_value('training_in_progress', True)
    set_session_value('training_complete', False)
    set_session_value('training_logs', [])
    
    try:
        # Check if dataset already exists in root directory
        root_data_yaml = Path("f:/AI/5. PPE/data.yaml")
        root_train_dir = Path("f:/AI/5. PPE/train/images")
        
        if root_data_yaml.exists() and root_train_dir.exists():
            st.info("✅ Using existing dataset from root directory...")
            dataset_path = "f:/AI/5. PPE"
            
            # Count images
            train_images = len(list(root_train_dir.glob("*.jpg"))) + len(list(root_train_dir.glob("*.png")))
            valid_images_dir = Path("f:/AI/5. PPE/valid/images")
            valid_images = len(list(valid_images_dir.glob("*.jpg"))) + len(list(valid_images_dir.glob("*.png"))) if valid_images_dir.exists() else 0
            
            dataset_info = {
                "project_id": project_id,
                "version": version,
                "location": dataset_path,
                "train_images": train_images,
                "valid_images": valid_images
            }
        else:
            # Download dataset
            st.info("📥 Downloading dataset from Roboflow...")
            data_manager = RoboflowDataManager(api_key)
            dataset_path, dataset_info = data_manager.download_dataset(project_id, version)
        
        set_session_value('dataset_downloaded', True)
        set_session_value('dataset_path', dataset_path)
        
        # Get data.yaml path
        if root_data_yaml.exists():
            yaml_path = str(root_data_yaml)
            st.success(f"✅ Found data.yaml at: {yaml_path}")
        else:
            data_manager = RoboflowDataManager(api_key) if not root_data_yaml.exists() else None
            yaml_path = data_manager.get_dataset_yaml_path(dataset_path) if data_manager else None
            
            if not yaml_path:
                st.warning("⚠️ data.yaml not found. Creating one automatically...")
                try:
                    yaml_path = data_manager.create_data_yaml(dataset_path)
                    st.success(f"✅ Created data.yaml at: {yaml_path}")
                except Exception as e:
                    st.error(f"❌ Failed to create data.yaml: {str(e)}")
                    st.info("💡 Tip: Check if your dataset has train/images and valid/images folders")
                    return
        
        # Display dataset statistics
        if 'train_images' in dataset_info:
            stats = dataset_info
            st.success(f"✅ Dataset ready: {stats['train_images']} training images, {stats['valid_images']} validation images")
        else:
            stats = data_manager.get_dataset_statistics(dataset_path)
            st.success(f"✅ Dataset downloaded: {stats['train_images']} training images, {stats['valid_images']} validation images")
        
        # Validate we have images
        if stats.get('train_images', 0) == 0:
            st.error(f"❌ No training images found in dataset!")
            st.info(f"Dataset location: {dataset_path}")
            return
        
        st.success(f"✅ Dataset downloaded: {stats['train_images']} training images, {stats['valid_images']} validation images")
        
        # Train model
        st.info("🎯 Starting model training...")
        
        trainer = PPEModelTrainer(Config.BASE_MODEL)
        
        # Progress callback
        def progress_callback(progress, epoch, metrics):
            set_session_value('training_progress', progress)
            set_session_value('current_epoch', epoch)
            
            # Add log
            logs = get_session_value('training_logs', [])
            logs.append(f"Epoch {epoch}/{epochs} - {progress:.1f}%")
            set_session_value('training_logs', logs[-20:])
        
        # Train
        results = trainer.train(
            data_yaml_path=yaml_path,
            epochs=epochs,
            batch_size=batch_size,
            img_size=img_size,
            progress_callback=progress_callback,
            name="ppe_detection"
        )
        
        if results.get('success'):
            set_session_value('training_complete', True)
            set_session_value('training_results', results)
            set_session_value('model_path', results.get('best_model_path'))
            st.success("✅ Training completed successfully!")
            st.balloons()
        else:
            st.error(f"❌ Training failed: {results.get('error')}")
    
    except Exception as e:
        st.error(f"❌ Error during training: {str(e)}")
    
    finally:
        set_session_value('training_in_progress', False)


def detection_page():
    """Detection page for live PPE monitoring"""
    st.header("🔍 PPE Detection")
    
    # Check if model is available
    model_path = Config.get_trained_model_path() or get_session_value('model_path')
    
    if not model_path or not Path(model_path).exists():
        st.error("⚠️ No trained model found!")
        st.info(f"Expected model at: `{Config.MODELS_DIR / 'best.pt'}`")
        st.warning("Please ensure 'best.pt' exists in the models/ directory or root folder.")
        return
    
    st.success(f"✅ Model Ready")
    
    # Detection mode selection
    st.markdown("### Select Detection Mode")
    mode = st.radio(
        "Choose input type:",
        options=["📸 Image Upload", "🎥 Video Upload", "📹 Live Webcam"],
        horizontal=True
    )
    
    if mode == "📸 Image Upload":
        image_detection_mode(model_path)
    elif mode == "🎥 Video Upload":
        video_detection_mode(model_path)
    elif mode == "📹 Live Webcam":
        live_detection_mode(model_path)


def image_detection_mode(model_path):
    """Enhanced image detection mode with batch processing"""
    st.markdown("### 📷 Image Detection")
    
    # Batch processing option
    batch_mode = st.checkbox("📂 Enable Batch Processing (Multiple Images)", value=False)
    
    if batch_mode:
        uploaded_files = st.file_uploader(
            "Choose images...",
            type=['jpg', 'jpeg', 'png'],
            accept_multiple_files=True,
            help="Upload multiple images for batch PPE detection"
        )
    else:
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=['jpg', 'jpeg', 'png'],
            help="Upload an image for PPE detection"
        )
        uploaded_files = [uploaded_file] if uploaded_file else []
    
    if uploaded_files:
        confidence = get_session_value('confidence')
        detector = PPEDetector(model_path, confidence_threshold=confidence)
        
        batch_results = []
        
        for idx, uploaded_file in enumerate(uploaded_files):
            if batch_mode:
                st.markdown(f"---")
                st.markdown(f"#### Image {idx + 1}/{len(uploaded_files)}: {uploaded_file.name}")
            
            # Load image
            image = Image.open(uploaded_file)
            image_np = np.array(image)
            
            # Convert RGB to BGR for OpenCV
            if len(image_np.shape) == 3:
                image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
            else:
                image_bgr = image_np
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Original Image")
                st.image(image, use_container_width=True)
            
            # Detect with performance metrics
            show_inference_time = get_session_value('show_inference_time', True)
            
            start_time = time.time()
            annotated_image, detections = detector.detect(image_bgr, visualize=True)
            inference_time = time.time() - start_time
            
            # Convert back to RGB for display
            if len(annotated_image.shape) == 3:
                annotated_image_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
            else:
                annotated_image_rgb = annotated_image
            
            with col2:
                st.markdown("#### Detection Results")
                st.image(annotated_image_rgb, use_container_width=True)
                
                # Performance metrics
                if show_inference_time:
                    st.markdown(f'<div class="performance-badge">⚡ Inference: {inference_time*1000:.1f}ms</div>', unsafe_allow_html=True)
            
            # Screenshot download button
            col_a, col_b = st.columns(2)
            with col_a:
                # Download original
                img_buffer = io.BytesIO()
                image.save(img_buffer, format='PNG')
                st.download_button(
                    label="📥 Download Original",
                    data=img_buffer.getvalue(),
                    file_name=f"original_{uploaded_file.name}",
                    mime="image/png"
                )
            
            with col_b:
                # Download detected
                detected_img = Image.fromarray(annotated_image_rgb)
                det_buffer = io.BytesIO()
                detected_img.save(det_buffer, format='PNG')
                st.download_button(
                    label="📥 Download Detected",
                    data=det_buffer.getvalue(),
                    file_name=f"detected_{uploaded_file.name}",
                    mime="image/png"
                )
            
            # Display results with alert system
            display_detection_results(detections, detector, uploaded_file.name)
            
            # Save to batch results
            batch_results.append({
                'filename': uploaded_file.name,
                'timestamp': datetime.now().isoformat(),
                'detections': len(detections),
                'items': [d['class'] for d in detections],
                'inference_time': inference_time
            })
        
        # Batch summary
        if batch_mode and len(uploaded_files) > 1:
            st.markdown("---")
            st.markdown("### 📊 Batch Processing Summary")
            
            df = pd.DataFrame(batch_results)
            st.dataframe(df, use_container_width=True)
            
            # Export batch results
            csv = df.to_csv(index=False)
            st.download_button(
                label="📥 Download Batch Report (CSV)",
                data=csv,
                file_name=f"batch_detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Images", len(uploaded_files))
            with col2:
                st.metric("Total Detections", sum([r['detections'] for r in batch_results]))
            with col3:
                avg_time = sum([r['inference_time'] for r in batch_results]) / len(batch_results)
                st.metric("Avg Inference Time", f"{avg_time*1000:.1f}ms")
        detector = PPEDetector(model_path, confidence_threshold=confidence)
        
        with st.spinner("🔍 Detecting PPE items..."):
            annotated_image, detections = detector.detect(image_bgr, visualize=True)
        
        # Convert back to RGB for display
        if len(annotated_image.shape) == 3:
            annotated_image_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
        else:
            annotated_image_rgb = annotated_image
        
        with col2:
            st.markdown("#### Detection Results")
            st.image(annotated_image_rgb, use_container_width=True)
        
        # Display results
        st.markdown("---")
        display_detection_results(detections, detector)


def video_detection_mode(model_path):
    """Video detection mode with real-time processing"""
    st.markdown("### 🎥 Upload Video for Detection")
    
    uploaded_file = st.file_uploader(
        "Choose a video...",
        type=['mp4', 'avi', 'mov'],
        help="Upload a video for PPE detection"
    )
    
    if uploaded_file:
        # Save uploaded video
        video_path = save_uploaded_file(uploaded_file, str(Config.DATASETS_DIR / "temp"))
        
        if video_path:
            st.success(f"✅ Video uploaded: {uploaded_file.name}")
            
            # Detection mode selection
            col1, col2 = st.columns(2)
            with col1:
                detection_mode = st.radio(
                    "Detection Mode:",
                    ["▶️ Real-Time Playback (Fast)", "📹 Process Full Video (Downloadable)"],
                    help="Real-Time: See detections as video plays | Full Video: Process entire video for download"
                )
            
            with col2:
                frame_skip = st.slider(
                    "Frame Skip (Speed vs Accuracy)",
                    min_value=0,
                    max_value=5,
                    value=1,
                    help="Skip frames to speed up processing. 0 = every frame, 5 = every 6th frame"
                )
            
            if st.button("🚀 Start Detection", type="primary"):
                confidence = get_session_value('confidence')
                detector = PPEDetector(model_path, confidence_threshold=confidence)
                
                if detection_mode == "▶️ Real-Time Playback (Fast)":
                    # Simple real-time video playback
                    st.markdown("### 🎬 Live Detection Preview")
                    
                    cap = cv2.VideoCapture(video_path)
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    fps = int(cap.get(cv2.CAP_PROP_FPS))
                    
                    # Create placeholders
                    video_placeholder = st.empty()
                    progress_bar = st.progress(0)
                    stats_placeholder = st.empty()
                    
                    frame_count = 0
                    total_detections = []
                    
                    try:
                        while True:
                            ret, frame = cap.read()
                            if not ret:
                                break
                            
                            # Process frame (with skip logic)
                            if frame_count % (frame_skip + 1) == 0:
                                annotated_frame, detections = detector.detect(frame, visualize=True)
                                total_detections.extend(detections)
                                
                                # Add info overlay
                                cv2.putText(
                                    annotated_frame,
                                    f"Frame: {frame_count}/{total_frames} | Detections: {len(detections)}",
                                    (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.7,
                                    (0, 255, 0),
                                    2
                                )
                            else:
                                annotated_frame = frame
                            
                            # Display frame
                            video_placeholder.image(
                                cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB),
                                channels="RGB",
                                use_container_width=True
                            )
                            
                            # Update progress
                            progress = (frame_count + 1) / total_frames
                            progress_bar.progress(progress)
                            
                            # Update stats every 30 frames
                            if frame_count % 30 == 0:
                                stats_placeholder.info(
                                    f"⏱️ Processing: {frame_count}/{total_frames} frames | "
                                    f"🎯 Total detections: {len(total_detections)}"
                                )
                            
                            frame_count += 1
                            
                            # Small delay to simulate video playback speed
                            time.sleep(0.01)
                        
                        cap.release()
                        progress_bar.progress(1.0)
                        
                        st.success(f"✅ Processed {frame_count} frames with {len(total_detections)} total detections!")
                        
                        # Show detection summary
                        if total_detections:
                            display_detection_results(total_detections, detector, uploaded_file.name)
                    
                    except Exception as e:
                        st.error(f"Error during processing: {str(e)}")
                        cap.release()
                
                else:
                    # Full video processing mode (original)
                    output_path = str(Config.RUNS_DIR / f"detected_{uploaded_file.name}")
                    
                    progress_placeholder = st.empty()
                    progress_placeholder.info("🔍 Processing full video... This will take a few minutes.")
                    
                    with st.spinner("Processing video..."):
                        detector.detect_video(
                            video_source=video_path,
                            output_path=output_path,
                            display=False,
                            frame_skip=frame_skip
                        )
                    
                    progress_placeholder.success(f"✅ Detection completed! Output saved.")
                    
                    # Offer download
                    if Path(output_path).exists():
                        with open(output_path, 'rb') as f:
                            st.download_button(
                                label="📥 Download Processed Video",
                                data=f,
                                file_name=f"detected_{uploaded_file.name}",
                                mime="video/mp4"
                            )


def live_detection_mode(model_path):
    """Live webcam detection mode using streamlit-webrtc"""
    st.markdown("### 📹 Live Webcam Detection")
    
    try:
        from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, RTCConfiguration
        import av
        
        confidence = get_session_value('confidence')
        detector = PPEDetector(model_path, confidence_threshold=confidence)
        
        class PPEVideoTransformer(VideoTransformerBase):
            def __init__(self):
                self.detector = detector
                self.frame_count = 0
                self.detection_count = 0
            
            def transform(self, frame):
                img = frame.to_ndarray(format="bgr24")
                
                # Process every 3rd frame for performance
                if self.frame_count % 3 == 0:
                    annotated_img, detections = self.detector.detect(img, visualize=True)
                    self.detection_count = len(detections)
                    
                    # Add stats overlay
                    cv2.putText(
                        annotated_img,
                        f"Detections: {self.detection_count}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )
                    img = annotated_img
                
                self.frame_count += 1
                return av.VideoFrame.from_ndarray(img, format="bgr24")
        
        st.info("📌 **Instructions:**\n- Allow camera access when prompted\n- The detection runs in real-time\n- Press STOP to end the stream")
        
        webrtc_streamer(
            key="ppe-detection",
            video_transformer_factory=PPEVideoTransformer,
            rtc_configuration=RTCConfiguration(
                {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
            ),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
        
    except ImportError:
        st.error("⚠️ streamlit-webrtc is not installed!")
        st.info("Install it with: `pip install streamlit-webrtc`")
    except Exception as e:
        st.error(f"Error starting webcam: {str(e)}")
        st.info("Make sure your camera is not being used by another application.")


def display_detection_results(detections, detector, filename="detection"):
    """Enhanced display with alerts, PDF export, and history tracking"""
    st.markdown("### 📊 Detection Summary")
    
    # Get compliance status
    compliance = detector.get_ppe_compliance_status(detections)
    
    # Alert System
    enable_visual_alert = get_session_value('enable_visual_alert', True)
    enable_audio = get_session_value('enable_audio', True)
    
    if not compliance['compliant'] and enable_visual_alert:
        st.markdown(
            '<div class="status-alert">🚨 WARNING: PPE Non-Compliance Detected! Missing required items.</div>',
            unsafe_allow_html=True
        )
        
        # Audio alert simulation (browser-based)
        if enable_audio:
            st.markdown("""
                <audio autoplay style="display:none;">
                    <source src="data:audio/wav;base64,UklGRnoGAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQoGAACBhYqFbF1fdJivrJBhNjVgodDbq2EcBj+a2/LDciUFLIHO8tiJNwgZaLvt559NEAxQp+PwtmMcBjiR1/LMeSwFJHfH8N2QQAoUXrTp66hVFApGn+DyvGYcCDGH0fPTgjMGHm7A7+OWTA4RV6riJHfK8+KTRAoUXrTp66hVFApGn+DyvGYcCDGH0fPTgjMGHm7A7+OWTA4RV6riJHfK8+KTRAoUXrTp66hVFApGn+DyvGYcCDGH0fPTgjMGHm7A7+OWTAwPWbPq7KdTEgxCmt/xuWMbBzGA0PPRgDMHH23B8OOVSg0QWLLi6KJQDwxAmd7vsF4bCDBx/+WRRAoRXbTp7KdTEgxCmt/xuWMbBzGA0PPRgDMHH23B8OOVSg0QWLLi6KJQDwxAmd7vsF4bCDBx/+WRRAoRXbTp7KdTEgxCmt/xuWMbBzGA0PPRgDMHH23B8OOVSg0QWLLi6KJQDwxAmd7vsF4bCDBx/+WRRAoRXbTp7KdTEgxCmt/xuWMbBzGA0PPRgDMHH23B8OOVSg0QWLLi6KJQDwxAmd7vsF4bCDBx/+WRRAoRXbTp7KdTEgxCmt/xuWMbBzGA0PPRgDMHH23B8OOVSg0QWLLi6KJQDwxAmd7vsF4bCDBx/+WRRAoRXbTp7KdTEgxCmt/xuWMbBzGA0PPRgDMHH23B8OOVSg0QWLLi6KJQDwxAmd7vsF4bCDBx/+WRRAoRXbTp7KdTEgxCmt/xuWMbBzGA0PPRgDMHH23B8OOVSg0QWLLi6KJQDwxAmd7vsF4bCDBx/+WRRAoRXbTp7A=="/>
                </audio>
            """, unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Detections", len(detections))
    
    with col2:
        st.metric(
            "Compliance",
            "✅ PASS" if compliance['compliant'] else "❌ FAIL",
            delta=f"{compliance['compliance_percentage']:.0f}%"
        )
    
    with col3:
        st.metric("Missing Items", len(compliance['missing_items']))
    
    with col4:
        st.metric("Detected Items", len(compliance['detected_items']))
    
    # Detailed results
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### ✅ Detected PPE Items")
        if compliance['detected_items']:
            for item in compliance['detected_items']:
                count = sum(1 for d in detections if d['class'] == item)
                st.success(f"✓ {item} ({count})")
        else:
            st.info("No PPE items detected")
    
    with col2:
        st.markdown("#### ❌ Missing PPE Items")
        if compliance['missing_items']:
            for item in compliance['missing_items']:
                st.error(f"✗ {item}")
        else:
            st.success("All required PPE items detected!")
    
    # Detection details
    if detections:
        st.markdown("### 📋 Detection Details")
        
        # Create detailed dataframe
        df = pd.DataFrame([
            {
                'PPE Item': d['class'],
                'Confidence': f"{d['confidence']*100:.1f}%",
                'Status': '✅ Detected'
            }
            for d in detections
        ])
        
        st.dataframe(df, use_container_width=True, hide_index=True)
    
    # Export options
    st.markdown("### 📤 Export Options")
    col1, col2, col3 = st.columns(3)
    
    # Create unique key suffix based on filename and timestamp
    key_suffix = f"{filename}_{datetime.now().strftime('%H%M%S%f')}"
    
    with col1:
        # Text report
        if st.button("📄 Text Report", key=f"txt_report_btn_{key_suffix}"):
            report = create_report(detections, compliance)
            st.download_button(
                label="📥 Download TXT Report",
                data=report,
                file_name=f"ppe_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                key=f"txt_download_{key_suffix}"
            )
    
    with col2:
        # JSON export
        if st.button("📋 JSON Export", key=f"json_export_btn_{key_suffix}"):
            json_data = {
                'timestamp': datetime.now().isoformat(),
                'filename': filename,
                'compliance': compliance['compliant'],
                'detections': detections,
                'summary': {
                    'total_detections': len(detections),
                    'detected_items': compliance['detected_items'],
                    'missing_items': compliance['missing_items']
                }
            }
            st.download_button(
                label="📥 Download JSON",
                data=json.dumps(json_data, indent=2),
                file_name=f"detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
                key=f"json_download_{key_suffix}"
            )
    
    with col3:
        # CSV export
        if st.button("📊 CSV Export", key=f"csv_export_btn_{key_suffix}"):
            if detections:
                df = pd.DataFrame(detections)
                csv = df.to_csv(index=False)
                st.download_button(
                    label="📥 Download CSV",
                    data=csv,
                    file_name=f"detections_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    key=f"csv_download_{key_suffix}"
                )
    
    # Auto-save to history
    auto_save = get_session_value('auto_save_history', False)
    if auto_save:
        save_detection_history(filename, detections, compliance)


def save_detection_history(filename, detections, compliance):
    """Save detection to history file"""
    history_dir = Path("detection_history")
    history_dir.mkdir(exist_ok=True)
    
    history_entry = {
        'timestamp': datetime.now().isoformat(),
        'filename': filename,
        'compliance': compliance['compliant'],
        'detections': len(detections),
        'detected_items': compliance['detected_items'],
        'missing_items': compliance['missing_items']
    }
    
    history_file = history_dir / "history.jsonl"
    with open(history_file, 'a') as f:
        f.write(json.dumps(history_entry) + '\n')


def about_page():
    """About page"""
    st.header("ℹ️ About Indus AI Week - PPE Detection System")
    
    st.markdown("""
    ##  FOR NVD LAB SAFETY COMPLIANCE
    
    ### Overview
    The Indus AI PPE Detection System is a professional-grade computer vision solution designed to monitor
    and ensure compliance with laboratory safety protocols. Using state-of-the-art YOLO11 deep learning
    models, the system can detect and identify essential PPE items in real-time.
    
    ### Detected PPE Items
    The system is trained to detect the following PPE items:
    1. 🥼 **Labcoat** - Essential protective clothing for lab work
    2. 🧤 **Gloves** - Hand protection against chemicals and contaminants
    3. 🧢 **Head Cover** - Protection for hair and head
    4. 👟 **Shoe Cover** - Footwear protection
    
    ### Key Features
    - ✅ **Real-time Video Detection**: See PPE detections as video plays
    - ✅ **Image Detection**: Upload and analyze images instantly
    - ✅ **Live Webcam Detection**: Real-time detection with your camera
    - ✅ **High Accuracy**: Powered by YOLO11 architecture
    - ✅ **Live Preview**: Instant feedback with frame-by-frame detection
    - ✅ **User-Friendly**: Intuitive Streamlit interface
    
    ### Technology Stack
    - **Deep Learning**: Ultralytics YOLO11
    - **Computer Vision**: OpenCV
    - **Interface**: Streamlit
    - **Language**: Python 3.8+
    - **Dataset**: Roboflow
    
    ### Use Cases
    - Laboratory safety monitoring
    - Manufacturing facility compliance
    - Healthcare facility safety
    - Food processing safety
    - Clean room environments
    
    ### Develop by
    **Muhammad Usman Arshad**
    
    ---
    
    *An effort to enhance workplace safety through AI-powered PPE detection.*
    """)


def main():
    """Main application entry point"""
    # Render header and sidebar
    render_header()
    render_sidebar()
    
    # Navigation
    page = st.radio(
        "Navigate:",
        options=["🔍 Detection", "📊 History", "ℹ️ About"],
        horizontal=True,
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    
    # Route to appropriate page
    if page == "🔍 Detection":
        detection_page()
    elif page == "📊 History":
        history_page()
    elif page == "ℹ️ About":
        about_page()


def history_page():
    """Detection history and analytics page with professional visualizations"""
    st.markdown("## 📊 Detection History & Analytics")
    
    history_dir = Path("detection_history")
    history_file = history_dir / "history.jsonl"
    
    if not history_file.exists():
        st.info("📭 No detection history yet. Enable 'Auto-save Detection History' in Advanced Settings and perform some detections!")
        return
    
    # Load history
    history = []
    with open(history_file, 'r') as f:
        for line in f:
            history.append(json.loads(line))
    
    if not history:
        st.info("📭 No detection history yet.")
        return
    
    st.success(f"📁 Found {len(history)} detection records")
    
    # Statistics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Detections", len(history))
    
    with col2:
        compliant = sum(1 for h in history if h['compliance'])
        st.metric("Compliant", compliant)
    
    with col3:
        non_compliant = len(history) - compliant
        st.metric("Non-Compliant", non_compliant)
    
    with col4:
        compliance_rate = (compliant / len(history)) * 100 if history else 0
        st.metric("Compliance Rate", f"{compliance_rate:.1f}%")
    
    # Prepare dataframe for visualizations
    df = pd.DataFrame(history)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['compliant_num'] = df['compliance'].astype(int)
    df['date'] = df['timestamp'].dt.date
    
    # Professional Charts using Plotly
    if PLOTLY_AVAILABLE:
        
        # 1. Compliance Trend Timeline
        st.markdown("### 📈 Compliance Trend Over Time")
        fig_timeline = go.Figure()
        
        # Add compliance line
        fig_timeline.add_trace(go.Scatter(
            x=df['timestamp'],
            y=df['compliant_num'],
            mode='lines+markers',
            name='Compliance Status',
            line=dict(color='#2ea44f', width=3),
            marker=dict(size=8, color=df['compliant_num'], 
                       colorscale=[[0, '#da3633'], [1, '#2ea44f']],
                       showscale=False),
            hovertemplate='<b>Time:</b> %{x}<br><b>Status:</b> %{text}<br><extra></extra>',
            text=['Compliant' if x == 1 else 'Non-Compliant' for x in df['compliant_num']]
        ))
        
        fig_timeline.update_layout(
            title="Compliance Status Timeline",
            xaxis_title="Time",
            yaxis_title="Compliance (1=Yes, 0=No)",
            hovermode='x unified',
            height=400,
            template='plotly_white'
        )
        st.plotly_chart(fig_timeline, use_container_width=True)
        
        # 2. Daily Compliance Summary
        st.markdown("### 📊 Daily Compliance Statistics")
        daily_stats = df.groupby('date').agg({
            'compliant_num': ['sum', 'count']
        }).reset_index()
        daily_stats.columns = ['date', 'compliant_count', 'total_count']
        daily_stats['non_compliant_count'] = daily_stats['total_count'] - daily_stats['compliant_count']
        daily_stats['compliance_rate'] = (daily_stats['compliant_count'] / daily_stats['total_count'] * 100).round(1)
        
        fig_daily = go.Figure()
        fig_daily.add_trace(go.Bar(
            x=daily_stats['date'],
            y=daily_stats['compliant_count'],
            name='Compliant',
            marker_color='#2ea44f',
            hovertemplate='<b>Date:</b> %{x}<br><b>Compliant:</b> %{y}<br><extra></extra>'
        ))
        fig_daily.add_trace(go.Bar(
            x=daily_stats['date'],
            y=daily_stats['non_compliant_count'],
            name='Non-Compliant',
            marker_color='#da3633',
            hovertemplate='<b>Date:</b> %{x}<br><b>Non-Compliant:</b> %{y}<br><extra></extra>'
        ))
        
        fig_daily.update_layout(
            title="Daily Compliance vs Non-Compliance",
            xaxis_title="Date",
            yaxis_title="Number of Detections",
            barmode='stack',
            height=400,
            template='plotly_white'
        )
        st.plotly_chart(fig_daily, use_container_width=True)
        
        # 3. Compliance Distribution Pie Chart
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🥧 Overall Compliance Distribution")
            fig_pie = go.Figure(data=[go.Pie(
                labels=['Compliant', 'Non-Compliant'],
                values=[compliant, non_compliant],
                marker=dict(colors=['#2ea44f', '#da3633']),
                hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>',
                textinfo='label+percent',
                hole=0.4
            )])
            fig_pie.update_layout(
                title="Compliance Status Distribution",
                height=350,
                template='plotly_white'
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            # 4. Detection Count Distribution
            st.markdown("### 📦 Detection Count Distribution")
            detection_counts = df['detections'].value_counts().sort_index()
            fig_detection = go.Figure(data=[go.Bar(
                x=detection_counts.index,
                y=detection_counts.values,
                marker_color='#1f77b4',
                hovertemplate='<b>Detections:</b> %{x}<br><b>Frequency:</b> %{y}<br><extra></extra>'
            )])
            fig_detection.update_layout(
                title="Frequency of Detection Counts",
                xaxis_title="Number of PPE Items Detected",
                yaxis_title="Frequency",
                height=350,
                template='plotly_white'
            )
            st.plotly_chart(fig_detection, use_container_width=True)
        
        # 5. PPE Items Detection Frequency
        st.markdown("### 🎯 PPE Items Detection Frequency")
        all_detected_items = []
        all_missing_items = []
        for record in history:
            all_detected_items.extend(record.get('detected_items', []))
            all_missing_items.extend(record.get('missing_items', []))
        
        if all_detected_items or all_missing_items:
            # Count frequencies
            from collections import Counter
            detected_counts = Counter(all_detected_items)
            missing_counts = Counter(all_missing_items)
            
            # Combine all PPE items
            all_items = set(list(detected_counts.keys()) + list(missing_counts.keys()))
            
            fig_ppe = go.Figure()
            fig_ppe.add_trace(go.Bar(
                x=list(all_items),
                y=[detected_counts.get(item, 0) for item in all_items],
                name='Detected',
                marker_color='#2ea44f',
                hovertemplate='<b>%{x}</b><br>Detected: %{y} times<br><extra></extra>'
            ))
            fig_ppe.add_trace(go.Bar(
                x=list(all_items),
                y=[missing_counts.get(item, 0) for item in all_items],
                name='Missing',
                marker_color='#da3633',
                hovertemplate='<b>%{x}</b><br>Missing: %{y} times<br><extra></extra>'
            ))
            
            fig_ppe.update_layout(
                title="PPE Items: Detected vs Missing",
                xaxis_title="PPE Item",
                yaxis_title="Frequency",
                barmode='group',
                height=400,
                template='plotly_white'
            )
            st.plotly_chart(fig_ppe, use_container_width=True)
        
        # 6. Compliance Rate Trend
        st.markdown("### 📉 Compliance Rate Trend")
        daily_stats['date_str'] = daily_stats['date'].astype(str)
        fig_rate = go.Figure()
        fig_rate.add_trace(go.Scatter(
            x=daily_stats['date'],
            y=daily_stats['compliance_rate'],
            mode='lines+markers',
            name='Compliance Rate',
            line=dict(color='#1f77b4', width=3),
            marker=dict(size=10),
            fill='tozeroy',
            fillcolor='rgba(31, 119, 180, 0.2)',
            hovertemplate='<b>Date:</b> %{x}<br><b>Compliance Rate:</b> %{y:.1f}%<br><extra></extra>'
        ))
        
        # Add target line at 100%
        fig_rate.add_hline(y=100, line_dash="dash", line_color="green", 
                          annotation_text="Target: 100%")
        
        fig_rate.update_layout(
            title="Daily Compliance Rate Trend",
            xaxis_title="Date",
            yaxis_title="Compliance Rate (%)",
            hovermode='x unified',
            height=400,
            template='plotly_white',
            yaxis=dict(range=[0, 105])
        )
        st.plotly_chart(fig_rate, use_container_width=True)
    else:
        st.warning("⚠️ Plotly not installed. Install it with: `pip install plotly`")
        st.info("Showing basic chart instead...")
        # Fallback to basic line chart
        st.markdown("### 📈 Compliance Trend")
        st.line_chart(df.set_index('timestamp')['compliant_num'])
    
    # Recent detections
    st.markdown("### 🕐 Recent Detections")
    
    # Display last 10 records
    recent = history[-10:][::-1]  # Last 10, reversed
    
    for record in recent:
        with st.expander(f"📁 {record['filename']} - {record['timestamp'][:19]}"):
            col1, col2 = st.columns(2)
            
            with col1:
                status = "✅ COMPLIANT" if record['compliance'] else "❌ NON-COMPLIANT"
                st.markdown(f"**Status:** {status}")
                st.markdown(f"**Detections:** {record['detections']}")
            
            with col2:
                st.markdown("**Detected Items:**")
                for item in record['detected_items']:
                    st.success(f"✓ {item}")
                
                if record['missing_items']:
                    st.markdown("**Missing Items:**")
                    for item in record['missing_items']:
                        st.error(f"✗ {item}")
    
    # Export history
    st.markdown("### 📤 Export History")
    
    if st.button("📥 Export Full History (CSV)"):
        df = pd.DataFrame(history)
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download History CSV",
            data=csv,
            file_name=f"detection_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    
    # Clear history option
    st.markdown("---")
    if st.button("🗑️ Clear History", type="secondary"):
        if st.checkbox("⚠️ Are you sure? This cannot be undone."):
            history_file.unlink()
            st.success("✅ History cleared!")
            st.rerun()


if __name__ == "__main__":
    main()

