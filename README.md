# 🛡️ AI-Based PPE Detection System

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-red)
![YOLO11](https://img.shields.io/badge/YOLO-11-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

A professional AI-powered Personal Protective Equipment (PPE) detection system built with Streamlit and YOLO11. Designed for NVD Repair Lab safety compliance monitoring.

## 🌟 Features

### 🔍 Detection Modes
- **📸 Image Detection**: Upload single or batch images for PPE analysis
- **🎥 Video Detection**: Real-time video processing with frame-by-frame analysis
- **📹 Live Webcam**: Real-time detection using your camera

### 🎯 PPE Items Detected
- 🥼 **Labcoat** - Essential protective clothing
- 🧤 **Gloves** - Hand protection
- 🧢 **Head Cover** - Hair and head protection
- 👟 **Shoe Cover** - Footwear protection

### 💡 Smart Features
- ✅ Real-time compliance monitoring
- 🚨 Visual and audio alerts for non-compliance
- 📊 Professional analytics dashboard with Plotly charts
- 📈 Detection history tracking
- 📤 Export reports (PDF, CSV, JSON)
- 🌙 Dark/Light theme toggle
- ⚙️ Adjustable confidence threshold
- 🔄 Batch processing support

### 📊 Analytics & Reporting
- Compliance trend timeline
- Daily statistics
- PPE item frequency analysis
- Compliance rate tracking
- Historical data visualization

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- Webcam (optional, for live detection)
- GPU recommended for faster processing

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/ppe-detection-system.git
   cd ppe-detection-system
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download or train your model**
   - Place your trained `best.pt` model in the `models/` directory
   - Or use the default model in the root directory

5. **Run the application**
   ```bash
   streamlit run app.py
   ```

6. **Open your browser**
   - Navigate to `http://localhost:8501`

## 📁 Project Structure

```
ppe-detection-system/
├── app.py                          # Main Streamlit application
├── config.py                       # Configuration settings
├── data_module.py                  # Dataset management
├── train_module.py                 # Model training
├── detection_module.py             # Detection logic
├── utils.py                        # Utility functions
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── .gitignore                      # Git ignore rules
├── best.pt                         # Trained YOLO model
├── data.yaml                       # Dataset configuration
├── models/                         # Model storage
│   └── best.pt                     # Best trained model
├── datasets/                       # Dataset directory
│   ├── train/
│   ├── valid/
│   └── test/
├── detection_history/              # Detection logs
│   └── history.jsonl
├── detection_results/              # Saved results
│   ├── images/
│   └── videos/
└── logs/                          # Application logs
```

## ⚙️ Configuration

Edit `config.py` to customize:

```python
class Config:
    PAGE_TITLE = "PPE Detection System"
    CONFIDENCE_THRESHOLD = 0.5
    PPE_CLASSES = ["Labcoat", "Gloves", "Head Cover", "Shoe Cover"]
    BASE_MODEL = "yolo11n.pt"
```

## 🎮 Usage Guide

### 1. Image Detection

1. Navigate to **🔍 Detection** page
2. Select **📸 Image Upload**
3. Choose single or batch mode
4. Upload images
5. View results and compliance status
6. Export reports if needed

### 2. Video Detection

1. Navigate to **🔍 Detection** page
2. Select **🎥 Video Upload**
3. Upload video file
4. Click **Start Detection**
5. Download processed video

### 3. Live Detection

1. Navigate to **🔍 Detection** page
2. Select **📹 Live Webcam**
3. Allow camera access
4. Real-time detection starts automatically

### 4. View History

1. Navigate to **📊 History** page
2. View analytics and trends
3. Export historical data

## 📊 Analytics Dashboard

The system provides comprehensive analytics:

- **Compliance Timeline**: Track compliance over time
- **Daily Statistics**: View daily detection summaries
- **PPE Frequency**: Most detected/missing items
- **Compliance Rate**: Overall compliance percentage
- **Trend Analysis**: Identify patterns and improvements

## 🔧 Advanced Configuration

### Adjust Detection Sensitivity

In the sidebar:
1. Go to **Detection Settings**
2. Adjust **Confidence Threshold** (0.1 - 1.0)
3. Higher = stricter, Lower = more detections

### Enable/Disable Alerts

In **Advanced Settings**:
- 🔊 Audio Alerts
- 🚨 Visual Alerts
- 📁 Auto-save History

## 🎨 Themes

Toggle between Dark and Light modes:
- Sidebar → **🌙 Dark Mode**

## 🚀 Deployment Options

### Option 1: Streamlit Cloud

1. Push your code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Deploy your repository
4. Access your app online

### Option 2: Docker

```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

Build and run:
```bash
docker build -t ppe-detection .
docker run -p 8501:8501 ppe-detection
```

### Option 3: Heroku

1. Create `Procfile`:
   ```
   web: streamlit run app.py --server.port=$PORT --server.address=0.0.0.0
   ```

2. Create `setup.sh`:
   ```bash
   mkdir -p ~/.streamlit/
   echo "[server]
   headless = true
   port = $PORT
   enableCORS = false
   " > ~/.streamlit/config.toml
   ```

3. Deploy:
   ```bash
   heroku create your-app-name
   git push heroku main
   ```

## 🔐 Security Best Practices

1. **Never commit**:
   - API keys
   - Trained models (use Git LFS)
   - Large datasets
   - Personal data

2. **Use environment variables**:
   ```python
   import os
   API_KEY = os.getenv('ROBOFLOW_API_KEY')
   ```

3. **Add to .gitignore**:
   - `*.pt` files
   - `datasets/`
   - `detection_history/`
   - `.env`

## 📦 Model Training

To train your own model:

1. Prepare your dataset on Roboflow
2. Get your API key
3. Use the training module:
   ```python
   from train_module import PPEModelTrainer
   
   trainer = PPEModelTrainer('yolo11n.pt')
   results = trainer.train(
       data_yaml_path='data.yaml',
       epochs=100,
       batch_size=16
   )
   ```

Or use the provided Jupyter notebook: `Construction_PPE_HardHat_Training.ipynb`

## 🐛 Troubleshooting

### Model Not Found
```
Error: No trained model found!
```
**Solution**: Ensure `best.pt` exists in `models/` or root directory

### CUDA Out of Memory
```
RuntimeError: CUDA out of memory
```
**Solution**: 
- Reduce batch size
- Use smaller model (yolo11n.pt)
- Process on CPU

### Webcam Not Working
```
Error: Camera not accessible
```
**Solution**:
- Check camera permissions
- Close other apps using camera
- Try different browser

### Plotly Charts Not Showing
```
Warning: Plotly not installed
```
**Solution**:
```bash
pip install plotly>=5.14.0
```

## 📈 Performance Tips

1. **Use GPU**: CUDA-enabled GPU for faster processing
2. **Optimize Model**: Use smaller models for real-time
3. **Batch Processing**: Process multiple images at once
4. **Confidence Threshold**: Adjust based on your needs

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

**Muhammad Usman Arshad**
- Project: AI-Based PPE Detection System
- Purpose: NVD Repair Lab Safety Compliance

## 🙏 Acknowledgments

- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) - Object detection model
- [Streamlit](https://streamlit.io/) - Web application framework
- [Roboflow](https://roboflow.com/) - Dataset management
- [Plotly](https://plotly.com/) - Interactive visualizations

## 📞 Support

For issues, questions, or suggestions:
- Open an issue on GitHub
- Check the troubleshooting section
- Review the documentation

## 🔮 Future Enhancements

- [ ] Multi-language support
- [ ] Mobile app version
- [ ] Email notifications
- [ ] Integration with access control systems
- [ ] Advanced analytics dashboard
- [ ] Custom PPE classes
- [ ] Cloud storage integration
- [ ] API endpoints for integration

## 📊 System Requirements

### Minimum Requirements
- OS: Windows 10, Ubuntu 18.04, or macOS 10.14+
- Python: 3.8+
- RAM: 4GB
- Storage: 2GB

### Recommended Requirements
- OS: Windows 11, Ubuntu 20.04+, or macOS 11+
- Python: 3.9+
- RAM: 8GB
- GPU: NVIDIA GPU with CUDA support
- Storage: 5GB

## 🎯 Use Cases

- **Laboratories**: Ensure lab coat and glove compliance
- **Manufacturing**: Monitor PPE usage on factory floors
- **Healthcare**: Verify protective equipment usage
- **Food Processing**: Ensure hygiene compliance
- **Construction**: Hard hat and safety gear monitoring

---

**⚠️ Important**: This system is designed to assist with safety monitoring but should not be the sole method of ensuring compliance. Always follow your organization's safety protocols.

**Made with ❤️ for workplace safety**
