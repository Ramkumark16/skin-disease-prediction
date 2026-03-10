# Skin Disease Prediction Chatbot

A web-based chatbot application that uses machine learning to predict skin conditions based on user descriptions and potentially uploaded images. Built with Python, TensorFlow/Keras, and Flask.

## Features

- Interactive chat interface for skin condition assessment
- Machine learning model trained on HAM10000 dataset
- Responsive web frontend
- RESTful API backend
- Support for multiple skin condition classifications

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup Steps

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Ramkumark16/skin-disease-prediction.git
   cd skin-disease-prediction
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application:**
   ```bash
   python backend/skin_chatbot.py
   ```

4. **Open your browser and navigate to:**
   ```
   http://localhost:5000
   ```

## Usage

1. Start the Flask server using the command above
2. Open the web interface in your browser
3. Describe your skin condition in the chat interface
4. The chatbot will provide predictions and recommendations

## Training the Model

To retrain or modify the machine learning model:

```bash
python train.py
```

**Note:** The training script requires the HAM10000 dataset images, which are not included in this repository due to their large size (approximately 5GB). You can download the dataset from:
- [HAM10000 Dataset](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)

## Project Structure

```
skin-chatbot/
├── backend/
│   ├── skin_chatbot.py          # Main Flask application
│   ├── skin_condition_model.h5  # Trained ML model
│   ├── label_encoder.pkl        # Label encoder for predictions
│   ├── static/
│   │   ├── script.js            # Frontend JavaScript
│   │   └── styles.css           # CSS styles
│   └── templates/
│       └── index.html           # Main HTML template
├── HAM10000_metadata.csv        # Dataset metadata
├── requirements.txt             # Python dependencies
├── train.py                     # Model training script
└── README.md                    # This file
```

## Dataset

This project uses the HAM10000 dataset, which contains 10,015 dermatoscopic images of pigmented lesions. The dataset includes 7 different classes of skin lesions:

- Melanocytic nevi
- Melanoma
- Benign keratosis-like lesions
- Basal cell carcinoma
- Actinic keratoses
- Vascular lesions
- Dermatofibroma

## Technologies Used

- **Backend:** Python, Flask
- **Machine Learning:** TensorFlow/Keras
- **Frontend:** HTML5, CSS3, JavaScript
- **Data Processing:** Pandas, NumPy, scikit-learn
- **Image Processing:** OpenCV, PIL

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- HAM10000 dataset creators
- TensorFlow/Keras community
- Flask framework contributors