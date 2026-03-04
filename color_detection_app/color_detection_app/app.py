from flask import Flask, render_template, request, redirect, url_for
import os
import cv2
import numpy as np
from sklearn.cluster import KMeans
from collections import Counter
import joblib

# Initialize Flask app
app = Flask(__name__)

# Load the model and scaler
color_model = joblib.load("model/color_model.pkl")
scaler = joblib.load("model/scaler.pkl")

# Configure upload folder
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Function to check allowed file extensions
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Predict color name from RGB values
def predict_color(rgb_values):
    scaled = scaler.transform([rgb_values])
    return color_model.predict(scaled)[0]

# Process image and extract dominant colors
def process_image(image_path, num_colors=5):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Resize for faster processing
    resized = cv2.resize(image, (300, 300), interpolation=cv2.INTER_AREA)
    
    # Reshape to 2D array of pixels
    pixels = resized.reshape(-1, 3)
    
    # Find dominant colors using K-Means
    kmeans = KMeans(n_clusters=num_colors, n_init=10, random_state=42)
    kmeans.fit(pixels)
    
    # Get color information
    counts = Counter(kmeans.labels_)
    total_pixels = sum(counts.values())
    percentages = {i: count/total_pixels for i, count in counts.items()}
    
    return kmeans.cluster_centers_.astype(int), percentages

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            # Create upload directory if not exists
            if not os.path.exists(app.config['UPLOAD_FOLDER']):
                os.makedirs(app.config['UPLOAD_FOLDER'])
            
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            
            # Process the image
            dominant_colors, color_percentages = process_image(filepath)
            
            # Predict color names
            results = []
            for i, (color, perc) in enumerate(zip(dominant_colors, color_percentages.values())):
                color_name = predict_color(color)
                results.append({
                    'name': color_name,
                    'rgb': color.tolist(),
                    'percentage': f"{perc:.2%}"
                })
            
            return render_template('index.html', results=results, image_url=filepath)
    
    return render_template('index.html')

if __name__ == "__main__":
    app.run(debug=True)
