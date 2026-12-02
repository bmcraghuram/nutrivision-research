import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from pyzbar.pyzbar import decode
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import requests

# Add custom CSS to the app for aesthetics
def custom_css():
    st.markdown("""
        <style>
            body {
                background-color: #F0F0F0; /* Light grey background */
            }
            h1 { /* NutriVision title */
                color: #008000; /* Green color */
                font-size: 3em; /* Larger font size for NutriVision logo */
            }
            h2 { /* Subtitle style */
                color: #505050; /* Dark grey color */
                font-size: 2.5em; /* Smaller than NutriVision but larger than usual */
            }
            .css-2trqyj .stFileUploader { /* Uploader customization */
                font-size: 1.25em; /* Larger font size for uploader text */
                color: #505050; /* Dark grey color, consistent with subtitle */
            }
            .stButton>button { /* Button styling */
                color: white;
                background-color: #32CD32;
                border-radius: 5px;
            }
        </style>
        """, unsafe_allow_html=True)

custom_css()

# Initialize and load the MobileNetV2 model
@st.cache(allow_output_mutation=True)
def load_model():
    return MobileNetV2(weights='imagenet')
model = load_model()

def load_and_preprocess_image(uploaded_file):
    img = Image.open(uploaded_file).convert('RGB')
    img = img.resize((224, 224), Image.ANTIALIAS)
    img_array = np.array(img)
    img_array_expanded = np.expand_dims(img_array, axis=0)
    return preprocess_input(img_array_expanded)

def predict_image(img_tensor):
    preds = model.predict(img_tensor)
    return decode_predictions(preds, top=1)[0][0]

def read_barcode(image):
    image = np.array(image.convert('RGB'))
    gray_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    decoded_objects = decode(gray_image)
    if decoded_objects:
        return decoded_objects[0].data.decode('utf-8')
    return None

def get_product_info(barcode):
    url = f'https://world.openfoodfacts.org/api/v0/product/{barcode}.json'
    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()
        if 'product' in data:
            product_info = data['product']
            nutriments = product_info.get('nutriments', {})
            major_nutrients = {
                'Energy_kcal': nutriments.get('energy-kcal_100g', 'No data'),
                'Protein': nutriments.get('proteins_100g', 'No data'),
                'Carbohydrates': nutriments.get('carbohydrates_100g', 'No data'),
                'Sugars': nutriments.get('sugars_100g', 'No data'),
                'Fat': nutriments.get('fat_100g', 'No data'),
                'Saturated Fat': nutriments.get('saturated-fat_100g', 'No data'),
                'Fiber': nutriments.get('fiber_100g', 'No data'),
                'Sodium': nutriments.get('sodium_100g', 'No data')
            }
            return product_info.get('product_name', 'Unknown'), major_nutrients
    return None

def search_product_and_get_nutritional_info(product_name):
    url = "https://world.openfoodfacts.org/cgi/search.pl"
    params = {
        'search_terms': product_name,
        'search_simple': 1,
        'action': 'process',
        'json': 1,
        'page_size': 1
    }
    response = requests.get(url, params=params)
    data = response.json()
    if data['products']:
        product = data['products'][0]
        nutrients = product.get('nutriments', {})
        nutritional_info = {
            'Energy_kcal': nutrients.get('energy-kcal_100g', 'No data'),
            'Protein': nutrients.get('proteins_100g', 'No data'),
            'Carbohydrates': nutrients.get('carbohydrates_100g', 'No data'),
            'Sugars': nutrients.get('sugars_100g', 'No data'),
            'Fat': nutrients.get('fat_100g', 'No data'),
            'Saturated Fat': nutrients.get('saturated-fat_100g', 'No data'),
            'Fiber': nutrients.get('fiber_100g', 'No data'),
            'Sodium': nutrients.get('sodium_100g', 'No data')
        }
        return nutritional_info
    else:
        return "Product not found"

# App Interface
st.markdown('<h1>NutriVision</h1>', unsafe_allow_html=True)  # NutriVision logo as the top line
st.markdown('<h2>Food Image and Barcode Recognition for Nutritional Info</h2>', unsafe_allow_html=True)  # Subtitle

uploaded_file = st.file_uploader("Upload an image of food or barcode", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    st.image(uploaded_file, caption='Uploaded Image', use_column_width=True)
    barcode = read_barcode(Image.open(uploaded_file))
    if barcode:
        st.write("Barcode Detected:", barcode)
        product_name, nutrients = get_product_info(barcode)
        if product_name:
            st.write("Product Name:", product_name)
            st.write("Nutritional Information:")
            for key, value in nutrients.items():
                st.write(f"{key}: {value}")
        else:
            st.write("No product information available for this barcode.")
    else:
        img_tensor = load_and_preprocess_image(uploaded_file)
        prediction = predict_image(img_tensor)
        st.write("Predicted Category:", prediction[1])
        st.write("Fetching nutritional information...")
        nutrients = search_product_and_get_nutritional_info(prediction[1])
        if isinstance(nutrients, dict):
            st.write("Nutritional Information:")
            for key, value in nutrients.items():
                st.write(f"{key}: {value}")
        else:
            st.write(nutrients)