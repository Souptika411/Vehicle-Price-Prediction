import pandas as pd
import joblib
import os
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

MODEL_PATH = "model_pipeline.pkl"
DATA_PATH = "dataset.csv"

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

# Train and save model if not already done
def train_model(df):
    df = df.dropna(subset=['price'])

    features = ['year', 'make', 'model', 'trim', 'cylinders', 'fuel', 'mileage',
                'transmission', 'body', 'doors', 'drivetrain']
    target = 'price'

    X = df[features]
    y = df[target]

    cat_cols = X.select_dtypes(include='object').columns.tolist()
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols)
    ])

    model_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', RandomForestRegressor(n_estimators=100, random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model_pipeline.fit(X_train, y_train)

    joblib.dump(model_pipeline, MODEL_PATH)

# Load or train model
if not os.path.exists(MODEL_PATH):
    st.info("🔧 Training model for the first time...")
    df = load_data()
    train_model(df)
    st.success("✅ Model trained and saved.")
else:
    st.success("✅ Pre-trained model loaded.")

# Load trained model
model = joblib.load(MODEL_PATH)

# Streamlit App
st.title("🚗 Vehicle Price Prediction App")

with st.form("predict_form"):
    make = st.selectbox("Make", ['Ford', 'Toyota', 'BMW', 'Jeep', 'RAM', 'GMC', 'Dodge'])
    model_name = st.text_input("Model")
    trim = st.text_input("Trim (e.g., Limited, Sport, LX)", "Base")  # ✅ Added trim input
    year = st.number_input("Year", min_value=1990, max_value=2025, value=2023)
    cylinders = st.number_input("Cylinders", min_value=2.0, max_value=12.0, value=6.0)
    fuel = st.selectbox("Fuel", ['Gasoline', 'Diesel', 'Electric', 'Hybrid'])
    mileage = st.number_input("Mileage (in miles)", min_value=0.0, value=10.0)
    transmission = st.selectbox("Transmission", ['Automatic', 'Manual', '8-Speed Automatic', '6-Speed Automatic'])
    body = st.selectbox("Body Style", ['SUV', 'Sedan', 'Pickup Truck', 'Hatchback', 'Coupe'])
    doors = st.number_input("Number of Doors", min_value=2.0, max_value=6.0, value=4.0)
    drivetrain = st.selectbox("Drivetrain", ['Front-wheel Drive', 'Rear-wheel Drive', 'All-wheel Drive', 'Four-wheel Drive'])

    submitted = st.form_submit_button("Predict Price")
    if submitted:
        input_data = pd.DataFrame([{
            'make': make,
            'model': model_name,
            'trim': trim,  # ✅ Required to match training columns
            'year': year,
            'cylinders': cylinders,
            'fuel': fuel,
            'mileage': mileage,
            'transmission': transmission,
            'body': body,
            'doors': doors,
            'drivetrain': drivetrain
        }])

        prediction = model.predict(input_data)[0]
        st.success(f"💰 Estimated Price: ${prediction:,.2f}")
