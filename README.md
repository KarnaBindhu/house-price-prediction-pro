# 🏡 Hyderabad House Price Prediction

An end-to-end Machine Learning project that estimates residential property prices in Hyderabad using property area, BHK, property type, and location.

🌐 **Live Demo:** [Try the Application](https://house-price-prediction-pro-pprsmgeypor4mkfqievrlo.streamlit.app/)

💻 **GitHub Repository:** [House Price Prediction Pro](https://github.com/KarnaBindhu/house-price-prediction-pro)

---

## 📌 Project Overview

This project uses Machine Learning to estimate property prices in Hyderabad based on user-provided property details.

It demonstrates a complete ML workflow, from data collection and preprocessing to model evaluation, application development, and cloud deployment.

Users can enter property information through an interactive Streamlit application and receive an estimated price.

## ✨ Features

- Predict property prices using a trained ML model.
- Enter property area and BHK.
- Select property type.
- Enter the property location.
- View estimated property prices.
- Interactive Streamlit web application.
- Deployed online using Streamlit Community Cloud.

## 📊 Dataset

- **Source:** [Hugging Face – Saathwik56/houseprice](https://huggingface.co/datasets/Saathwik56/houseprice)
- **Original records:** 3,660
- **Target variable:** Price

### Input Features

| Feature | Description |
|---|---|
| Area | Property area |
| BHK | Number of bedrooms |
| Property Type | Apartment, Villa, Residential Plot, etc. |
| Location | Property location in Hyderabad |

**Important:** The dataset documentation does not clearly establish the units of price and area. Predictions therefore use the original dataset's price units.

## 🛠️ Technologies Used

- **Programming:** Python
- **Data Processing:** Pandas, NumPy
- **Data Visualization:** Matplotlib
- **Machine Learning:** Scikit-learn
- **Model Storage:** Joblib
- **Testing:** Pytest
- **Web Application:** Streamlit
- **Version Control:** Git and GitHub
- **Deployment:** Streamlit Community Cloud

## ⚙️ Machine Learning Workflow

1. Dataset collection
2. Exploratory Data Analysis (EDA)
3. Data quality analysis
4. Data preprocessing
5. Feature engineering
6. Model training
7. Model comparison
8. Hyperparameter tuning
9. Model evaluation
10. Error analysis
11. Automated testing
12. Streamlit application development
13. Cloud deployment

## 🤖 Model Selection

The final model is a **Log-transformed Extra Trees Regressor**.

Different regression models were evaluated, and Extra Trees achieved the best results in the reported holdout evaluation.

### Model Performance

A group-aware train-test split was used.

| Metric | Result |
|---|---:|
| Training Records | 2,979 |
| Testing Records | 681 |
| MAE | 32.405 |
| RMSE | 106.217 |
| R² Score | 0.757 |

### Model Comparison

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Median Baseline | 87.510 | 223.660 | -0.079 |
| Random Forest | 37.140 | 121.238 | 0.683 |
| Extra Trees | 32.405 | 106.217 | 0.757 |
| Tuned Extra Trees | 34.442 | 121.720 | 0.680 |

These results represent one holdout evaluation and do not guarantee performance on future property listings.

## 🖥️ Application Preview

The project includes an interactive Streamlit application with:

- Hyderabad city background.
- Property showcase image.
- Property details input section.
- Machine Learning prediction result.
- Property summary.

**Live Application:**  
https://house-price-prediction-pro-pprsmgeypor4mkfqievrlo.streamlit.app/

### Homepage
![Hyderabad House Prediction Homepage](screenshots/homepage.png)

### Prediction Result
![House Price Prediction Result](screenshots/prediction.png)

## 📁 Project Structure

```text
house-price-prediction-pro/
│
├── app.py
├── assets/
│   ├── house.jpg
│   └── hyderabad_city.jpg
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
├── notebooks/
├── reports/
│   └── figures/
│
├── src/
├── tests/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/KarnaBindhu/house-price-prediction-pro.git
cd house-price-prediction-pro
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

**Note:** The trained model file must be available in the `models/` directory to run predictions locally.

## 🧪 Automated Testing

Run the automated tests using:

```bash
python -m pytest tests/ -v
```

Previously completed test run: **3 tests passed.**

## ⚠️ Limitations

- Price and area units are not verified.
- Property age, floor, amenities, and furnishing details are unavailable.
- Predictions are experimental estimates, not professional property valuations.
- Model performance may vary for properties not represented in the training data.

## 🔮 Future Improvements

- Improve dataset quality and feature engineering.
- Explore additional regression algorithms.
- Add more property-related features.
- Improve prediction accuracy and generalization.
- Enhance the user interface.

## 👩‍💻 Author

**KarnaBindhu**

GitHub: [KarnaBindhu](https://github.com/KarnaBindhu)

---

⭐ If you find this project interesting, consider giving the repository a star!
