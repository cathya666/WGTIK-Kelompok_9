<img width="307" height="306" alt="image" src="https://github.com/user-attachments/assets/64a45504-4e10-4f14-977c-3f5b0916ea6c" />

# StuntCheck — AI-Powered Stunting Detection

**StuntCheck** is an AI-powered application designed to help detect potential stunting in children based on their anthropometric measurements. By utilizing Machine Learning, StuntCheck analyzes children's growth data to identify potential stunting risks and provide an initial nutritional status prediction.

The project aims to support early stunting detection through accessible, data-driven technology.

## Project Overview

Stunting is a growth disorder in children caused by chronic malnutrition, particularly during the first 1,000 days of life. Early detection is essential to help identify children who may need further nutritional assessment and intervention.

StuntCheck uses Machine Learning to analyze several important factors, including age, height, weight, and gender, to predict whether a child is potentially stunted or has normal growth status.

## Key Features

- **Stunting Prediction** — Predicts potential stunting based on children's growth measurements.
- **Machine Learning Model** — Utilizes XGBoost and Scikit-learn for prediction.
- **Anthropometric Analysis** — Processes age, height, weight, and gender as input features.
- **Prediction Probability** — Displays the probability of predicted nutritional status.
- **Simple Web Interface** — Provides an accessible interface for entering children's data and viewing prediction results.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| XGBoost | Machine Learning model |
| Scikit-learn | Data preprocessing and model development |
| FastAPI | Backend API |
| Uvicorn | ASGI server |
| HTML | Frontend interface |

## Input Features

StuntCheck uses the following information:

- Age (months)
- Height (cm)
- Weight (kg)
- Gender

## How It Works

1. User enters the child's anthropometric data.
2. The application processes the input data.
3. The Machine Learning model analyzes the data.
4. The system generates a prediction of nutritional status.
5. The application displays the prediction result and probability.

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/StuntCheck.git
cd StuntCheck
```

### 2. Install Dependencies

```bash
pip install fastapi uvicorn pandas numpy scikit-learn xgboost
```

### 3. Run the Backend

```bash
uvicorn main:app --reload --port 8000
```

*Adjust `main` to match your actual backend Python filename.*

### 4. Run the Frontend

Open `stunting_app.html` using Live Server in VS Code or another local web server on port 5500.

## Project Objectives

- Support early identification of potential stunting.
- Utilize Machine Learning for children's growth data analysis.
- Provide accessible technology to support nutritional monitoring.
- Raise awareness of the importance of children's growth and development.

## Disclaimer

StuntCheck is an early screening and educational tool, not a medical diagnostic system. Prediction results should not replace professional assessments by healthcare workers. Further examination using appropriate WHO growth standards and consultation with healthcare professionals are necessary to determine a child's nutritional status.

---

**StuntCheck — Detect Early, Prevent Better.**
