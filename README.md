# 🏠 Boston Housing Price Prediction

### Simple Linear Regression using Python

---

## 📌 Project Description

This project implements **Simple Linear Regression** to predict housing prices using the **Boston Housing dataset**.

The model predicts house prices based on a single feature:

* **RM** → Average number of rooms per dwelling
* **PRICE** → Median value of owner-occupied homes

This project demonstrates the complete machine learning workflow from data preprocessing to model evaluation and visualization.

---

## 🎯 Objectives

* Understand Simple Linear Regression
* Perform feature selection
* Apply feature scaling (Standardization)
* Split dataset into training and testing sets
* Train and evaluate a regression model
* Visualize regression results

---

## 🧠 Machine Learning Workflow

1. Load the Boston Housing dataset
2. Convert dataset into a Pandas DataFrame
3. Select `RM` as independent variable
4. Scale feature using `StandardScaler`
5. Split data (80% training, 20% testing)
6. Train `LinearRegression` model
7. Predict house prices
8. Evaluate using:

   * Mean Squared Error (MSE)
   * R² Score
9. Plot regression line using Matplotlib

---

## 📊 Model Evaluation Metrics

* **Mean Squared Error (MSE)** → Measures prediction error
* **R² Score** → Shows how well the model explains variance

A positive coefficient indicates that houses with more rooms generally have higher prices.

---

## 🛠 Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn
---

## 📦 Requirements

pandas
numpy
matplotlib
scikit-learn==1.1.3

---

## 📈 Output

* Model evaluation scores printed in terminal
* Scatter plot with regression line displayed

---

## 🎓 Learning Outcomes

✔ Practical understanding of Linear Regression
✔ Experience with feature scaling
✔ Model evaluation techniques
✔ Data visualization
✔ End-to-end ML pipeline implementation


