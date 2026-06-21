# Food Recognition and Calorie Estimation using Deep Learning

## Project Overview

This project is a Food Recognition and Calorie Estimation system built using TensorFlow and Convolutional Neural Networks (CNN). The model can identify food items from images and estimate their calorie content, helping users track dietary intake and make informed food choices.

## Features

* Recognizes food items from images
* Estimates calorie values for detected food
* Uses a deep learning CNN model for classification
* Supports multiple food categories
* Simple prediction using image input

## Dataset

Dataset used: **Food-101 (subset)**

Classes used:

* apple_pie
* hamburger
* ice_cream
* pizza
* sushi

Dataset structure:

food_dataset/
├── apple_pie/
├── hamburger/
├── ice_cream/
├── pizza/
└── sushi/

## Technologies Used

* Python
* TensorFlow / Keras
* NumPy
* OpenCV
* Matplotlib

## Project Structure

PRODIGY_ML_05/
├── food_dataset/
├── train_model.py
├── predict_food.py
├── calorie_db.py
├── requirements.txt
├── output.txt
├── README.md

## Installation

Install dependencies:

pip install -r requirements.txt

Or manually:

pip install tensorflow opencv-python numpy matplotlib

## How to Run

### Step 1: Train the model

Run:

python train_model.py

This will generate:

food_model.h5

### Step 2: Predict food

Run:

python predict_food.py

Enter image path:

Example:

food_dataset/pizza/1008104.jpg

Output example:

Food Item: pizza
Estimated Calories: 285 kcal

## Calorie Database

Calories are stored in:

calorie_db.py

Example:

* apple_pie → 296 kcal
* hamburger → 295 kcal
* ice_cream → 207 kcal
* pizza → 285 kcal
* sushi → 200 kcal

## Results

The model successfully classifies food images and estimates calorie content with good accuracy.

## Future Improvements

* Add all 101 food classes
* Improve accuracy with transfer learning
* Add real-time webcam prediction
* Build mobile/web application

## Author

Developed as part of Prodigy InfoTech Machine Learning Internship - Task 05
