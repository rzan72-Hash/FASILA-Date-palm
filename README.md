# FASILA

A project to classify date palm cultivars, such as Ajwa, Safawi, and Rothanah, from frond images using machine learning and deep learning.

Fasila (فسيلة, "offshoot") is a graduation project at Taibah University, College of Computer Science and Engineering, Department of Artificial Intelligence and Data Science (Data Science and Analytics program).

## The problem

Young offshoots of different date palm cultivars look alike, so a farmer or buyer usually cannot tell which cultivar was planted until the palm bears fruit, which can take several years. Fasila aims to identify the cultivar of a young offshoot early, from an image of its frond.

## What the project does

- Builds a new labeled image dataset of fronds of young offshoots of three Madinah cultivars: Ajwa, Safawi, and Rothanah.
- Extracts measurable morphological features from the frond images and trains traditional machine learning baselines (Decision Tree, Random Forest, and SVM).
- Trains a hybrid CNN–Transformer model, based on a model pre-trained on ImageNet, to classify the cultivar directly from the image.
- Compares the models using accuracy, precision, recall, F1-score, and the confusion matrix, with explanations of predictions (Grad-CAM and SHAP).
- Provides a simple interface where a user uploads a frond image and receives the predicted cultivar with a confidence score, together with a dashboard of model performance.

## Data

- Images are collected by the team from three farms in Madinah, with the written permission of the farm owners.
- Cultivar labels come from the farm owner, are verified by an agricultural expert, and are checked by two independent experts. Their agreement is measured with Fleiss' kappa.
- Location metadata is removed from the images, and farm names are kept confidential.
- A pilot sample of 17 offshoots (6 Ajwa, 5 Safawi, 6 Rothanah; 68 images) has been collected and analyzed to estimate the sample size needed per cultivar.
- Dataset license: CC BY-NC 4.0.

## Repository structure

data/pilot_images/        # pilot sample images 
results/kappa_pilot.csv   # expert agreement results for the pilot sample
docs/survey_results.pdf   # results of the public awareness survey


## Project status

This repository supports the first stage of the graduation project (GP1): problem analysis, methodology design, and a pilot study. Full data collection, model training, evaluation, and the interface are planned for the second stage (GP2), and this repository will be updated accordingly.

