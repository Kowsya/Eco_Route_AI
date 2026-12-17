# EcoRoute AI – Cost-Aware Smart Home Energy Prediction

**An intelligent model-routing system for cloud-based smart home energy prediction.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Google%20Cloud%20Run-success)](https://ecoroute-ai-483188859649.asia-south1.run.app/)
[![Python](https://img.shields.io/badge/Python-3.x-blue)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-Enabled-blue)](https://www.docker.com/)

## 1. Live Application

**Try EcoRoute AI:**  
https://ecoroute-ai-483188859649.asia-south1.run.app/

The application is deployed using **Google Cloud Run** in the `asia-south1` region.

## 2. Project Overview

EcoRoute AI is a cloud-based smart home energy prediction project that explores cost-aware intelligent model routing.

The system uses machine learning to predict household energy consumption and selects between two prediction models:

- Decision Tree Regressor
- Random Forest Regressor

Instead of using a single model for every prediction, the project explores a routing mechanism that considers prediction performance and computational cost.

The main objective is to balance prediction accuracy, response time and cloud resource usage.

## 3. Problem Statement

Smart homes generate energy-consumption data that can be used to understand electricity usage and improve energy management.

However, deploying machine learning models in cloud environments introduces challenges such as:

- Prediction accuracy
- Computational resource consumption
- Response latency
- Cloud deployment costs
- Model performance monitoring

EcoRoute AI explores an intelligent model-selection approach to address these challenges.

## 4. Main Objectives

1. Develop machine learning models for household energy prediction.
2. Compare Decision Tree and Random Forest performance.
3. Implement cost-aware model routing.
4. Deploy the prediction application in a cloud environment.
5. Monitor prediction performance and system behaviour.
6. Explore the trade-off between accuracy, latency and computational cost.

## 5. Dataset

The project is based on the UCI Appliances Energy Prediction dataset.

The dataset contains household appliance energy-consumption measurements alongside environmental and sensor-related features.

It is used to train and evaluate the machine learning models.

## 6. System Architecture

The project is organised into the following major components:

| Component | Purpose |
|---|---|
| Frontend | User interface for interacting with the application |
| API | Handles application and prediction requests |
| Source code | Model training, prediction and routing logic |
| Models | Stores trained machine learning models |
| Data | Dataset and related data files |
| Monitoring | Performance and operational monitoring |
| Results | Evaluation outputs |
| Tests | Project testing |

### Model Routing

The application explores intelligent selection between:

**Decision Tree:** A relatively lightweight prediction model.

**Random Forest:** An ensemble model that combines multiple decision trees.

The routing mechanism is designed to consider the trade-off between prediction quality and computational requirements.

## 7. Technologies Used

- Python
- Machine Learning
- Decision Tree Regressor
- Random Forest Regressor
- HTML
- Docker
- Google Cloud Run
- Cloud-based deployment
- Model performance monitoring

## 8. Repository Structure

```text
Eco_Route_AI/
│
├── .github/
│   └── workflows/
│
├── api/
│
├── data/
│
├── frontend/
│
├── models/
│
├── monitoring/
│
├── results/
│
├── src/
│
├── tests/
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── GUIDE.md
├── README.md
├── requirements-api.txt
└── requirements.txt
```

Refer to `GUIDE.md` for the detailed project setup, commands and screenshot checklist.

## 9. Run Locally

Clone the repository:

```bash
git clone https://github.com/Kowsya/Eco_Route_AI.git
cd Eco_Route_AI
```

Create and activate a virtual environment on Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Train the models using the project training script:

```bash
python -m src.train_models
```

Follow `GUIDE.md` for the remaining application startup and API instructions.

## 10. Docker

The repository includes a Dockerfile and `.dockerignore` for containerisation.

Build the Docker image:

```bash
docker build -t ecoroute-ai .
```

Run the container:

```bash
docker run -p 8080:8080 ecoroute-ai
```

The container port and environment variables should match the configuration in the Dockerfile and application.

## 11. Evaluation and Monitoring

The project considers the following evaluation dimensions:

- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- Prediction latency
- Cloud computational cost
- Model performance
- Monitoring and potential data drift

These metrics help evaluate the balance between prediction quality and deployment efficiency.

## 12. Cloud Deployment

EcoRoute AI is deployed on **Google Cloud Run**.

**Live Application:**  
https://ecoroute-ai-483188859649.asia-south1.run.app/

Cloud Run provides a managed environment for hosting the application without requiring manual server management.


## Project Links

- **GitHub:** https://github.com/Kowsya/Eco_Route_AI
- **Live Application:** https://ecoroute-ai-483188859649.asia-south1.run.app/

## Conclusion

EcoRoute AI demonstrates how machine learning and cloud deployment can be combined to build a cost-aware smart home energy prediction application.

By exploring intelligent routing between Decision Tree and Random Forest models, the project focuses on balancing prediction performance with cloud computational requirements.

The project provides practical experience in machine learning, model selection, application development, Docker and cloud deployment.
