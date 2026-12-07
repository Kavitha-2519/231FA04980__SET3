# Traffic Congestion Classification using MLOps

## Project Description
This project predicts traffic congestion levels using machine learning
and demonstrates an end-to-end MLOps workflow.

## Objective
To classify traffic conditions into:
- Low
- Moderate
- High

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- MLflow
- Prefect
- FastAPI
- Docker
- GitHub Actions

## Project Workflow
1. Dataset Loading
2. Exploratory Data Analysis
3. Data Preprocessing
4. Model Training
5. Model Evaluation
6. MLflow Experiment Tracking
7. Prefect Pipeline Orchestration
8. GitHub Actions CI
9. FastAPI Model Deployment
10. Docker Containerization

## Machine Learning Models
- Logistic Regression
- Random Forest

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1 Score

## Repository Structure
```text
231FA04980_set3/
|-- .github/workflows/
|   |-- ci.yml
|-- tests/
|   |-- test_pipeline.py
|-- results/
|-- requirements.txt
|-- README.md
|-- main.py
|-- Dockerfile
```

## How to Run Tests
```bash
pip install -r requirements.txt
pytest -v
```

## Author
Kavitha Mathi
