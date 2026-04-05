# Model Performance Monitoring Dashboard

Portfolio-ready Python project for tracking model performance, detecting drift, and visualising rolling metrics over time.

## Features
- Tracks accuracy, precision, recall, and F1 across evaluation runs
- Rolling-window monitoring for trend analysis
- Simple drift checks for feature distributions and target performance
- Reusable OOP metric framework
- Interactive dashboard built with Streamlit

## Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run dashboard
```bash
streamlit run dashboard.py
```

## Generate sample monitored runs
```bash
python generate_sample_data.py
```
