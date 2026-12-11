# ThermoSense – Heatstroke Detection and Monitoring System

ThermoSense is a Python-based heatstroke detection and monitoring system designed to monitor environmental conditions, analyze sensor data, and identify potential heat-related health risks using a machine learning model.

The system consists of a Fog Node for processing and monitoring data and a Streamlit Dashboard for real-time visualization.

## Features

- **Heatstroke Risk Detection:** Uses a trained machine learning model to predict potential heat-related risks.
- **Fog Computing:** Processes incoming sensor data through a local fog node.
- **Live Monitoring:** Monitors environmental data and system activity.
- **Interactive Dashboard:** Displays monitoring information through a Streamlit web interface.
- **Data Logging:** Stores monitoring records in CSV files.
- **Automated Startup:** Launches the fog node and dashboard using a single Windows batch script.

## Project Structure

```text
ThermoSense/
│
├── dashboard.py
├── fog_node.py
├── heat_model.joblib
├── model_meta.json
├── control.json
│
├── training_data.csv
├── live.csv
├── log.csv
│
├── train_bootstrap.py
├── train_with_curves.py
│
├── requirements.txt
├── setup.bat
├── run.bat
│
├── output/
│
└── venv/                 # Local virtual environment (not uploaded)
```

## Technologies Used

- Python
- Machine Learning
- Streamlit
- Fog Computing
- Pandas
- CSV-based data logging

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/AasthaTayde/ThermoSense.git
```

### 2. Navigate to the Project Directory

```bash
cd ThermoSense
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## Running the Application

### Option 1: Automated Startup (Windows)

Run the `run.bat` file:

```bash
run.bat
```

The script automatically:

1. Navigates to the project directory.
2. Activates the Python virtual environment.
3. Starts the Fog Node in a separate terminal.
4. Waits for 3 seconds.
5. Launches the Streamlit Dashboard in another terminal.

### Option 2: Manual Startup

**Terminal 1 – Start the Fog Node**

```bash
python fog_node.py
```

**Terminal 2 – Start the Dashboard**

```bash
streamlit run dashboard.py
```

The Streamlit dashboard will generally be accessible at:

```text
http://localhost:8501
```

## Machine Learning Model

The project uses a pre-trained machine learning model stored in:

```text
heat_model.joblib
```

Training scripts are also included:

- `train_bootstrap.py`
- `train_with_curves.py`

The training dataset is stored in `training_data.csv`.

## Data Storage

The system uses CSV files for storing and managing monitoring data:

| File | Purpose |
|---|---|
| `training_data.csv` | Machine learning training dataset |
| `live.csv` | Live monitoring data |
| `log.csv` | Monitoring logs |
| `control.json` | System configuration |

## Requirements

- Python 3.9 or later (depending on dependency compatibility)
- Windows OS for the provided batch scripts
- pip package manager
- Required Python libraries listed in `requirements.txt`

## Future Enhancements

- Integration with IoT-based temperature and humidity sensors.
- Real-time alerts for high-risk conditions.
- Cloud-based monitoring and remote access.
- Improved machine learning prediction accuracy.
- Mobile-friendly monitoring interface.

## Author

**Aastha Tayde**

GitHub: https://github.com/AasthaTayde

## License

This project is available for educational and research purposes. Add an appropriate open-source license if you intend to permit reuse and redistribution.
