# Classroom Air-Quality Forecasting

Time-series analysis of indoor air-quality sensor data and machine-learning models that forecast classroom CO2 and particulate matter (PM1, PM2.5, PM10), using room occupancy as an input.

Indoor air quality matters for comfort and concentration in classrooms, and CO2 is a key indicator. The working hypothesis is that CO2 concentration rises with the number of people in a room, so sensor readings can be linked to occupancy. This project explores sensor data from classrooms (CO2, particulate matter PM1, PM2.5 and PM10, temperature, humidity), and compares three forecasting models.

Note on scope: the models in this repository forecast the CO2 and particulate-matter series. The number of people in the room (`persons_in_classroom`) is used as an input regressor; it is not itself the forecast target.

## Features

- Data cleaning: removal of infinite, missing and duplicate values.
- Exploratory analysis: box plots, time-series plots and a correlation matrix.
- Chronological train/test split (the last 30% of rows is the test set).
- Three forecasting models, each trained for four targets (`Particules 1`, `Particules 2.5`, `Particules 10`, `CO2`):
  - Prophet
  - LSTM (Keras, one LSTM layer of 50 units, 20 epochs)
  - Random Forest (100 trees, 10 lag features)
- Error metrics per model and target: MSE, RMSE, MAE, standard deviation and mean.

## Tech stack

- Python 3.8.10 (`.python-version`)
- pandas, NumPy, scikit-learn
- TensorFlow / Keras
- Prophet
- Matplotlib, seaborn

## Project layout

```
main.py        Entry point: loads and cleans the data, plots it, compares the models
functions.py   Cleaning, plotting, split and the Prophet, LSTM and Random Forest code
utils.py       Constants: split ratio, model settings, targets and regressors
models/        Saved LSTM models (.h5), one per target
imgs/          Plots used in this README
```

## Data

The dataset is not included in this repository. `main.py` reads `dataset_210.csv` from the working directory. The code expects at least these columns:

- `Time` (timestamp), `ClassId` and `classroom` (both dropped on load)
- `Particules 1`, `Particules 2.5`, `Particules 10`, `CO2`
- `Humidity`, `Temperature`
- `door_closed_on_arrival`, `windows_closed_on_arrival`, `opened_windows_end_of_class`, `ac_on_during_class`, `persons_in_classroom`

The original analysis used data from the AirMon project, covering May 2023 to February 2024.

## Setup and usage

There is no requirements file. Install the dependencies listed above, for example:

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install pandas numpy scikit-learn matplotlib seaborn tensorflow prophet
```

Place `dataset_210.csv` in the repository root and run:

```bash
python main.py
```

The script shows several plots (close each window to continue), trains and evaluates the models, prints the comparison table and writes the LSTM models to `models/`.

## Results

The table below is taken from the original analysis of the AirMon data and has not been re-run for this README. The LSTM had the lowest error for every target.

| Model         | Target         |      RMSE |       MAE |
|---------------|----------------|----------:|----------:|
| Prophet       | Particules 1   |   8.39508 |   6.54201 |
| LSTM          | Particules 1   |   1.50411 |   0.96214 |
| Random Forest | Particules 1   |   1.88050 |   1.08570 |
| Prophet       | Particules 2.5 |  13.19434 |  10.42809 |
| LSTM          | Particules 2.5 |   2.60665 |   1.71237 |
| Random Forest | Particules 2.5 |   3.42477 |   1.97846 |
| Prophet       | Particules 10  |  15.76815 |  12.05699 |
| LSTM          | Particules 10  |   3.85217 |   2.51360 |
| Random Forest | Particules 10  |   5.57959 |   3.04187 |
| Prophet       | CO2            | 985.63354 | 521.13377 |
| LSTM          | CO2            |  83.07943 |  40.09228 |
| Random Forest | CO2            | 199.91034 |  75.75867 |

### Plots

| Time series of all variables | Correlation matrix | Regressors |
|:---:|:---:|:---:|
| ![Time series](<imgs/Actual data.png>) | ![Correlation matrix](<imgs/Correlation Matrix.png>) | ![Regressors](<imgs/Regressors.png>) |

| CO2 distribution | PM1 distribution | PM2.5 distribution | PM10 distribution |
|:---:|:---:|:---:|:---:|
| ![CO2](<imgs/Distribuition of CO2.png>) | ![PM1](<imgs/Distribuition of Particules 1.png>) | ![PM2.5](<imgs/Distribuition of Particules 2.5.png>) | ![PM10](<imgs/Distribuition of Particules 10.png>) |

Forecasts against the actual values:

| Target | LSTM | Prophet | Random Forest |
|:---|:---:|:---:|:---:|
| CO2 | ![LSTM CO2](<imgs/LSTM CO2.png>) | ![Prophet CO2](<imgs/Prophet CO2.png>) | ![Random Forest CO2](<imgs/Random Forest CO2.png>) |
| PM1 | ![LSTM PM1](<imgs/LSTM Particules 1.png>) | ![Prophet PM1](<imgs/Prophet Particules 1.png>) | ![Random Forest PM1](<imgs/Random Forest Particules 1.png>) |
| PM2.5 | ![LSTM PM2.5](<imgs/LSTM Particules 2.5.png>) | ![Prophet PM2.5](<imgs/Prophet Particules 2.5.png>) | ![Random Forest PM2.5](<imgs/Random Forest Particules 2.5.png>) |
| PM10 | ![LSTM PM10](<imgs/LSTM Particules 10.png>) | ![Prophet PM10](<imgs/Prophet Particules 10.png>) | ![Random Forest PM10](<imgs/Random Forest Particules 10.png>) |

## Limitations and future work

- The results come from a single dataset and may not generalise to other rooms or conditions.
- Only a few sensor types are used; more sensors, contextual data (timetables, room type) and hyperparameter tuning could improve the models.
- Hybrid or transformer-based models are a possible next step.

## Authors

- Gil Silva
- Nuno Moutinho
