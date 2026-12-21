# Hotel overbooking with a genetic algorithm (CM4607 Part A)

Decides how many bookings above capacity a 226-room city hotel should accept
for each of the next 14 nights.

* An ML model (random forest) predicts the chance that each booking the hotel
  holds will be lost (cancelled or no-show).
* A demand forecast predicts how many new bookings will still arrive.
* A Monte Carlo simulator plays out 200 possible futures for any policy.
* A genetic algorithm (binary GA, real-coded GA and NSGA-II, via pymoo)
  searches for the policy with the highest expected revenue while keeping the
  chance of walking a guest on any night at or below 5%.

## 1. Get the data

Download the dataset from either source (same 119,390 bookings) and put the
CSV file in the `data/` folder:

* GitHub (TidyTuesday): https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11
  -> file `hotels.csv`
  (direct link: https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv)
* Kaggle: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
  -> file `hotel_bookings.csv` (free Kaggle account needed)

The code accepts either file name.

Original source: Antonio, N., de Almeida, A. and Nunes, L. (2019) Hotel booking
demand datasets. *Data in Brief*, 22, pp. 41-49. doi:10.1016/j.dib.2018.11.126

## 2. Project structure

```
hotel_overbooking/
  data/                       <- put hotels.csv (or hotel_bookings.csv) here
  notebooks/
    01_data_preparation.ipynb   clean data, leakage, capacity, key findings
    02_cancellation_model.ipynb ML: snapshot model, 3 models compared, calibration
    03_demand_forecast.ipynb    demand forecasts compared
    04_ga_optimisation.ipynb    binary GA, real-coded GA, NSGA-II, baselines
  data_prep.py, cancel_model.py, demand_model.py   <- same logic as notebooks 01-03
  simulator.py                <- Monte Carlo simulator (the GA's fitness function)
  optimise.py                 <- the three GAs (pymoo) and baselines
  experiments.py              <- experiments E1-E7 for the report
  app.py                      <- Streamlit demo for the viva
  results/                    <- all tables and figures
```

## 3. Run in Google Colab (data in Google Drive)

1. Upload the whole `hotel_overbooking` folder to **My Drive** in Google Drive,
   with the CSV inside `hotel_overbooking/data/`.
2. In Drive, open a notebook from `hotel_overbooking/notebooks/` with Google Colab.
3. Run all cells. The first cell asks to connect your Google Drive: allow it.
   It expects the folder at `/content/drive/MyDrive/hotel_overbooking`; if you
   put it elsewhere, change `PROJECT_DIR` in that cell.
4. Run the notebooks in order: 01 (creates `data/city_hotel_clean.csv`), 02, 03, 04.
   Notebook 04 installs `pymoo` in Colab by itself.

The Streamlit demo (`app.py`) is meant for a local machine.

## 4. Run on a local machine

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

* Notebooks: open them from the `notebooks/` folder in Jupyter (`jupyter notebook`)
  or VS Code, and run them in order 01 -> 04.
* Scripts (same results):

| Step | Command | Time |
| --- | --- | --- |
| Data preparation | `python data_prep.py` | seconds |
| Cancellation model | `python cancel_model.py` | ~1 min |
| Demand forecast | `python demand_model.py` | seconds |
| Simulator checks | `python simulator.py` | ~20 s |
| One run of each GA | `python optimise.py` | ~30 s |
| All experiments E1-E7 | `python experiments.py` | 15-30 min |
| Quick experiments | `python experiments.py --quick` | ~6 min |
| Demo for the viva | `streamlit run app.py` | - |

The first run builds `data/snapshots.pkl` (a cached table) and compiles the
simulator with numba, so it takes a little longer.

## 5. Results

Everything is saved in `results/`:

| File | Used in the report for |
| --- | --- |
| `cancel_model_metrics.csv`, `fig_cancel_model.png`, `fig_feature_importance.png` | ML module: model comparison, ROC, reliability, feature importance |
| `demand_model_metrics.csv`, `fig_demand_forecast.png` | Demand module: forecast comparison |
| `uniform_tradeoff.csv`, `fig_uniform_tradeoff.png` | Why one allowance for all nights is not enough |
| `e1_tuning_*.csv` | Parameter tuning |
| `e2_final_fitness.csv`, `fig_e2_convergence.png` | Binary vs real-coded GA (30 runs) |
| `e3_baselines.csv`, `fig_e3_baselines.png` | GA vs baselines |
| `e4_*.csv`, `fig_e4_pareto.png` | NSGA-II Pareto front and hypervolume |
| `e5_backtest.csv` | Replay on real 2017 outcomes |
| `e6_sensitivity.csv` | Sensitivity to the assumptions |
| `e7_adaptive.csv`, `fig_e7_adaptive.png` | Daily re-planning (adaptive system) |
| `summary.txt` | All key numbers in one place |

## 6. Key settings (in `simulator.py`)

| Setting | Value |
| --- | --- |
| Capacity | 226 rooms (highest occupancy in the data) |
| Planning horizon | 14 nights |
| Allowance per night | 0-63 extra bookings (6-bit gene) |
| Walk cost | 2 x the nightly rate (plus the lost rate) |
| Walk-risk cap | 5% per night |
| Scenarios per evaluation | 200 (finalists re-checked on 1,000) |
| Demo decision date | 12 July 2017 (summer peak) |
