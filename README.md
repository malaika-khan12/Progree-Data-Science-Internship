# 📊 Data Science Internship Projects at Progree

A collection of hands-on data science projects from my remote internship at **Progree**. Each one covers a different stage of the data science workflow: collecting data, finding patterns, forecasting the future, and explaining what a model has learned.

All projects are written in **Python** and use real-world data.

---

## 🗂️ Projects

| Project | What it does | Tools |
|---|---|---|
| [**Web Scraping Pipeline**](task2_web_scraping) | Automatically collects 1,000 book listings from a website, cleans the raw text, and saves it to CSV and a SQLite database | requests, BeautifulSoup, SQLite |
| [**Customer Segmentation**](task3_customer_segmentation) | Groups 5,878 real customers into 4 behavior-based segments using RFM analysis, PCA and K-Means | pandas, scikit-learn, Matplotlib |
| [**Time-Series Forecasting**](task4_time_series_forecasting) | Forecasts temperature with SARIMA and explains the drivers behind predictions with SHAP | statsmodels, XGBoost, SHAP |

## ✨ Highlights

- **Scraped and cleaned 1,000 records** into a structured dataset, with error handling and polite request delays.
- **Processed over 1 million retail transactions** down to 5,878 customers, then found four distinct segments: Champions, Recent/Promising, At-Risk and Lost. PCA kept 95.1% of the information in just two components.
- **Built a forecasting pipeline** with proper stationarity testing, a held-out validation year, and 95% confidence intervals, then used SHAP to explain the model with exact feature importance weights.

## 📁 Repository Structure

```
Progree-Data-Science-Internship/
├── task2_web_scraping/
├── task3_customer_segmentation/
├── task4_time_series_forecasting/
└── README.md
```

Each folder has its own README with the full approach, results, and instructions to run it.

## 🚀 Getting Started

```bash
git clone https://github.com/malaika-khan12/Progree-Data-Science-Internship.git
cd Progree-Data-Science-Internship
```

Then open any project folder and follow the steps in its README. Each project lists the exact libraries it needs.

> **Note on datasets:** the two large datasets (Online Retail II and Jena Climate) are not stored in this repository because of their size. Each project's README links to where you can download them for free.

## 🧰 Skills Demonstrated

Web scraping · Data cleaning · Feature engineering · Unsupervised learning · Dimensionality reduction · Clustering · Time-series analysis · Forecasting · Model interpretability · Data visualization

## 🛠️ Tech Stack

Python · pandas · NumPy · scikit-learn · statsmodels · XGBoost · SHAP · BeautifulSoup · SQLite · Matplotlib

---

Built by [malaika-khan12](https://github.com/malaika-khan12), BSCS student specializing in Data Science.