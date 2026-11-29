# 🛍️ Customer Segmentation with RFM, PCA & K-Means

Which customers are your best ones, which are slipping away, and which are already gone? This project answers that by letting an unsupervised machine learning model group over 5,800 real customers based on how they actually shop.

I built this during my Data Science internship at **Progree**, working with a dataset of more than one million real online retail transactions.

---

## 📦 The Data

**[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)** from the UCI Machine Learning Repository: every transaction of a UK-based online gift shop between December 2009 and December 2011.

| Stage | Rows | Customers |
|---|---|---|
| Raw data | 1,067,371 | n/a |
| After cleaning | 779,425 | 5,878 |

The raw file is too large for GitHub, so it isn't included here. Download it from the link above and place it in this folder.

## 🔍 Approach

1. **Cleaning:** removed guest checkouts (no customer ID), cancelled orders, negative or zero quantities and prices, and duplicates.
2. **RFM features:** turned millions of purchase lines into one row per customer:
   - **Recency:** days since their last purchase
   - **Frequency:** number of separate orders
   - **Monetary:** total money spent
3. **Preprocessing:** applied a log transform (spending is heavily skewed) and standardized all features.
4. **PCA:** reduced the data to 2 components that keep **95.1%** of the information (PC1 76.4%, PC2 18.7%).
5. **Elbow Method:** tested 1 to 10 clusters, and checked each with a silhouette score.
6. **K-Means:** fitted the final model with **4 clusters** and visualized the segments.

## 📈 Results

| Segment | Customers | Last purchase | Avg. orders | Avg. spend | What to do |
|---|---|---|---|---|---|
| 🏆 **Champions** | 1,190 (20%) | 27 days ago | 19.3 | £10,783 | Reward with loyalty perks and early access |
| 🌱 **Recent / Promising** | 1,228 (21%) | 28 days ago | 3.1 | £829 | Nudge toward a second and third purchase |
| ⚠️ **At-Risk** | 1,459 (25%) | 224 days ago | 5.2 | £1,965 | Win-back emails and offers before they leave |
| 💤 **Lost / Dormant** | 2,001 (34%) | 394 days ago | 1.4 | £329 | One low-cost reactivation attempt |

### Charts

![Elbow curve and silhouette score](elbow_curve.png)
![Customer segments](customer_segments.png)
![Segment profiles](segment_profiles.png)

## 💡 Key Takeaways

- **One in five customers drives the business.** Champions buy often, buy recently, and spend far more than anyone else.
- **The At-Risk group is the biggest opportunity.** These customers have a real purchase history but have gone quiet, so winning them back is cheaper than finding new ones.
- **A third of customers are effectively gone.** They bought once or twice long ago.
- **Why 4 clusters?** Two clusters scored highest on silhouette (0.464) but only split customers into "good" and "bad". Four clusters (0.406) is the next-best peak and gives groups a business can act on.

> **Note:** the shop has many wholesale buyers, so a handful of customers spend enormous amounts (the largest spent about £581,000). This pulls up the average spend of the Champions group.

## 🚀 How to Run

```bash
pip install pandas numpy scikit-learn matplotlib openpyxl
python customer_segmentation.py
```

Place the Online Retail II file (`.csv` or `.xlsx`) in the same folder first. The script finds it automatically. You can change the number of clusters with `N_CLUSTERS` at the top of the script.

## 📁 What's Inside

```
task3_customer_segmentation/
├── customer_segmentation.py   # full pipeline
├── customer_segments.csv      # every customer with their RFM values and segment
├── segment_summary.csv        # average RFM values per segment
├── elbow_curve.png
├── customer_segments.png
├── segment_profiles.png
└── README.md
```

## 🧰 Tech Stack

Python · pandas · NumPy · scikit-learn · Matplotlib

## 📚 Data Credit

Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D (CC BY 4.0)