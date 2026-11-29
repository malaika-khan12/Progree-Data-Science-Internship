# 📚 Web Scraping & Data Extraction Pipeline

A Python pipeline that automatically collects book listings from a public website, cleans the messy raw text, and saves everything as a tidy dataset.

I built this during my Data Science internship at **Progree** to practice the full data collection workflow: fetching pages, extracting the right fields, cleaning the data, and storing it so it's ready for analysis.

---

## ✨ What It Does

Every run of the script:

1. **Visits all 50 listing pages** of [Books to Scrape](https://books.toscrape.com), a website made for scraping practice.
2. **Extracts** the title, price, star rating, stock status, and link for each book.
3. **Cleans** the data by removing stray whitespace, turning prices like `£51.77` into real numbers, and converting star ratings like "Three" into `3`.
4. **Saves** all **1,000 records** to a CSV file and a SQLite database.

## 📊 Sample of the Output

| title | price_gbp | rating | availability |
|---|---|---|---|
| A Light in the Attic | 51.77 | 3 | In stock |
| Tipping the Velvet | 53.74 | 1 | In stock |
| Soumission | 50.10 | 1 | In stock |

## 🚀 Getting Started

**1. Clone the repository**
```bash
git clone https://github.com/malaika-khan12/Progree-Data-Science-Internship.git
cd Progree-Data-Science-Internship/task2_web_scraping
```

**2. Install the requirements** (Python 3.8 or newer)
```bash
pip install requests beautifulsoup4
```

**3. Run the script**
```bash
python scraper_pipeline.py
```

It takes about a minute. When it finishes, you'll find `books.csv` and `books.db` in the same folder.

## 📁 What's Inside

```
task2_web_scraping/
├── scraper_pipeline.py   # the scraping and cleaning script
├── books.csv             # final dataset (CSV)
├── books.db              # final dataset (SQLite)
└── README.md
```

## 🛠️ Design Choices

- **Polite scraping:** the script pauses for one second between requests so it doesn't overload the server.
- **Fault tolerant:** if a page fails to load, it's skipped and reported, and the rest of the run continues.
- **No duplicates:** running the script again updates the database instead of adding repeated rows.

## 🧰 Tech Stack

Python · Requests · BeautifulSoup · SQLite · CSV

---

Feel free to open an issue or reach out if you have suggestions. 😊