"""
Task 2: Automated Web Scraping & Data Extraction Pipeline
Source : https://books.toscrape.com (public practice site for scraping)
Output : books.csv and books.db (SQLite)

Install : pip install requests beautifulsoup4
Run     : python scraper_pipeline.py
"""
import csv
import re
import sqlite3
import time
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

PAGE_URL = "https://books.toscrape.com/catalogue/page-{}.html"
HEADERS = {"User-Agent": "Mozilla/5.0 (internship data collection script)"}
MAX_PAGES = 50
DELAY_SECONDS = 1  # be polite to the server
RATING_MAP = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}


# ---------- CLEANING HELPERS ----------
def clean_text(text):
    """Collapse tabs/newlines/multiple spaces into single spaces."""
    return re.sub(r"\s+", " ", text).strip()


def parse_price(raw):
    """'£51.77' -> 51.77"""
    match = re.search(r"\d+(?:\.\d+)?", raw)
    return float(match.group()) if match else None


# ---------- EXTRACTION ----------
def scrape_page(page_number):
    url = PAGE_URL.format(page_number)
    response = requests.get(url, headers=HEADERS, timeout=15)
    if response.status_code == 404:
        return None  # no more pages
    response.raise_for_status()
    response.encoding = "utf-8"

    soup = BeautifulSoup(response.text, "html.parser")
    records = []
    for card in soup.select("article.product_pod"):
        link = card.h3.a
        rating_class = card.select_one("p.star-rating")["class"]
        rating_word = next((c for c in rating_class if c in RATING_MAP), None)

        records.append({
            "title": clean_text(link["title"]),
            "price_gbp": parse_price(card.select_one("p.price_color").get_text()),
            "rating": RATING_MAP.get(rating_word),
            "availability": clean_text(card.select_one("p.availability").get_text()),
            "url": urljoin(url, link["href"]),
        })
    return records


# ---------- STORAGE ----------
def save_csv(records, path="books.csv"):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def save_sqlite(records, path="books.db"):
    conn = sqlite3.connect(path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS books (
            url TEXT PRIMARY KEY,
            title TEXT,
            price_gbp REAL,
            rating INTEGER,
            availability TEXT
        )
    """)
    conn.executemany(
        "INSERT OR REPLACE INTO books (url, title, price_gbp, rating, availability) "
        "VALUES (:url, :title, :price_gbp, :rating, :availability)",
        records,
    )
    conn.commit()
    conn.close()


# ---------- PIPELINE ----------
def main():
    all_records = []
    for page in range(1, MAX_PAGES + 1):
        try:
            records = scrape_page(page)
        except requests.RequestException as err:
            print(f"Page {page} failed: {err}")
            continue
        if records is None:
            break
        all_records.extend(records)
        print(f"Page {page}: {len(records)} records (total {len(all_records)})")
        time.sleep(DELAY_SECONDS)

    if not all_records:
        print("No data collected.")
        return

    save_csv(all_records)
    save_sqlite(all_records)
    print(f"Done. Saved {len(all_records)} records to books.csv and books.db")


if __name__ == "__main__":
    main()