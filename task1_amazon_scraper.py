import requests
from bs4 import BeautifulSoup
import pandas as pd
from datetime import datetime
import time

headers = {
    "User-Agent": "Mozilla/5.0"
}

url = "https://www.amazon.in/s?k=laptops"

response = requests.get(url, headers=headers)
soup = BeautifulSoup(response.text, "html.parser")

products = []

items = soup.find_all("div", {"data-component-type": "s-search-result"})

for item in items:
    try:
        title = item.h2.text.strip()
    except:
        title = None

    try:
        price = item.find("span", "a-price-whole").text
    except:
        price = None

    try:
        rating = item.find("span", "a-icon-alt").text
    except:
        rating = None

    try:
        image = item.find("img")["src"]
    except:
        image = None

    ad_type = "Ad" if "AdHolder" in str(item) else "Organic"

    products.append({
        "Title": title,
        "Price": price,
        "Rating": rating,
        "Image_URL": image,
        "Result_Type": ad_type
    })

    time.sleep(1)

df = pd.DataFrame(products)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
file_name = f"amazon_laptops_{timestamp}.csv"
df.to_csv(file_name, index=False)

print("Scraping completed. File saved:", file_name)
