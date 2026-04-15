"""
selenium_scraper.py
Usage:
    python scraper.py <url1> [url2 url3 ...]

Examples:
    python scraper.py https://example.com
    python scraper.py https://example.com https://wikipedia.org
"""

import sys
import time
from dataclasses import dataclass, field
from typing import List

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, WebDriverException


@dataclass
class PageResult:
    url: str
    title: str = ""
    text_content: str = ""
    links: List[str] = field(default_factory=list)
    error: str = ""


def build_driver() -> webdriver.Chrome:
    """Configure and return a headless Chrome driver."""
    options = Options()
    options.add_argument("--headless")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-gpu")
    options.add_argument("--window-size=1920,1080")
    options.add_argument(
        "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
    # If chromedriver is not on PATH, specify: Service("/path/to/chromedriver")
    return webdriver.Chrome(options=options)


def scrape_url(driver: webdriver.Chrome, url: str, timeout: int = 15) -> PageResult:
    """Navigate to a URL and extract its content."""
    result = PageResult(url=url)
    try:
        driver.get(url)

        # Wait until <body> is present
        WebDriverWait(driver, timeout).until(
            EC.presence_of_element_located((By.TAG_NAME, "body"))
        )

        # Optional: extra wait for JS-heavy pages
        time.sleep(1.5)

        result.title = driver.title

        # Extract visible text from <body>
        body = driver.find_element(By.TAG_NAME, "body")
        result.text_content = body.text.strip()

        # Collect all href links
        anchors = driver.find_elements(By.TAG_NAME, "a")
        result.links = [
            a.get_attribute("href")
            for a in anchors
            if a.get_attribute("href")
        ]

    except TimeoutException:
        result.error = f"Timed out waiting for page to load ({timeout}s)"
    except WebDriverException as e:
        result.error = str(e)

    return result


def display_result(result: PageResult) -> None:
    """Pretty-print a single PageResult."""
    sep = "=" * 70
    print(f"\n{sep}")
    print(f"  URL   : {result.url}")

    if result.error:
        print(f"  ERROR : {result.error}")
        print(sep)
        return

    print(f"  Title : {result.title}")
    print(f"  Links : {len(result.links)} found")
    print(sep)

    # Show first 2 000 characters of body text to keep output manageable
    preview = result.text_content[:2000]
    if len(result.text_content) > 2000:
        preview += "\n\n... [truncated] ..."
    print("\n--- Page Content ---\n")
    print(preview)

    if result.links:
        print("\n--- Links (first 10) ---")
        for link in result.links[:10]:
            print(f"  {link}")

    print()


def pass_urls(urls: List[str]) -> List[PageResult]:
    if not urls:
        return []

    # Validate basic URL format
    validated = []
    for url in urls:
        if not url.startswith(("http://", "https://")):
            print(f"[WARN] Skipping invalid URL: {url}")
        else:
            validated.append(url)

    if not validated:
        return []

    driver = build_driver()
    results = []
    try:
        for url in validated:
            result = scrape_url(driver, url)
            results.append(result)          # ← collect the dataclass objects
    finally:
        driver.quit()

    return results                          # ← return the list, not a string





