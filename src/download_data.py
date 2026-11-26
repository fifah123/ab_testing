from pathlib import Path
import urllib.request
import pandas as pd

# Resolves to ab_testing/ regardless of where the script is executed from
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

URLS = {
    "ab_data.csv": "https://raw.githubusercontent.com/ozlerhakan/ab-test/master/ab_data.csv",
    "countries.csv": "https://raw.githubusercontent.com/ozlerhakan/ab-test/master/countries.csv",
}


def download_datasets() -> None:
    for filename, url in URLS.items():
        dest = RAW_DIR / filename
        print(f"Downloading {filename} to {dest}...")
        urllib.request.urlretrieve(url, dest)
        df = pd.read_csv(dest)
        print(f"Verified {dest}: {df.shape[0]:,} rows x {df.shape[1]} cols")


if __name__ == "__main__":
    download_datasets()