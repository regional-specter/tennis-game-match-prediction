"""Download raw data files from pinned versions into data/raw/."""

import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

MCP_COMMIT = "4d704ceefc1348940b5daaab15d8c424ee21d984"
ATP_REVISION = "8ac86f7c62889b5d5c4cfec4c6403edcb8c5d993"

MCP_URL = f"https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/{MCP_COMMIT}"
ATP_URL = (
    f"https://huggingface.co/datasets/Aneeshers/tennis-sackmann-archive/resolve/{ATP_REVISION}/atp"
)

MCP_FILES = [
    "charting-m-matches.csv",
    "charting-m-points-to-2009.csv",
    "charting-m-points-2010s.csv",
    "charting-m-points-2020s.csv",
    "data_dictionary.txt",
]
ATP_FILES = [f"atp_matches_{year}.csv" for year in range(1968, 2027)]


def download(url: str, dest: Path) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with urlopen(url, timeout=60) as response, open(tmp, "wb") as f:
        shutil.copyfileobj(response, f)
    tmp.rename(dest)
    print(f"downloaded {dest.name}")


def main() -> None:
    jobs = [(f"{MCP_URL}/{name}", RAW / "mcp" / name) for name in MCP_FILES]
    jobs += [(f"{ATP_URL}/{name}", RAW / "atp" / name) for name in ATP_FILES]

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(download, url, dest) for url, dest in jobs]
    for future in futures:
        future.result()


if __name__ == "__main__":
    main()
