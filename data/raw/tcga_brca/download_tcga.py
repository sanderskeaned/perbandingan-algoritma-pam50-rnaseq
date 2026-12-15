"""
Download TCGA-BRCA STAR-Counts gene expression files listed in manifest.csv
from the GDC Data Portal, into a chosen destination directory.

Usage:
    python download_tcga.py "D:\\path\\to\\destination"

Source: GDC API (https://api.gdc.cancer.gov), project TCGA-BRCA,
        data type "Gene Expression Quantification", workflow "STAR - Counts",
        sample type "Primary Tumor", access "open".
"""
import sys, os, csv, io, tarfile, requests, time

DATA_EP = "https://api.gdc.cancer.gov/data"
BATCH_SIZE = 100

def main():
    if len(sys.argv) != 2:
        print("Usage: python download_tcga.py <destination_dir>")
        sys.exit(1)
    dest = sys.argv[1]
    os.makedirs(dest, exist_ok=True)

    with open(os.path.join(os.path.dirname(__file__), "manifest.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ids = [r["file_id"] for r in rows]
    print(f"{len(ids)} files to fetch, destination: {dest}")

    done = 0
    for i in range(0, len(ids), BATCH_SIZE):
        batch = ids[i:i + BATCH_SIZE]
        for attempt in range(3):
            try:
                resp = requests.post(
                    DATA_EP,
                    json={"ids": batch},
                    headers={"Content-Type": "application/json"},
                    timeout=300,
                )
                resp.raise_for_status()
                break
            except Exception as e:
                print(f"  batch {i}-{i+len(batch)} attempt {attempt+1} failed: {e}")
                time.sleep(5)
        else:
            print(f"  batch {i}-{i+len(batch)} FAILED after 3 attempts, skipping")
            continue

        with tarfile.open(fileobj=io.BytesIO(resp.content)) as tf:
            tf.extractall(dest)

        done += len(batch)
        print(f"  {done}/{len(ids)} files downloaded", flush=True)

    # verify
    got = 0
    for uuid_dir in os.listdir(dest):
        p = os.path.join(dest, uuid_dir)
        if os.path.isdir(p) and any(f.endswith(".tsv") for f in os.listdir(p)):
            got += 1
    print(f"Verification: {got}/{len(ids)} sample folders with a .tsv file present in {dest}")

if __name__ == "__main__":
    main()
