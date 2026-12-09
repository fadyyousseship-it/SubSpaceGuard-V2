import argparse
import sys
from pathlib import Path

import pandas as pd


EXPECTED_COLUMNS = [
    "StartTime", "Dur", "Proto", "SrcAddr", "Sport", "Dir", "DstAddr",
    "Dport", "State", "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes", "Label",
]

INFECTED_HOSTS = [
    "147.32.84.165", "147.32.84.191", "147.32.84.192", "147.32.84.193",
    "147.32.84.204", "147.32.84.205", "147.32.84.206", "147.32.84.207",
    "147.32.84.208", "147.32.84.209",
]

NORMAL_HOSTS = [
    "147.32.84.170", "147.32.84.134", "147.32.84.164",
    "147.32.87.36", "147.32.80.9", "147.32.87.11",
]


def label_family(label):
    if pd.isna(label):
        return "<missing>"
    return str(label).strip()


def audit(path, capture_start, first_infection):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"NetFlow file not found: {path}")

    df = pd.read_csv(
        path,
        sep=",",
        skipinitialspace=True,
        dtype={"Sport": "string", "Dport": "string"},
    )

    print("columns:", list(df.columns))
    if list(df.columns) != EXPECTED_COLUMNS:
        print("WARNING: columns do not match the brief; actual header differs.")

    df["StartTime"] = pd.to_datetime(df["StartTime"], errors="coerce")
    if df["StartTime"].isna().any():
        print("WARNING:", int(df["StartTime"].isna().sum()), "StartTime values could not be parsed.")

    print("row count:", len(df))
    print("min StartTime:", df["StartTime"].min())
    print("max StartTime:", df["StartTime"].max())

    print("rows per label family:")
    for family, count in df["Label"].apply(label_family).value_counts().sort_index().items():
        print(f"  {family}: {count}")

    botnet = df[df["Label"].fillna("").str.contains("From-Botnet", regex=False)]
    if botnet.empty:
        print("time of first From-Botnet flow:", "<none>")
    else:
        print("time of first From-Botnet flow:", botnet["StartTime"].min())

    if capture_start:
        parsed_capture = pd.to_datetime(capture_start)
        print("capture start:", parsed_capture)
    if first_infection:
        parsed_infection = pd.to_datetime(first_infection)
        print("first infection:", parsed_infection)
        if not botnet.empty:
            first_botnet = botnet["StartTime"].min()
            print("first-botnet minus first-infection:", first_botnet - parsed_infection)

    print("flows per known host:")
    for host in INFECTED_HOSTS + NORMAL_HOSTS:
        src_count = int((df["SrcAddr"] == host).sum())
        dst_count = int((df["DstAddr"] == host).sum())
        kind = "infected" if host in INFECTED_HOSTS else "verified-normal"
        print(f"  {host} ({kind}): SrcAddr={src_count}, DstAddr={dst_count}")

    infected_present = [host for host in INFECTED_HOSTS if (df["SrcAddr"] == host).any() or (df["DstAddr"] == host).any()]
    print("infected hosts present:", len(infected_present), "/", len(INFECTED_HOSTS))
    for host in INFECTED_HOSTS:
        print(f"  {host}: {'present' if host in infected_present else 'MISSING'}")


def main():
    parser = argparse.ArgumentParser(description="Audit one CTU-13 .binetflow file")
    parser.add_argument("file", help="path to a .binetflow text file")
    parser.add_argument("--capture-start", default=None)
    parser.add_argument("--first-infection", default=None)
    args = parser.parse_args()

    audit(args.file, args.capture_start, args.first_infection)


if __name__ == "__main__":
    main()
