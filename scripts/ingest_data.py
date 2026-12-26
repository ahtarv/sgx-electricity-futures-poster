"""Download and cache EMC USEP, SGX Electricity Futures (EF/EE), and Macro Gas/Oil/FX data."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import io
import subprocess
import time
import zipfile

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    )
}


def _get_with_retry(
    session: requests.Session | None,
    url: str,
    params: dict | None = None,
    timeout: int = 30,
    retries: int = 5,
    extra_headers: dict | None = None,
) -> requests.Response:
    hdrs = {**HEADERS, **(extra_headers or {})}
    last_exc = None
    for attempt in range(retries):
        try:
            if session is None:
                r = requests.get(url, params=params, headers=hdrs, timeout=timeout)
            else:
                r = session.get(url, params=params, headers=hdrs, timeout=timeout)
            r.raise_for_status()
            return r
        except Exception as exc:
            last_exc = exc
            time.sleep(1.0 * (attempt + 1))
    raise last_exc


def download_emc_usep(start_year: int = 2018, end_year: int = 2024) -> pd.DataFrame:
    out_path = DATA_DIR / "emc_usep_halfhourly.csv"
    if out_path.exists() and out_path.stat().st_size > 100_000:
        print(f"[EMC] Using cached {out_path}")
        return pd.read_csv(out_path, parse_dates=["date"])

    s = requests.Session()
    _get_with_retry(
        s,
        "https://www.nems.emcsg.com/nems-prices",
        timeout=20,
        retries=3,
        extra_headers={"Referer": "https://www.nems.emcsg.com/nems-prices"},
    )

    frames = []
    for yr in range(start_year, end_year + 1):
        print(f"[EMC] Downloading USEP {yr} ...")
        r = _get_with_retry(
            s,
            "https://www.nems.emcsg.com/api/sitecore/DataSync/DataDownload",
            params={"value": "1", "fromDate": f"{yr}-01-01", "toDate": f"{yr}-12-31", "tpcValue": "1"},
            timeout=45,
            retries=4,
            extra_headers={"Referer": "https://www.nems.emcsg.com/nems-prices"},
        )
        df_y = pd.read_csv(io.StringIO(r.text), na_values=["-", ""])
        frames.append(df_y)
        print(f"      {yr}: {len(df_y)} rows")

    df = pd.concat(frames, ignore_index=True)
    df.rename(
        columns={
            "DATE": "date",
            "PERIOD": "period",
            "USEP ($/MWh)": "usep_sgd_mwh",
            "DEMAND (MW)": "demand_mw",
            "SOLAR(MW)": "solar_mw",
            "LCP ($/MWh)": "lcp_sgd_mwh",
            "RUSEP ($/MWh)": "rusep_sgd_mwh",
            "MAP ($/MWh)": "map_sgd_mwh",
            "MAPT ($/MWh)": "mapt_sgd_mwh",
        },
        inplace=True,
    )
    df["date"] = pd.to_datetime(df["date"], format="%d-%b-%Y")
    for col in ["period", "usep_sgd_mwh", "demand_mw", "solar_mw"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "period", "usep_sgd_mwh"]).sort_values(["date", "period"])
    df.to_csv(out_path, index=False)
    print(f"[EMC] Saved {len(df)} total half-hourly rows to {out_path}")
    return df


def _fetch_sgx_key(key: int, session: requests.Session) -> list[dict]:
    url = f"https://links.sgx.com/1.0.0/derivatives-daily/{key}/FUTURE.zip"
    for attempt in range(4):
        try:
            r = session.get(url, headers=HEADERS, timeout=20)
            if r.status_code != 200 or r.content[:2] != b"PK":
                return []
            with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                name = zf.namelist()[0]
                txt = zf.read(name).decode("utf-8", errors="ignore")
            rows = []
            lines = txt.splitlines()
            if not lines:
                return []
            is_csv = "," in lines[0]
            for line in lines[1:] if is_csv else lines:
                parts = [p.strip() for p in (line.split(",") if is_csv else line.split("\t"))]
                if len(parts) < 11:
                    continue
                com = parts[1] if len(parts) > 1 else ""
                if com not in ("EF", "EE"):
                    continue
                rows.append(
                    {
                        "sgx_key": key,
                        "date": parts[0],
                        "com": com,
                        "com_mm": parts[2],
                        "com_yy": parts[3],
                        "open": parts[4],
                        "high": parts[5],
                        "low": parts[6],
                        "close": parts[7],
                        "settle": parts[8],
                        "volume": parts[9],
                        "open_interest": parts[10],
                        "series": parts[11] if len(parts) > 11 else f"{com}{parts[2]}{parts[3]}",
                    }
                )
            return rows
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return []


def download_sgx_electricity(start_key: int = 5300, end_key: int = 7160) -> pd.DataFrame:
    out_path = DATA_DIR / "sgx_electricity_futures.csv"
    if out_path.exists() and out_path.stat().st_size > 100_000:
        print(f"[SGX] Using cached {out_path}")
        return pd.read_csv(out_path, parse_dates=["date"])

    print(f"[SGX] Scanning keys {start_key}..{end_key} for EF/EE futures ...")
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
    session.mount("https://", adapter)

    all_rows = []
    keys = list(range(start_key, end_key + 1))
    done = 0
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = {pool.submit(_fetch_sgx_key, k, session): k for k in keys}
        for fut in as_completed(futures):
            res = fut.result()
            if res:
                all_rows.extend(res)
            done += 1
            if done % 300 == 0:
                print(f"      progress: {done}/{len(keys)} keys, {len(all_rows)} EF/EE rows")

    df = pd.DataFrame(all_rows)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
    for col in ["com_mm", "com_yy", "open", "high", "low", "close", "settle", "volume", "open_interest"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "settle"]).sort_values(["date", "com", "com_yy", "com_mm"])
    df.to_csv(out_path, index=False)
    print(
        f"[SGX] Saved {len(df)} rows ({df['date'].min().date()} to {df['date'].max().date()}) to {out_path}"
    )
    return df


def _fetch_fred_csv(url: str) -> str:
    try:
        r = _get_with_retry(None, url, timeout=25, retries=2, extra_headers={"Connection": "close"})
        return r.text
    except Exception:
        res = subprocess.run(["curl.exe", "-sS", "-L", "--max-time", "30", url], capture_output=True, text=True, check=True)
        return res.stdout


def download_fred_and_yahoo() -> pd.DataFrame:
    out_path = DATA_DIR / "macro_benchmarks.csv"
    if out_path.exists() and out_path.stat().st_size > 5_000:
        print(f"[MACRO] Using cached {out_path}")
        return pd.read_csv(out_path, parse_dates=["date"])

    merged = None

    # 1. FRED spot series (Henry Hub, Brent, USD/SGD, IMF EU Gas monthly)
    for sid in ["DHHNGSP", "DCOILBRENTEU", "DEXSIUS", "PNGASEUUSDM"]:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        print(f"[FRED] Downloading {sid} ...")
        try:
            csv_txt = _fetch_fred_csv(url)
            df_s = pd.read_csv(io.StringIO(csv_txt), na_values=".")
            df_s.rename(columns={"observation_date": "date"}, inplace=True)
            df_s["date"] = pd.to_datetime(df_s["date"])
            df_s[sid] = pd.to_numeric(df_s[sid], errors="coerce")
            df_s = df_s[(df_s["date"] >= "2017-12-01") & (df_s["date"] <= "2025-01-15")]
            merged = df_s if merged is None else pd.merge(merged, df_s, on="date", how="outer")
            print(f"       {sid}: {df_s[sid].notna().sum()} valid obs")
        except Exception as exc:
            print(f"       WARN: FRED {sid} failed ({exc})")

    # 2. Yahoo Finance daily futures (TTF=F European Gas, NG=F Henry Hub Fut, BZ=F Brent Fut, SGD=X FX)
    yf_map = {"TTF=F": "YF_TTF_EUR_MWH", "NG=F": "YF_NG_USD", "BZ=F": "YF_BRENT_USD", "SGD=X": "YF_USDSGD"}
    for sym, col_name in yf_map.items():
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1=1512086400&period2=1736899200&interval=1d"
        print(f"[YAHOO] Downloading {sym} ({col_name}) ...")
        try:
            r = _get_with_retry(None, url, timeout=20, retries=3, extra_headers={"Connection": "close"})
            payload = r.json()["chart"]["result"][0]
            ts = payload["timestamp"]
            closes = payload["indicators"]["quote"][0]["close"]
            df_y = pd.DataFrame({
                "date": pd.to_datetime(ts, unit="s").tz_localize(None).normalize(),
                col_name: pd.to_numeric(closes, errors="coerce"),
            }).dropna().drop_duplicates("date")
            merged = df_y if merged is None else pd.merge(merged, df_y, on="date", how="outer")
            print(f"       {sym}: {len(df_y)} valid obs")
        except Exception as exc:
            print(f"       WARN: Yahoo {sym} failed ({exc})")

    merged = merged.sort_values("date").reset_index(drop=True)
    merged.to_csv(out_path, index=False)
    print(f"[MACRO] Saved {len(merged)} rows to {out_path}")
    return merged


if __name__ == "__main__":
    download_emc_usep(2018, 2024)
    download_sgx_electricity(5300, 7160)
    download_fred_and_yahoo()
