"""Educational Payments Gateway synthetic dataset generator (Parquet)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_tuition_gateway_dataset(
    output_path: Path | None = None,
    n_accounts: int = 450,
    n_events: int = 16000,
    seed: int = 2027,
) -> pd.DataFrame:
    """Generate realistic educational tuition transfer events with imbalanced fraud patterns."""
    rng = np.random.default_rng(seed)
    base_epoch = 1798761600.0  # 2027-01-01T00:00:00Z
    span_sec = 30.0 * 86400.0

    countries = ["IN", "US", "GB", "CA", "SG", "AE"]
    accounts = []
    for i in range(n_accounts):
        home = str(rng.choice(countries, p=[0.45, 0.25, 0.10, 0.08, 0.06, 0.06]))
        accounts.append(
            {
                "account_id": f"ACC_{i:04d}",
                "home_country": home,
                "primary_device": f"DEV_{i:04d}_A",
                "primary_ip": f"10.{(i // 256) % 250}.{i % 250}.10",
                "typical_tuition": float(rng.lognormal(mean=6.8, sigma=0.55)),
            }
        )

    rows = []
    tx_counter = 0
    # 1. Legitimate tuition / installment / fee traffic (~96.5% of accounts/events)
    while len(rows) < int(n_events * 0.94):
        acct = accounts[int(rng.integers(0, n_accounts))]
        ts = float(base_epoch + rng.uniform(0, span_sec))
        is_cross = rng.random() < 0.05
        country = acct["home_country"] if not is_cross else str(rng.choice(countries))
        dev = (
            acct["primary_device"]
            if rng.random() < 0.94
            else f"DEV_{acct['account_id']}_{int(rng.integers(1, 3))}"
        )
        ip = (
            acct["primary_ip"]
            if rng.random() < 0.90
            else f"172.16.{int(rng.integers(1, 200))}.{int(rng.integers(2, 240))}"
        )
        amt = float(np.clip(acct["typical_tuition"] * rng.uniform(0.45, 1.55), 25.0, 25000.0))
        rows.append(
            {
                "tx_id": f"TX_{tx_counter:07d}",
                "account_id": acct["account_id"],
                "timestamp_epoch": round(ts, 3),
                "amount_usd": round(amt, 2),
                "device_id": dev,
                "ip_address": ip,
                "country": country,
                "home_country": acct["home_country"],
                "is_fraud": 0,
            }
        )
        tx_counter += 1

    # 2. Fraud bursts: card-testing velocity spikes + account takeover transfers
    n_bursts = 120
    for b in range(n_bursts):
        acct = accounts[int(rng.integers(0, n_accounts))]
        burst_start = float(base_epoch + rng.uniform(3600.0, span_sec - 3600.0))
        atk_type = b % 2
        evil_dev = f"DEV_ATK_{b:04d}"
        evil_ip = f"198.51.{b % 250}.{int(rng.integers(10, 250))}"
        foreign = str(rng.choice([c for c in countries if c != acct["home_country"]]))

        if atk_type == 0:
            # Rapid card-testing + escalation within 4 minutes
            k_tx = int(rng.integers(3, 6))
            for k in range(k_tx):
                ts = burst_start + k * float(rng.uniform(12.0, 55.0))
                amt = 12.0 * (2.8**k) + float(rng.uniform(5.0, 30.0))
                if k >= 2:
                    amt = float(rng.uniform(1800.0, 7500.0))
                rows.append(
                    {
                        "tx_id": f"TX_{tx_counter:07d}",
                        "account_id": acct["account_id"],
                        "timestamp_epoch": round(ts, 3),
                        "amount_usd": round(amt, 2),
                        "device_id": evil_dev,
                        "ip_address": evil_ip,
                        "country": foreign,
                        "home_country": acct["home_country"],
                        "is_fraud": 1 if k >= 1 else 0,
                    }
                )
                tx_counter += 1
        else:
            # Account takeover: sudden new device + cross-border + high tuition transfer
            for k in range(2):
                ts = burst_start + k * float(rng.uniform(25.0, 120.0))
                amt = float(rng.uniform(3200.0, 14500.0))
                rows.append(
                    {
                        "tx_id": f"TX_{tx_counter:07d}",
                        "account_id": acct["account_id"],
                        "timestamp_epoch": round(ts, 3),
                        "amount_usd": round(amt, 2),
                        "device_id": f"{evil_dev}_{k}",
                        "ip_address": f"203.0.{b % 200}.{k + 5}",
                        "country": foreign,
                        "home_country": acct["home_country"],
                        "is_fraud": 1,
                    }
                )
                tx_counter += 1

    df = pd.DataFrame(rows).sort_values(["timestamp_epoch", "tx_id"]).reset_index(drop=True)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
    return df
