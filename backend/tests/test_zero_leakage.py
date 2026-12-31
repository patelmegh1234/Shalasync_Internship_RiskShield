"""Mathematical zero-leakage and online/offline Redis ZSET parity verification."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.features.engine import (
    FEATURE_NAMES,
    OnlineRedisFeatureStore,
    PaymentEvent,
    compute_offline_point_in_time_features,
)


def _sample_events_df() -> pd.DataFrame:
    base = 1798761600.0
    rows = [
        ("T1", "ACC_A", base + 0.0, 100.0, "DEV1", "1.1.1.1", "IN", "IN"),
        ("T2", "ACC_A", base + 120.0, 250.0, "DEV1", "1.1.1.1", "IN", "IN"),
        (
            "T3",
            "ACC_A",
            base + 120.0,
            400.0,
            "DEV2",
            "2.2.2.2",
            "US",
            "IN",
        ),  # simultaneous timestamp!
        ("T4", "ACC_A", base + 400.0, 950.0, "DEV2", "2.2.2.2", "US", "IN"),
        ("T5", "ACC_A", base + 4000.0, 1500.0, "DEV3", "3.3.3.3", "GB", "IN"),
        ("T6", "ACC_B", base + 50.0, 600.0, "DEV9", "9.9.9.9", "US", "US"),
        ("T7", "ACC_A", base + 95000.0, 300.0, "DEV1", "1.1.1.1", "IN", "IN"),  # > 24h later
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "tx_id",
            "account_id",
            "timestamp_epoch",
            "amount_usd",
            "device_id",
            "ip_address",
            "country",
            "home_country",
        ],
    )


def test_offline_vs_online_redis_zset_exact_parity():
    df = _sample_events_df()
    offline_df = compute_offline_point_in_time_features(df)

    store = OnlineRedisFeatureStore("memory://")
    store.flush_all()

    # Replay chronologically and handle simultaneous timestamps cleanly
    df_sorted = df.sort_values(["timestamp_epoch", "tx_id"]).reset_index(drop=True)

    # Group simultaneous timestamps so online store scores before recording simultaneous batch
    idx = 0
    online_vecs = {}
    while idx < len(df_sorted):
        ts = float(df_sorted.iloc[idx]["timestamp_epoch"])
        batch = []
        while idx < len(df_sorted) and float(df_sorted.iloc[idx]["timestamp_epoch"]) == ts:
            r = df_sorted.iloc[idx]
            batch.append(
                PaymentEvent(
                    tx_id=str(r["tx_id"]),
                    account_id=str(r["account_id"]),
                    timestamp_epoch=float(r["timestamp_epoch"]),
                    amount_usd=float(r["amount_usd"]),
                    device_id=str(r["device_id"]),
                    ip_address=str(r["ip_address"]),
                    country=str(r["country"]),
                    home_country=str(r["home_country"]),
                )
            )
            idx += 1

        # Score all events at timestamp ts strictly against < ts
        for ev in batch:
            online_vecs[ev.tx_id] = store.compute_and_record(ev, record_event=False)
        # Then record batch into ZSET
        for ev in batch:
            store.compute_and_record(ev, record_event=True)

    for _, row in offline_df.iterrows():
        off_vec = row[FEATURE_NAMES].to_numpy(dtype=np.float64)
        on_vec = online_vecs[str(row["tx_id"])]
        assert np.allclose(off_vec, on_vec, atol=1e-9), (
            f"Skew detected for {row['tx_id']}: offline={off_vec} vs online={on_vec}"
        )


def test_adversarial_future_row_mutation_zero_leakage():
    df_orig = _sample_events_df()
    df_mut = df_orig.copy()
    # Mutate future transaction T5 & T7 massively
    df_mut.loc[df_mut["tx_id"] == "T5", "amount_usd"] = 999999.0
    df_mut.loc[df_mut["tx_id"] == "T7", "amount_usd"] = 888888.0

    f_orig = compute_offline_point_in_time_features(df_orig)
    f_mut = compute_offline_point_in_time_features(df_mut)

    # Prior rows T1..T4 must be bit-for-bit identical
    for tid in ["T1", "T2", "T3", "T4"]:
        v1 = f_orig.loc[f_orig["tx_id"] == tid, FEATURE_NAMES].to_numpy()
        v2 = f_mut.loc[f_mut["tx_id"] == tid, FEATURE_NAMES].to_numpy()
        assert np.array_equal(v1, v2), f"Future leakage detected at {tid}!"
