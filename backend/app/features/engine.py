"""Zero-Skew Sliding-Window Feature Engine (Offline Parquet + Online Redis ZSET).

Mathematically guarantees bit-identical point-in-time window calculations across:
  1) Offline historical Parquet batch extraction (strictly t_prev < t_event)
  2) Online Redis Sorted-Set (ZSET) live feature store
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import fakeredis
import numpy as np
import pandas as pd
import redis

FEATURE_NAMES: list[str] = [
    "amount_usd",
    "log_amount",
    "tx_count_5m",
    "tx_sum_5m",
    "tx_count_15m",
    "tx_sum_15m",
    "tx_count_1h",
    "tx_sum_1h",
    "tx_count_24h",
    "tx_sum_24h",
    "distinct_devices_1h",
    "distinct_ips_24h",
    "sec_since_last_tx",
    "amount_to_1h_mean_ratio",
    "is_new_device_24h",
    "is_cross_border",
]

HUMAN_DRIVER_LABELS: dict[str, str] = {
    "amount_usd": "Transfer amount (USD)",
    "log_amount": "Log-scaled transfer size",
    "tx_count_5m": "5-min transaction velocity",
    "tx_sum_5m": "5-min cumulative spend",
    "tx_count_15m": "15-min transaction velocity",
    "tx_sum_15m": "15-min cumulative spend",
    "tx_count_1h": "1-hour transaction frequency",
    "tx_sum_1h": "1-hour cumulative volume",
    "tx_count_24h": "24-hour transaction count",
    "tx_sum_24h": "24-hour cumulative volume",
    "distinct_devices_1h": "Distinct devices in last 1 hr",
    "distinct_ips_24h": "Distinct IPs in last 24 hr",
    "sec_since_last_tx": "Time since previous transfer",
    "amount_to_1h_mean_ratio": "Amount vs 1-hr account average",
    "is_new_device_24h": "Unseen device in last 24 hr",
    "is_cross_border": "Cross-border payment origin",
}

WIN_5M = 300.0
WIN_15M = 900.0
WIN_1H = 3600.0
WIN_24H = 86400.0


@dataclass(frozen=True)
class PaymentEvent:
    tx_id: str
    account_id: str
    timestamp_epoch: float
    amount_usd: float
    device_id: str
    ip_address: str
    country: str
    home_country: str


def _compute_features_from_prior_events(
    event: PaymentEvent, prior: list[tuple[float, float, str, str]]
) -> np.ndarray:
    """Pure deterministic aggregator over strictly prior events (ts < event.timestamp_epoch).

    Each prior tuple is (timestamp_epoch, amount_usd, device_id, ip_address).
    """
    t = float(event.timestamp_epoch)
    amt = float(event.amount_usd)

    c_5m = 0
    s_5m = 0.0
    c_15m = 0
    s_15m = 0.0
    c_1h = 0
    s_1h = 0.0
    c_24h = 0
    s_24h = 0.0
    devices_1h = set()
    devices_24h = set()
    ips_24h = set()
    last_ts: float | None = None

    for ts, p_amt, dev, ip in prior:
        if ts >= t:
            # Strict point-in-time guard: never consume simultaneous or future events
            continue
        dt = t - ts
        if dt > WIN_24H:
            continue
        if last_ts is None or ts > last_ts:
            last_ts = ts

        c_24h += 1
        s_24h += p_amt
        devices_24h.add(dev)
        ips_24h.add(ip)

        if dt <= WIN_1H:
            c_1h += 1
            s_1h += p_amt
            devices_1h.add(dev)
        if dt <= WIN_15M:
            c_15m += 1
            s_15m += p_amt
        if dt <= WIN_5M:
            c_5m += 1
            s_5m += p_amt

    sec_since_last = float(min(WIN_24H, t - last_ts)) if last_ts is not None else WIN_24H
    mean_1h = (s_1h / c_1h) if c_1h > 0 else max(amt, 1.0)
    amt_ratio = float(amt / max(mean_1h, 1.0))
    is_new_dev = 0.0 if event.device_id in devices_24h else 1.0
    is_cross_border = 1.0 if event.country != event.home_country else 0.0

    return np.array(
        [
            amt,
            math.log1p(max(0.0, amt)),
            float(c_5m),
            float(s_5m),
            float(c_15m),
            float(s_15m),
            float(c_1h),
            float(s_1h),
            float(c_24h),
            float(s_24h),
            float(len(devices_1h)),
            float(len(ips_24h)),
            sec_since_last,
            amt_ratio,
            is_new_dev,
            is_cross_border,
        ],
        dtype=np.float64,
    )


def compute_offline_point_in_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute exact zero-leakage point-in-time sliding windows on historical Parquet data."""
    work = df.sort_values(["account_id", "timestamp_epoch", "tx_id"]).reset_index(drop=True)
    n = len(work)
    feat_matrix = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float64)

    # Group indices by account for O(N) sliding window maintenance
    for _, grp_idx in work.groupby("account_id", sort=False).groups.items():
        idxs = list(grp_idx)
        window_24h: deque[tuple[float, float, str, str]] = deque()
        same_ts_buffer: list[tuple[float, float, str, str]] = []
        current_ts: float | None = None

        for row_i in idxs:
            row = work.iloc[row_i]
            ts = float(row["timestamp_epoch"])
            if current_ts is None or ts > current_ts:
                for item in same_ts_buffer:
                    window_24h.append(item)
                same_ts_buffer.clear()
                current_ts = ts

            while window_24h and (ts - window_24h[0][0]) > WIN_24H:
                window_24h.popleft()

            ev = PaymentEvent(
                tx_id=str(row["tx_id"]),
                account_id=str(row["account_id"]),
                timestamp_epoch=ts,
                amount_usd=float(row["amount_usd"]),
                device_id=str(row["device_id"]),
                ip_address=str(row["ip_address"]),
                country=str(row["country"]),
                home_country=str(row["home_country"]),
            )
            feat_matrix[row_i] = _compute_features_from_prior_events(ev, list(window_24h))
            same_ts_buffer.append((ts, ev.amount_usd, ev.device_id, ev.ip_address))

    for i, col in enumerate(FEATURE_NAMES):
        work[col] = feat_matrix[:, i]
    return work


class OnlineRedisFeatureStore:
    """Redis Sorted-Set (ZSET) online velocity feature store with exact offline parity."""

    def __init__(self, redis_url: str = "memory://") -> None:
        if redis_url.startswith("memory://"):
            self.client: Any = fakeredis.FakeRedis(decode_responses=True)
        else:
            self.client = redis.Redis.from_url(redis_url, decode_responses=True)

    @staticmethod
    def _key(account_id: str) -> str:
        return f"rs:acct:zset:{account_id}"

    def ping(self) -> bool:
        try:
            return bool(self.client.ping())
        except Exception:
            return False

    def compute_and_record(self, event: PaymentEvent, record_event: bool = True) -> np.ndarray:
        """Fetch strictly prior 24h ZSET history, compute 16 features, then ZADD current."""
        key = self._key(event.account_id)
        t = float(event.timestamp_epoch)
        min_score = t - WIN_24H
        # Strict exclusive upper bound below t using math.nextafter
        max_strict_prior = math.nextafter(t, -math.inf)

        pipe = self.client.pipeline(transaction=True)
        pipe.zremrangebyscore(key, "-inf", math.nextafter(min_score, -math.inf))
        pipe.zrangebyscore(key, min_score, max_strict_prior, withscores=True)
        _, raw_members = pipe.execute()

        prior: list[tuple[float, float, str, str]] = []
        for member_str, score in raw_members:
            # Format: "{tx_id}|{amount}|{device_id}|{ip}"
            parts = str(member_str).split("|", 3)
            if len(parts) == 4:
                prior.append((float(score), float(parts[1]), parts[2], parts[3]))

        vec = _compute_features_from_prior_events(event, prior)

        if record_event:
            member = f"{event.tx_id}|{event.amount_usd}|{event.device_id}|{event.ip_address}"
            self.client.zadd(key, {member: t})
            self.client.expire(key, int(WIN_24H) + 3600)

        return vec

    def flush_all(self) -> None:
        self.client.flushdb()
