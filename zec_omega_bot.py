#!/usr/bin/env python3
"""
zec_kraken_bot.py — 💎 ZEC OMEGA v5.0 LIVE (Kraken Futures Real Execution Engine)
5-Warstwowa Architektura Maksymalizacji Zysku:
1. Rozszerzone Formacje Świecowe (Doji, 8-Bar Liquidity Sweep, Pinbar, Engulfing, Morning/Evening Star) + Dual-Channel (W=24 & W=48)
2. Hybrydowy Smart Entry ALO (Post-Only Limit Maker: Knot 30% vs Korpus 15% + Anti-Miss Maker Follow)
3. Aktywne Zarządzanie Pozycją (Profit-Lock +0.92% po wybiciu +1.02% -> Runner +1.45% + Intra-Trade Stress / 30h Scratch +0.12%)
4. Ensemble ML (RF + ExtraTrees + LogisticRegression na 16 cechach) + Chirurgiczny Tail-Risk Filter
5. Dynamiczne Skalowanie Dźwigni (Conviction Tiering: x5.0 / x6.5 / x9.0 / x10.5) przy podziale kapitału na 3 sloty (3 x 33.33%)
"""

import os
import sys
import time
import json
import argparse
from datetime import datetime, timezone
from pathlib import Path

import ccxt
import pandas as pd
import numpy as np
import requests
import joblib
import logging
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

try:
    from cross_exchange_guard import CrossExchangeGuard
    HAS_CROSS_GUARD = True
except ImportError:
    HAS_CROSS_GUARD = False

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

ENV_PATHS = [
    Path.home() / ".env",
    Path(__file__).resolve().parent / ".env",
    Path("/home/marcin/.env")
]
for ep in ENV_PATHS:
    if ep.exists():
        load_dotenv(ep)
        break

KRAKEN_KEY = os.getenv("KRAKEN_API_KEY", "")
KRAKEN_SECRET = os.getenv("KRAKEN_API_SECRET", "")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "") or os.getenv("TELEGRAM_TOKEN_SIGNAL", "")
CHAT_ID = os.getenv("CHAT_ID", "")

KRAKEN_SYMBOL = "ZEC/USD:USD"
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "zec_omega_v5_model.joblib"
CONFIG_FILE = BASE_DIR / "zec_omega_config.json"
STATE_FILE = BASE_DIR / "zec_omega_live_state.json"
REGISTRY_FILE = BASE_DIR / "multi_bot_live_registry.json"


# ==============================================================================
# WSKAŹNIKI TECHNICZNE, KANAŁY REGRESJI I SCORER HEURYSTYCZNY
# ==============================================================================
def calculate_rsi(series: pd.Series, period: int = 3) -> pd.Series:
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def calculate_mfi(df: pd.DataFrame, period: int = 6) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    raw_mf = tp * df["volume"].replace(0, 1.0)
    delta = tp.diff()
    pos_mf = raw_mf.where(delta > 0, 0.0)
    neg_mf = raw_mf.where(delta < 0, 0.0)
    pos_roll = pos_mf.rolling(period).sum()
    neg_roll = neg_mf.rolling(period).sum()
    mr = pos_roll / neg_roll.replace(0, np.nan)
    return (100.0 - (100.0 / (1.0 + mr))).ffill().fillna(50.0)


def calculate_keltner_bands(df: pd.DataFrame, window: int = 20, atr_win: int = 10, mult: float = 1.8):
    ema = df["close"].ewm(span=window, adjust=False).mean()
    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift()).abs()
    lc = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    atr = tr.rolling(atr_win).mean().bfill()
    return ema + mult * atr, ema - mult * atr, atr


def compute_channel_metrics(close_arr: np.ndarray, high_arr: np.ndarray, low_arr: np.ndarray, window: int = 24):
    if len(close_arr) < window:
        return 0.0, 0.0, 0.0, 0.0
    y = close_arr[-window:]
    x = np.arange(window, dtype=float)
    x_dev = x - x.mean()
    ss_xx = np.sum(x_dev ** 2)
    slope = np.sum(x_dev * (y - y.mean())) / ss_xx
    intercept = y.mean() - slope * x.mean()
    reg_line = slope * x + intercept
    residuals = y - reg_line
    std_err = np.std(residuals) + 1e-8
    curr_reg = reg_line[-1]

    ss_yy = np.sum((y - y.mean()) ** 2)
    covariance = np.sum((y - y.mean()) * x_dev)
    denom = ss_xx * ss_yy
    r_squared = (covariance ** 2) / denom if denom > 1e-12 else 0.0

    z_upper = max((high_arr[-1] - curr_reg) / std_err, (close_arr[-1] - curr_reg) / std_err)
    z_lower = max((curr_reg - low_arr[-1]) / std_err, (curr_reg - close_arr[-1]) / std_err)
    slope_pct = (slope * 10.0 / curr_reg) * 100.0
    return float(slope_pct), float(z_upper), float(z_lower), float(r_squared)


def heuristic_scorer(row: dict) -> float:
    score = 0.0
    r2 = float(row.get("r_squared", 0.0))
    if r2 >= 0.45:
        score += 20.0
    elif r2 >= 0.25:
        score += 14.0
    elif r2 >= 0.12:
        score += 8.0

    z_margin = float(row.get("z_margin", 0.0))
    score += min(20.0, max(0.0, z_margin * 25.0 + 10.0))

    atr_exp = float(row.get("atr_expansion", 1.0))
    if 0.70 <= atr_exp <= 1.25:
        score += 15.0
    elif atr_exp <= 1.45:
        score += 8.0

    vol_r = float(row.get("vol_ratio", 1.0))
    if vol_r >= 1.2:
        score += 15.0
    elif vol_r >= 0.75:
        score += 10.0
    else:
        score += 4.0

    wick_r = float(row.get("wick_ratio", 0.0))
    score += min(15.0, wick_r * 25.0)

    side = row.get("side", "LONG")
    s1h = float(row.get("slope1h", 0.0))
    if side == "LONG" and s1h >= 0.0:
        score += 15.0
    elif side == "SHORT" and s1h <= 0.0:
        score += 15.0
    else:
        score += 7.0

    return float(min(100.0, max(0.0, score)))


# ==============================================================================
# GŁÓWNA KLASA BOTA ZEC OMEGA v5.0 LIVE (KRAKEN FUTURES)
# ==============================================================================
class ZecOmegaKrakenBot:
    def __init__(self, dry_run: bool = False):
        self.dry_run = dry_run
        self.exchange = None
        self.model_bundle = None

        self._load_omega_model()
        self.state = self._load_state()

        self.cross_guard = None
        if HAS_CROSS_GUARD:
            try:
                self.cross_guard = CrossExchangeGuard(symbol="zecusdt", history_window_sec=180)
                self.cross_guard.start()
                self.log("🛡️ [INIT] Uruchomiono CrossExchangeGuard (Binance Futures Realtime Telemetry & Liquidation Radar)")
            except Exception as e:
                self.log(f"⚠️ [INIT] Błąd startu CrossExchangeGuard: {e}")

        if not self.dry_run:
            if not KRAKEN_KEY or not KRAKEN_SECRET:
                self.log("BŁĄD: Brak kluczy KRAKEN_API_KEY lub KRAKEN_API_SECRET w środowisku!")
            else:
                self.exchange = ccxt.krakenfutures({
                    "apiKey": KRAKEN_KEY,
                    "secret": KRAKEN_SECRET,
                    "enableRateLimit": True,
                    "options": {"defaultType": "future"}
                })

    def log(self, msg: str):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{ts}] {msg}", flush=True)

    def send_telegram(self, text: str, parse_mode: str = "HTML"):
        if not TELEGRAM_TOKEN or not CHAT_ID:
            return
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        payload = {"chat_id": CHAT_ID, "text": text, "parse_mode": parse_mode}
        try:
            resp = requests.post(url, json=payload, timeout=8)
            if resp.status_code != 200:
                # Fallback do zwykłego tekstu w razie błędu parsowania encji
                requests.post(url, json={"chat_id": CHAT_ID, "text": text}, timeout=8)
        except Exception as e:
            self.log(f"Błąd wysyłki Telegram: {e}")

    def _load_omega_model(self):
        if MODEL_PATH.exists():
            try:
                self.model_bundle = joblib.load(MODEL_PATH)
                self.log(
                    f"Wczytano model ML Ensemble: {self.model_bundle.get('model_name', 'ZEC_OMEGA_v5.0')} "
                    f"({len(self.model_bundle.get('features', []))} cech)"
                )
            except Exception as e:
                self.log(f"Błąd ładowania modelu ZEC OMEGA v5.0: {e}")
        else:
            self.log(f"OSTRZEŻENIE: Brak pliku modelu {MODEL_PATH}!")

    def _load_config(self) -> dict:
        if CONFIG_FILE.exists():
            try:
                with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        default_cfg = {
            "strategy": "ZEC_OMEGA_v5.5_VolumePersonality_SmartALO_ML_LIVE",
            "symbol": "ZEC/USD:USD",
            "initial_capital": 500.0,
            "max_positions": 3,
            "risk_pct": 0.3333,
            "lev_defensive": 5.0,
            "lev_base": 6.5,
            "lev_sniper": 9.0,
            "lev_ultra": 10.5,
            "lev_predator_boost": 1.5,
            "lev_predator_max": 12.0,
            "base_tp_pct": 0.0102,
            "runner_tp_pct": 0.0145,
            "profit_lock_pct": 0.0092,
            "predator_profit_lock_pct": 0.0094,
            "scratch_tp_pct": 0.0012,
            "sl_pct": 0.075,
            "time_scratch_bars": 120,
            "stress_mae_th": 0.042,
            "stress_min_bars": 12,
            "chan_window": 24,
            "z_long": 1.60,
            "z_short": 2.00,
            "min_slope15_long": -0.08,
            "min_slope1h_long": -0.15,
            "max_slope15_short": 0.15,
            "max_slope1h_short": 0.20,
            "rsi_long_th": 35.0,
            "mfi_long_th": 42.0,
            "rsi_short_th": 72.0,
            "mfi_short_th": 58.0,
            "min_ml_prob": 55.0,
            "min_omega_score": 54.0,
            "use_volume_personality": True
        }
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(default_cfg, f, indent=2)
        return default_cfg

    def _load_state(self) -> dict:
        if STATE_FILE.exists():
            try:
                with open(STATE_FILE, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        cfg = self._load_config()
        init_eq = float(cfg.get("initial_capital", 500.0))
        init_state = {
            "strategy": "ZEC_OMEGA_v5.0_LIVE",
            "initial_equity": init_eq,
            "equity": init_eq,
            "peak_equity": init_eq,
            "max_dd_pct": 0.0,
            "total_trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "long_count": 0,
            "long_wins": 0,
            "long_pnl": 0.0,
            "short_count": 0,
            "short_wins": 0,
            "short_pnl": 0.0,
            "positions": [],
            "history": [],
            "last_processed_candle": None,
            "started_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "halted": False,
            "halt_reason": ""
        }
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(init_state, f, indent=2)
        return init_state

    def _save_state(self):
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2)

    def fetch_ohlcv(self, timeframe: str = "15m", limit: int = 120) -> pd.DataFrame:
        if self.exchange:
            try:
                ohlcv = self.exchange.fetch_ohlcv(KRAKEN_SYMBOL, timeframe=timeframe, limit=limit)
                df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
                df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
                return df.sort_values("timestamp").reset_index(drop=True)
            except Exception as e:
                self.log(f"Błąd pobierania świec {timeframe}: {e}")
        return None

    def _detect_omega_patterns(self, df_closed: pd.DataFrame):
        cur = df_closed.iloc[-1]
        prev = df_closed.iloc[-2]
        prev2 = df_closed.iloc[-3]

        c_o, c_h, c_l, c_c = float(cur["open"]), float(cur["high"]), float(cur["low"]), float(cur["close"])
        p_o, p_h, p_l, p_c = float(prev["open"]), float(prev["high"]), float(prev["low"]), float(prev["close"])
        p2_o, p2_c = float(prev2["open"]), float(prev2["close"])

        rng = max(c_h - c_l, 1e-8)
        body = abs(c_c - c_o)
        prev_body = abs(p_c - p_o)
        body_ratio = body / rng
        lower_wick = (min(c_o, c_c) - c_l) / rng
        upper_wick = (c_h - max(c_o, c_c)) / rng

        # Rolling 8-bar low/high (przed obecną świecą)
        recent_8 = df_closed.iloc[-9:-1]
        low_8 = float(recent_8["low"].min()) if len(recent_8) > 0 else c_l
        high_8 = float(recent_8["high"].max()) if len(recent_8) > 0 else c_h

        # Bazowe formacje v4.0
        base_bull = (
            (lower_wick >= 0.38 and c_c >= (c_h + c_l) / 2.0)
            or (c_c > c_o and p_c < p_o and c_c >= p_o and c_o <= p_c * 1.001)
            or (c_l < p_l and c_c > c_o)
        )
        base_bear = (
            (upper_wick >= 0.38 and c_c <= (c_h + c_l) / 2.0)
            or (c_c < c_o and p_c > p_o and c_c <= p_o and c_o >= p_c * 0.999)
            or (c_h > p_h and c_c < c_o)
        )

        # Rozszerzone formacje OMEGA v5.0
        bull_doji = (lower_wick >= 0.52) and (body_ratio <= 0.26) and (c_c >= c_l + 0.62 * rng)
        bear_doji = (upper_wick >= 0.52) and (body_ratio <= 0.26) and (c_c <= c_h - 0.62 * rng)

        bull_pinbar = (lower_wick >= 0.42) and (c_c >= c_l + 0.58 * rng)
        bear_pinbar = (upper_wick >= 0.42) and (c_c <= c_h - 0.58 * rng)

        bull_sweep = (c_l < low_8) and (c_c > low_8) and (lower_wick >= 0.35)
        bear_sweep = (c_h > high_8) and (c_c < high_8) and (upper_wick >= 0.35)

        bull_engulf = (c_c > c_o) and (p_c < p_o) and (c_c >= p_o) and (body >= 0.85 * prev_body)
        bear_engulf = (c_c < c_o) and (p_c > p_o) and (c_c <= p_o) and (body >= 0.85 * prev_body)

        bull_star = (p2_c < p2_o) and (c_c > c_o) and (c_c >= (p2_o + p2_c) * 0.5) and (body_ratio >= 0.40)
        bear_star = (p2_c > p2_o) and (c_c < c_o) and (c_c <= (p2_o + p2_c) * 0.5) and (body_ratio >= 0.40)

        omega_bull = base_bull or bull_doji or bull_pinbar or bull_sweep or bull_engulf or bull_star
        omega_bear = base_bear or bear_doji or bear_pinbar or bear_sweep or bear_engulf or bear_star

        bull_q = (
            1.0
            + (1.2 if bull_doji else 0.0)
            + (1.1 if bull_sweep else 0.0)
            + (0.8 if bull_pinbar else 0.0)
            + (0.9 if bull_engulf else 0.0)
            + (0.7 if bull_star else 0.0)
        )
        bear_q = (
            1.0
            + (1.2 if bear_doji else 0.0)
            + (1.1 if bear_sweep else 0.0)
            + (0.8 if bear_pinbar else 0.0)
            + (0.9 if bear_engulf else 0.0)
            + (0.7 if bear_star else 0.0)
        )

        bull_names = []
        if bull_doji: bull_names.append("Dragonfly Doji")
        if bull_sweep: bull_names.append("Liquidity Sweep")
        if bull_pinbar: bull_names.append("Pinbar/Hammer")
        if bull_engulf: bull_names.append("Bull Engulfing")
        if bull_star: bull_names.append("Morning Star")
        if not bull_names and base_bull: bull_names.append("Bull Reversal")

        bear_names = []
        if bear_doji: bear_names.append("Gravestone Doji")
        if bear_sweep: bear_names.append("Liquidity Sweep")
        if bear_pinbar: bear_names.append("Shooting Star")
        if bear_engulf: bear_names.append("Bear Engulfing")
        if bear_star: bear_names.append("Evening Star")
        if not bear_names and base_bear: bear_names.append("Bear Reversal")

        return {
            "base_bull": base_bull,
            "base_bear": base_bear,
            "omega_bull": omega_bull,
            "omega_bear": omega_bear,
            "bull_q": bull_q,
            "bear_q": bear_q,
            "bull_name": "+".join(bull_names) if bull_names else "Omega Bull",
            "bear_name": "+".join(bear_names) if bear_names else "Omega Bear",
            "body_ratio": body_ratio,
            "lower_wick_ratio": lower_wick,
            "upper_wick_ratio": upper_wick
        }

    def evaluate_signals(self) -> dict:
        cfg = self._load_config()
        positions = self.state.get("positions", [])
        if len(positions) >= int(cfg.get("max_positions", 3)):
            return None

        df15 = self.fetch_ohlcv("15m", limit=320)
        df1h = self.fetch_ohlcv("1h", limit=220)
        if df15 is None or len(df15) < 60 or df1h is None or len(df1h) < 55:
            return None

        df15["rsi3"] = calculate_rsi(df15["close"], 3)
        df15["mfi6"] = calculate_mfi(df15, 6)
        kc_up, kc_low, atr10 = calculate_keltner_bands(df15, window=20, atr_win=10, mult=1.8)
        df15["kc_upper"] = kc_up
        df15["kc_lower"] = kc_low

        atr_sma20 = atr10.rolling(20).mean().bfill()
        df15["atr_expansion"] = (atr10 / atr_sma20.replace(0, np.nan)).fillna(1.0)

        vol_sma20 = df15["volume"].rolling(20).mean().replace(0, np.nan).bfill()
        df15["vol_ratio"] = (df15["volume"] / vol_sma20).fillna(1.0)

        # --- OSOBOWOŚĆ WOLUMENOWA (WOLUMENY KUPNA/SPRZEDAŻY + VWAP) ---
        h15_v = df15["high"].values
        l15_v = df15["low"].values
        c15_v = df15["close"].values
        o15_v = df15["open"].values
        v15_v = df15["volume"].values
        vr15_v = df15["vol_ratio"].values

        bar_rng15 = np.maximum(h15_v - l15_v, 1e-8)
        buy_share15 = np.clip((c15_v - l15_v) / bar_rng15, 0.0, 1.0)
        sell_share15 = 1.0 - buy_share15
        buy_vol15 = v15_v * buy_share15
        sell_vol15 = v15_v * sell_share15

        s_buy15 = pd.Series(buy_vol15)
        s_sell15 = pd.Series(sell_vol15)
        s_vol15 = pd.Series(v15_v)

        df15["buy_sell_ratio_1h"] = (
            s_buy15.rolling(4, min_periods=1).sum().values
            / np.maximum(s_sell15.rolling(4, min_periods=1).sum().values, 1e-8)
        )
        df15["buy_sell_ratio_4h"] = (
            s_buy15.rolling(16, min_periods=1).sum().values
            / np.maximum(s_sell15.rolling(16, min_periods=1).sum().values, 1e-8)
        )

        lower_wick_sh = (np.minimum(o15_v, c15_v) - l15_v) / bar_rng15
        upper_wick_sh = (h15_v - np.maximum(o15_v, c15_v)) / bar_rng15
        df15["bull_absorption"] = lower_wick_sh * vr15_v * buy_share15
        df15["bear_absorption"] = upper_wick_sh * vr15_v * sell_share15

        tp_px15 = (h15_v + l15_v + c15_v) / 3.0
        pv_24h = pd.Series(tp_px15 * v15_v).rolling(96, min_periods=16).sum().values
        vv_24h = s_vol15.rolling(96, min_periods=16).sum().values
        vwap_24h = pv_24h / np.maximum(vv_24h, 1e-8)
        df15["dist_vwap_24h_pct"] = (c15_v - vwap_24h) / np.maximum(vwap_24h, 1e-8) * 100.0

        df_closed = df15.iloc[:-1].copy()
        cur_bar = df_closed.iloc[-1]
        prev_bar = df_closed.iloc[-2]

        candle_id = str(cur_bar["datetime"])[:19]
        if self.state.get("last_processed_candle") == candle_id:
            return None

        c_arr = df_closed["close"].values
        h_arr = df_closed["high"].values
        l_arr = df_closed["low"].values

        slope15, zu24, zl24, r2_24 = compute_channel_metrics(c_arr, h_arr, l_arr, window=24)
        _, zu48, zl48, r2_48 = compute_channel_metrics(c_arr, h_arr, l_arr, window=48)

        df1h_closed = df1h.iloc[:-1].copy()
        c1h_arr = df1h_closed["close"].values
        h1h_arr = df1h_closed["high"].values
        l1h_arr = df1h_closed["low"].values
        slope1h, _, _, _ = compute_channel_metrics(c1h_arr, h1h_arr, l1h_arr, window=24)
        ema50_1h = float(df1h_closed["close"].ewm(span=50, adjust=False).mean().iloc[-1])
        ema200_1h = float(df1h_closed["close"].ewm(span=200, adjust=False).mean().iloc[-1])
        rsi14_1h = float(calculate_rsi(df1h_closed["close"], 14).iloc[-1])

        c_open = float(cur_bar["open"])
        c_high = float(cur_bar["high"])
        c_low = float(cur_bar["low"])
        c_close = float(cur_bar["close"])
        rsi3 = float(cur_bar["rsi3"])
        mfi6 = float(cur_bar["mfi6"])
        mfi_prev = float(prev_bar["mfi6"])
        atr_exp = float(cur_bar["atr_expansion"])
        vol_rat = float(cur_bar["vol_ratio"])
        kcl = float(cur_bar["kc_lower"])
        kch = float(cur_bar["kc_upper"])

        dist_ema50 = (c_close - ema50_1h) / max(ema50_1h, 1e-8) * 100.0
        dist_ema200 = (c_close - ema200_1h) / max(ema200_1h, 1e-8) * 100.0

        pats = self._detect_omega_patterns(df_closed)

        in_lower_channel = (zl24 >= 1.60) or (c_low <= kcl and zl24 >= 1.30)
        slope_ok_l = (slope15 >= -0.08) and (slope1h >= -0.15)
        osc_oversold = (rsi3 <= 35.0) and (mfi6 <= 42.0 or mfi6 > mfi_prev)

        is_long_base = in_lower_channel and slope_ok_l and osc_oversold and pats["base_bull"]
        is_long_ext = (
            in_lower_channel and slope_ok_l and osc_oversold and pats["omega_bull"]
            and (zl24 >= 1.68) and (r2_24 >= 0.28) and (vol_rat >= 0.80)
        )

        in_upper_channel = (zu24 >= 2.00) or (c_high >= kch and zu24 >= 1.70)
        slope_ok_s = (slope15 <= 0.15) and (slope1h <= 0.20)
        osc_overbought = (rsi3 >= 72.0) and (mfi6 >= 58.0 or mfi6 < mfi_prev)
        ema_ok_s = (c_close <= ema200_1h * 1.015)

        is_short_base = in_upper_channel and slope_ok_s and osc_overbought and ema_ok_s and pats["base_bear"]
        is_short_ext = (
            in_upper_channel and slope_ok_s and osc_overbought and ema_ok_s and pats["omega_bear"]
            and (zu24 >= 2.08) and (r2_24 >= 0.28) and (vol_rat >= 0.80)
        )

        side = None
        if is_long_base or is_long_ext:
            side = "LONG"
        elif is_short_base or is_short_ext:
            side = "SHORT"

        self.state["last_processed_candle"] = candle_id
        self._save_state()

        if side is None:
            return None

        # Blokada otwierania przeciwstawnych pozycji naraz
        if any(p["side"] != side for p in positions):
            self.log(f"Pomijam sygnał {side} — otwarta pozycja w przeciwnym kierunku.")
            return None

        z_val = zl24 if side == "LONG" else zu24
        z_48_val = zl48 if side == "LONG" else zu48
        z_thresh = 1.60 if side == "LONG" else 2.00
        z_margin = z_val - z_thresh
        wick_val = pats["lower_wick_ratio"] if side == "LONG" else pats["upper_wick_ratio"]
        pat_q_val = pats["bull_q"] if side == "LONG" else pats["bear_q"]
        pat_name = pats["bull_name"] if side == "LONG" else pats["bear_name"]

        is_sniper = (
            ((rsi14_1h < 45.0) or (slope1h >= 0.05 and c_close >= ema50_1h))
            if side == "LONG"
            else ((slope1h <= -0.05) and (c_close <= ema50_1h))
        )

        is_tail_anomaly = (
            (side == "LONG" and dist_ema50 > 10.0 and vol_rat < 0.85)
            or (side == "SHORT" and dist_ema50 < -6.0 and r2_24 < 0.75)
            or (atr_exp > 1.45 and vol_rat < 0.75)
        )

        if is_tail_anomaly:
            self.log(f"🛑 [TAIL-GUARD] Odrzucono anomalię skrajnego ryzyka ({side}, dist_ema50={dist_ema50:.2f}%, vol={vol_rat:.2f}).")
            return None

        heur_conf = heuristic_scorer({
            "side": side,
            "z_score": z_val,
            "r_squared": r2_24,
            "atr_expansion": atr_exp,
            "vol_ratio": vol_rat,
            "wick_ratio": wick_val,
            "rsi3": rsi3,
            "mfi6": mfi6,
            "slope15": slope15,
            "slope1h": slope1h,
            "z_margin": z_margin
        })

        ml_prob = 90.0
        if self.model_bundle is not None:
            try:
                feat_X = np.array([[
                    r2_24, r2_48, z_val, z_margin, z_48_val,
                    atr_exp, vol_rat, wick_val, pats["body_ratio"],
                    rsi3, mfi6, rsi14_1h, slope15, slope1h,
                    dist_ema50, pat_q_val
                ]])
                rf = self.model_bundle["rf_model"]
                et = self.model_bundle["et_model"]
                lr = self.model_bundle["lr_model"]
                p_rf = float(rf.predict_proba(feat_X)[0, 1])
                p_et = float(et.predict_proba(feat_X)[0, 1])
                p_lr = float(lr.predict_proba(feat_X)[0, 1])
                ml_prob = (0.45 * p_rf + 0.35 * p_et + 0.20 * p_lr) * 100.0
            except Exception as e:
                self.log(f"Ostrzeżenie predykcji ML Ensemble: {e}")

        omega_score = 0.60 * ml_prob + 0.40 * heur_conf

        if ml_prob < float(cfg.get("min_ml_prob", 55.0)) or omega_score < float(cfg.get("min_omega_score", 54.0)):
            self.log(
                f"🛑 [OMEGA ML FILTER] Odrzucono {side} [{pat_name}]: "
                f"ML Prob={ml_prob:.2f}%, Omega Score={omega_score:.2f}"
            )
            return None

        # --- PUNKT 3: OSOBOWOŚĆ WOLUMENOWA (WOLUMENY KUPNA/SPRZEDAŻY + VWAP) ---
        bs1h = float(cur_bar.get("buy_sell_ratio_1h", 1.0))
        bs4h = float(cur_bar.get("buy_sell_ratio_4h", 1.0))
        bull_abs = float(cur_bar.get("bull_absorption", 0.0))
        bear_abs = float(cur_bar.get("bear_absorption", 0.0))
        d_vwap24 = float(cur_bar.get("dist_vwap_24h_pct", 0.0))
        use_vol_pers = bool(cfg.get("use_volume_personality", True))

        in_vol_danger = False
        is_predator_zone = False

        if use_vol_pers:
            if side == "LONG" and ml_prob < 95.0 and (
                bs1h <= 0.70
                or (d_vwap24 >= 2.95 and bs4h <= 1.20)
            ):
                in_vol_danger = True
            elif side == "SHORT" and ml_prob < 95.0 and (bs1h >= 1.25 and bs4h >= 1.15):
                in_vol_danger = True

            if in_vol_danger:
                self.log(
                    f"🛑 [VOLUME PERSONALITY SHIELD] Odrzucono pułapkę wolumenową {side} [{pat_name}]: "
                    f"Buy/Sell 1h={bs1h:.2f}, Buy/Sell 4h={bs4h:.2f}, Dist VWAP24={d_vwap24:+.2f}%, ML={ml_prob:.2f}%"
                )
                return None

            if (side == "LONG" and (bs1h >= 1.02 or bull_abs >= 0.26)) or (
                side == "SHORT" and (bs1h <= 0.98 or bear_abs >= 0.26)
            ):
                is_predator_zone = True

        # Conviction Leverage Tiering (x5.0 / x6.5 / x9.0 / x10.5)
        if r2_24 < 0.08 and vol_rat < 0.55:
            lev = float(cfg.get("lev_defensive", 5.0))
        elif (ml_prob >= 97.0 and omega_score >= 74.0 and r2_24 >= 0.25) or (is_sniper and pat_q_val >= 1.8 and ml_prob >= 95.5):
            lev = float(cfg.get("lev_ultra", 10.5))
        elif is_sniper or (ml_prob >= 96.0 and omega_score >= 70.0):
            lev = float(cfg.get("lev_sniper", 9.0))
        else:
            lev = float(cfg.get("lev_base", 6.5))

        personality_mode = "STANDARD"
        profit_lock_pct = float(cfg.get("profit_lock_pct", 0.0092))

        if is_predator_zone:
            personality_mode = "PREDATOR_VOLUME"
            lev = min(float(cfg.get("lev_predator_max", 12.0)), lev + float(cfg.get("lev_predator_boost", 1.5)))
            profit_lock_pct = float(cfg.get("predator_profit_lock_pct", 0.0094))

        self.log(
            f"💎 [ZEC OMEGA v5.5 SIGNAL | {personality_mode}] Zaakceptowano {side} [{pat_name}] | "
            f"ML={ml_prob:.2f}% | Omega={omega_score:.1f} | Buy/Sell 1h={bs1h:.2f} (4h={bs4h:.2f}) | "
            f"VWAP24={d_vwap24:+.2f}% | Dźwignia=x{lev}"
        )

        return {
            "side": side,
            "pattern": pat_name,
            "pattern_quality": pat_q_val,
            "z_score": z_val,
            "r_squared": r2_24,
            "rsi3": rsi3,
            "mfi6": mfi6,
            "slope15": slope15,
            "slope1h": slope1h,
            "wick_ratio": wick_val,
            "signal_open": c_open,
            "signal_high": c_high,
            "signal_low": c_low,
            "signal_close": c_close,
            "ml_prob": ml_prob,
            "omega_score": omega_score,
            "leverage": lev,
            "personality_mode": personality_mode,
            "profit_lock_pct": profit_lock_pct,
            "buy_sell_1h": round(bs1h, 2),
            "buy_sell_4h": round(bs4h, 2),
            "dist_vwap_24h_pct": round(d_vwap24, 2),
            "absorption": round(bull_abs if side == "LONG" else bear_abs, 3),
            "candle_time": candle_id
        }

    def execute_entry(self, sig: dict):
        cfg = self._load_config()
        positions = self.state.get("positions", [])
        if len(positions) >= int(cfg.get("max_positions", 3)):
            return

        side = sig["side"]
        leverage = float(sig["leverage"])
        runner_tp_pct = float(cfg.get("runner_tp_pct", 0.0145))
        base_tp_pct = float(cfg.get("base_tp_pct", 0.0102))
        sl_pct = float(cfg.get("sl_pct", 0.075))

        equity = float(self.state.get("equity", 500.0))
        margin_usd = round(equity * float(cfg.get("risk_pct", 0.3333)), 2)
        notional_usd = margin_usd * leverage

        ticker = self.exchange.fetch_ticker(KRAKEN_SYMBOL) if self.exchange else {"last": sig["signal_close"], "bid": sig["signal_close"] - 0.1, "ask": sig["signal_close"] + 0.1}
        curr_price = float(ticker.get("last") or sig["signal_close"])

        # ----------------------------------------------------------------------
        # TARCZA 1: CROSS-EXCHANGE PRE-ENTRY VALIDATION (BINANCE TELEMETRY)
        # ----------------------------------------------------------------------
        if self.cross_guard:
            allowed, guard_reason, metrics = self.cross_guard.check_entry_permission(side, curr_price)
            if not allowed:
                self.log(f"🛑 [CROSS-GUARD BLOCKED] Odrzucono zlecenie {side}: {guard_reason}")
                bp = metrics.get('binance_price', 0.0)
                d60 = metrics.get('delta_60s_pct', 0.0)
                cvd60 = metrics.get('cvd_60s_usd', 0.0)
                l_liqs = metrics.get('long_liqs_120s_usd', 0.0)
                s_liqs = metrics.get('short_liqs_120s_usd', 0.0)
                msg_tg = (
                    f"🛑 <b>ZEC OMEGA: CROSS-GUARD ZABLOKOWAŁ WEJŚCIE!</b>\n\n"
                    f"Kierunek: <code>{side}</code>\n"
                    f"Powód: <i>{guard_reason}</i>\n"
                    f"Binance Price: <code>${bp:.2f}</code> (Δ60s: <code>{d60:+.2f}%</code>)\n"
                    f"CVD 60s: <code>${cvd60:,.0f} USD</code>\n"
                    f"Likwidacje 120s: L=<code>${l_liqs:,.0f}</code> / S=<code>${s_liqs:,.0f}</code>"
                )
                self.send_telegram(msg_tg, parse_mode="HTML")
                return
            else:
                self.log(f"✅ [CROSS-GUARD APPROVED] {guard_reason}")
        best_bid = float(ticker.get("bid") or curr_price)
        best_ask = float(ticker.get("ask") or curr_price)

        # Wyznaczenie ceny docelowej Smart Entry ALO (Knot 30% vs Korpus 15%)
        sig_o = sig["signal_open"]
        sig_h = sig["signal_high"]
        sig_l = sig["signal_low"]
        sig_c = sig["signal_close"]
        w_rat = sig["wick_ratio"]

        if side == "LONG":
            lw_len = max(0.0, min(sig_o, sig_c) - sig_l)
            b_len = abs(sig_c - sig_o)
            raw_limit = (min(sig_o, sig_c) - 0.30 * lw_len) if (w_rat >= 0.38 and lw_len > 0) else (sig_c - 0.15 * max(b_len, sig_c * 0.0010))
            smart_limit_px = min(raw_limit, best_bid)
            entry_order_side = "buy"
            exit_order_side = "sell"
        else:
            uw_len = max(0.0, sig_h - max(sig_o, sig_c))
            b_len = abs(sig_c - sig_o)
            raw_limit = (max(sig_o, sig_c) + 0.30 * uw_len) if (w_rat >= 0.38 and uw_len > 0) else (sig_c + 0.15 * max(b_len, sig_c * 0.0010))
            smart_limit_px = max(raw_limit, best_ask)
            entry_order_side = "sell"
            exit_order_side = "buy"

        qty = max(0.01, notional_usd / smart_limit_px)
        if self.exchange:
            qty = float(self.exchange.amount_to_precision(KRAKEN_SYMBOL, qty))
            smart_limit_px = float(self.exchange.price_to_precision(KRAKEN_SYMBOL, smart_limit_px))

        self.log(
            f"🎯 [SMART ALO MAKER] Wystawiam {side} ZEC OMEGA: Qty={qty} ZEC @ Limit ${smart_limit_px:.2f} "
            f"(Close=${sig_c:.2f}, Dźwignia x{leverage}, Marża=${margin_usd:.2f})"
        )

        if not self.dry_run and self.exchange:
            try:
                try:
                    self.exchange.set_leverage(int(round(leverage)), KRAKEN_SYMBOL)
                except Exception as e:
                    self.log(f"Info o dźwigni Kraken: {e}")

                # Faza 1: Wystawienie Smart Limit ALO (Post-Only) w knocie/korpusie
                maker_order = None
                try:
                    maker_order = self.exchange.create_order(
                        KRAKEN_SYMBOL, "limit", entry_order_side, qty, smart_limit_px,
                        params={"postOnly": True}
                    )
                except Exception as pe:
                    self.log(f"Post-Only korekta ceny ({pe})...")
                    time.sleep(0.4)
                    t2 = self.exchange.fetch_ticker(KRAKEN_SYMBOL)
                    p2 = float(t2.get("bid") if side == "LONG" else t2.get("ask"))
                    p2 = float(self.exchange.price_to_precision(KRAKEN_SYMBOL, p2))
                    maker_order = self.exchange.create_order(
                        KRAKEN_SYMBOL, "limit", entry_order_side, qty, p2,
                        params={"postOnly": True}
                    )
                    smart_limit_px = p2

                maker_id = maker_order.get("id")
                filled = False
                fill_price = smart_limit_px

                # Czekamy do 30s na głęboki retest knota
                for step in range(15):
                    time.sleep(2.0)
                    open_orders = self.exchange.fetch_open_orders(KRAKEN_SYMBOL)
                    open_ids = {o["id"] for o in open_orders}
                    if maker_id not in open_ids:
                        filled = True
                        break

                    # Faza 2 (Hybrid Anti-Miss po 18s): podciągnięcie Post-Only do best_bid/best_ask, by nie zgubić impulsu
                    if step == 8:
                        try:
                            t_now = self.exchange.fetch_ticker(KRAKEN_SYMBOL)
                            new_px = float(t_now.get("bid") if side == "LONG" else t_now.get("ask"))
                            new_px = float(self.exchange.price_to_precision(KRAKEN_SYMBOL, new_px))
                            if (side == "LONG" and new_px > smart_limit_px) or (side == "SHORT" and new_px < smart_limit_px):
                                self.exchange.cancel_order(maker_id, KRAKEN_SYMBOL)
                                time.sleep(0.3)
                                new_ord = self.exchange.create_order(
                                    KRAKEN_SYMBOL, "limit", entry_order_side, qty, new_px,
                                    params={"postOnly": True}
                                )
                                maker_id = new_ord.get("id")
                                smart_limit_px = new_px
                                self.log(f"⚡ [HYBRID ALO FOLLOW] Zaktualizowano Limit Maker do ${smart_limit_px:.2f}")
                        except Exception as he:
                            self.log(f"Info Hybrid Follow: {he}")

                # Weryfikacja czy zlecenie zostało wypełnione na giełdzie
                if not filled:
                    try:
                        ex_pos = self.exchange.fetch_positions([KRAKEN_SYMBOL])
                        for p in ex_pos:
                            if p["symbol"] == KRAKEN_SYMBOL and abs(float(p.get("contracts") or 0)) > 0:
                                filled = True
                                fill_price = float(p.get("entryPrice") or smart_limit_px)
                                self.log(f"⚡ [EXECUTION VERIFIED] Wykryto wypełnienie pozycji na giełdzie: {p['contracts']} ZEC @ ${fill_price:.2f}")
                                break
                    except Exception as pe:
                        self.log(f"Info sprawdzenia pozycji: {pe}")

                if not filled:
                    try:
                        open_orders = self.exchange.fetch_open_orders(KRAKEN_SYMBOL)
                        if any(o["id"] == maker_id for o in open_orders):
                            self.exchange.cancel_order(maker_id, KRAKEN_SYMBOL)
                            self.log("Zlecenie ALO nie zostało wypełnione w oknie startowym — anulowano.")
                            return
                        else:
                            filled = True
                    except Exception as ce:
                        self.log(f"Info anulowania ALO: {ce}")
                        # Sprawdzamy raz jeszcze czy w trakcie anulowania zlecenie nie zostało zrealizowane
                        try:
                            ex_pos = self.exchange.fetch_positions([KRAKEN_SYMBOL])
                            for p in ex_pos:
                                if p["symbol"] == KRAKEN_SYMBOL and abs(float(p.get("contracts") or 0)) > 0:
                                    filled = True
                                    fill_price = float(p.get("entryPrice") or smart_limit_px)
                                    break
                        except Exception:
                            pass
                        if not filled:
                            return

                try:
                    ex_pos = self.exchange.fetch_positions([KRAKEN_SYMBOL])
                    for p in ex_pos:
                        if p["symbol"] == KRAKEN_SYMBOL and abs(float(p.get("contracts") or 0)) > 0:
                            fill_price = float(p.get("entryPrice") or smart_limit_px)
                            break
                except Exception:
                    pass

                if side == "LONG":
                    base_tp_price = float(self.exchange.price_to_precision(KRAKEN_SYMBOL, fill_price * (1.0 + base_tp_pct)))
                    runner_tp_price = float(self.exchange.price_to_precision(KRAKEN_SYMBOL, fill_price * (1.0 + runner_tp_pct)))
                    sl_price = float(self.exchange.price_to_precision(KRAKEN_SYMBOL, fill_price * (1.0 - sl_pct)))
                else:
                    base_tp_price = float(self.exchange.price_to_precision(KRAKEN_SYMBOL, fill_price * (1.0 - base_tp_pct)))
                    runner_tp_price = float(self.exchange.price_to_precision(KRAKEN_SYMBOL, fill_price * (1.0 - runner_tp_pct)))
                    sl_price = float(self.exchange.price_to_precision(KRAKEN_SYMBOL, fill_price * (1.0 + sl_pct)))

                tp_order = self.exchange.create_order(
                    KRAKEN_SYMBOL, "limit", exit_order_side, qty, runner_tp_price,
                    params={"reduceOnly": True}
                )
                sl_order = self.exchange.create_order(
                    KRAKEN_SYMBOL, "market", exit_order_side, qty,
                    params={"stopPrice": sl_price, "reduceOnly": True}
                )

                lock_pct_pos = float(sig.get("profit_lock_pct", cfg.get("profit_lock_pct", 0.0092)))
                pers_mode = sig.get("personality_mode", "STANDARD")

                pos_record = {
                    "id": f"zec_omega_{int(time.time())}",
                    "side": side,
                    "leverage": leverage,
                    "margin": margin_usd,
                    "entry_time": datetime.now(timezone.utc).isoformat(),
                    "opened_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                    "entry_price": fill_price,
                    "qty": qty,
                    "base_tp_price": base_tp_price,
                    "tp_price": runner_tp_price,
                    "sl_price": sl_price,
                    "tp_pct": runner_tp_pct,
                    "sl_pct": sl_pct,
                    "profit_lock_pct": lock_pct_pos,
                    "personality_mode": pers_mode,
                    "buy_sell_1h": sig.get("buy_sell_1h", 1.0),
                    "buy_sell_4h": sig.get("buy_sell_4h", 1.0),
                    "dist_vwap_24h_pct": sig.get("dist_vwap_24h_pct", 0.0),
                    "profit_locked": False,
                    "scratch_armed": False,
                    "bars_held": 0,
                    "max_mae": 0.0,
                    "ml_prob": round(sig["ml_prob"], 2),
                    "omega_score": round(sig["omega_score"], 2),
                    "pattern": sig["pattern"],
                    "tp_order_id": tp_order.get("id"),
                    "sl_order_id": sl_order.get("id")
                }
                positions.append(pos_record)
                self.state["positions"] = positions
                self._save_state()

                icon = "💎🐂" if side == "LONG" else "💎🐻"
                mode_clean = pers_mode.replace("_", " ")
                msg = (
                    f"{icon} <b>KRAKEN ZEC OMEGA v5.5 EXECUTED ({side} | {mode_clean})</b>\n\n"
                    f"🔹 Wzorzec: <code>{sig['pattern']}</code> | Z-Score: <code>{sig['z_score']:.2f}</code>\n"
                    f"🧠 ML Ensemble: <code>{sig['ml_prob']:.2f}%</code> | Omega Score: <code>{sig['omega_score']:.1f}</code>\n"
                    f"📊 Wolumen Kupno/Sprzedaż 1h: <code>{sig.get('buy_sell_1h', 1.0):.2f}</code> | VWAP 24h: <code>{sig.get('dist_vwap_24h_pct', 0.0):+.2f}%</code>\n"
                    f"⚡ Smart Entry ALO Fill: <b>${fill_price:.2f}</b> (Sygnał: ${sig_c:.2f})\n"
                    f"💰 Marża slotu: <b>${margin_usd:.2f}</b> | Dźwignia: <code>x{leverage}</code> | Wielkość: <code>{qty} ZEC</code>\n"
                    f"🛡️ <b>Próg Profit-Lock (+1.02%)</b>: ${base_tp_price:.2f} (aktywuje SL na +{lock_pct_pos*100:.2f}%)\n"
                    f"🎯 <b>Runner TP (+1.45%)</b>: ${runner_tp_price:.2f}\n"
                    f"🛑 <b>Hard SL (-7.50%)</b>: ${sl_price:.2f}"
                )
                self.send_telegram(msg, parse_mode="HTML")
                self._update_multi_bot_registry()

            except Exception as e:
                self.log(f"BŁĄD EGZEKUCJI KRAKEN ZEC OMEGA: {e}")

    def monitor_positions(self):
        if not self.exchange or self.dry_run:
            return

        positions = self.state.get("positions", [])
        cfg = self._load_config()

        # Auto-rekoncyliacja: jeśli brak pozycji w stanie bota, sprawdzamy czy na giełdzie Kraken nie ma aktywnej pozycji!
        if not positions:
            try:
                ex_pos = self.exchange.fetch_positions([KRAKEN_SYMBOL])
                for p in ex_pos:
                    contracts = abs(float(p.get("contracts") or 0))
                    if p["symbol"] == KRAKEN_SYMBOL and contracts > 0:
                        ep = float(p.get("entryPrice") or 0.0)
                        pos_side = p["side"].upper()
                        self.log(f"⚠️ [AUTO-RECONCILE] Wykryto aktywną pozycję na koncie Kraken: {pos_side} {contracts} ZEC @ ${ep:.2f}. Weryfikuję zlecenia TP/SL...")

                        # Sprawdzenie obecności zleceń TP / SL na giełdzie
                        open_orders = self.exchange.fetch_open_orders(KRAKEN_SYMBOL)
                        tp_ord = next((o for o in open_orders if o["side"] == ("sell" if pos_side == "LONG" else "buy") and o["type"] == "limit"), None)
                        sl_ord = next((o for o in open_orders if o["side"] == ("sell" if pos_side == "LONG" else "buy") and "stop" in o["type"]), None)

                        runner_tp_pct = float(cfg.get("runner_tp_pct", 0.0145))
                        base_tp_pct = float(cfg.get("base_tp_pct", 0.0102))
                        sl_pct = float(cfg.get("sl_pct", 0.075))
                        exit_side = "sell" if pos_side == "LONG" else "buy"

                        if pos_side == "LONG":
                            base_tp_p = float(self.exchange.price_to_precision(KRAKEN_SYMBOL, ep * (1.0 + base_tp_pct)))
                            runner_tp_p = float(self.exchange.price_to_precision(KRAKEN_SYMBOL, ep * (1.0 + runner_tp_pct)))
                            sl_p = float(self.exchange.price_to_precision(KRAKEN_SYMBOL, ep * (1.0 - sl_pct)))
                        else:
                            base_tp_p = float(self.exchange.price_to_precision(KRAKEN_SYMBOL, ep * (1.0 - base_tp_pct)))
                            runner_tp_p = float(self.exchange.price_to_precision(KRAKEN_SYMBOL, ep * (1.0 - runner_tp_pct)))
                            sl_p = float(self.exchange.price_to_precision(KRAKEN_SYMBOL, ep * (1.0 + sl_pct)))

                        if not tp_ord:
                            tp_ord = self.exchange.create_order(KRAKEN_SYMBOL, "limit", exit_side, contracts, runner_tp_p, params={"reduceOnly": True})
                            self.log(f"  -> Utworzono brakujące zlecenie TP @ ${runner_tp_p:.2f} (ID: {tp_ord.get('id')})")
                        if not sl_ord:
                            sl_ord = self.exchange.create_order(KRAKEN_SYMBOL, "market", exit_side, contracts, params={"stopPrice": sl_p, "reduceOnly": True})
                            self.log(f"  -> Utworzono brakujące zlecenie SL @ ${sl_p:.2f} (ID: {sl_ord.get('id')})")

                        adopted_pos = {
                            "id": f"zec_omega_{int(time.time())}",
                            "side": pos_side,
                            "leverage": 12.0,
                            "margin": round(ep * contracts / 12.0, 2),
                            "entry_time": datetime.now(timezone.utc).isoformat(),
                            "opened_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                            "entry_price": ep,
                            "qty": contracts,
                            "base_tp_price": base_tp_p,
                            "tp_price": runner_tp_p,
                            "sl_price": sl_p,
                            "tp_pct": runner_tp_pct,
                            "sl_pct": sl_pct,
                            "profit_lock_pct": 0.0094,
                            "personality_mode": "PREDATOR_VOLUME",
                            "profit_locked": False,
                            "scratch_armed": False,
                            "bars_held": 0,
                            "max_mae": 0.0,
                            "pattern": "Live Market Adoption",
                            "tp_order_id": tp_ord.get("id") if tp_ord else None,
                            "sl_order_id": sl_ord.get("id") if sl_ord else None
                        }
                        self.state["positions"] = [adopted_pos]
                        self._save_state()
                        self._update_multi_bot_registry()
                        positions = [adopted_pos]
                        break
            except Exception as re:
                self.log(f"Info auto-rekoncyliacji: {re}")
            if not positions:
                return

        cfg = self._load_config()
        try:
            ticker = self.exchange.fetch_ticker(KRAKEN_SYMBOL)
            curr_price = float(ticker["last"])
        except Exception as e:
            self.log(f"Błąd pobierania tickera: {e}")
            return

        try:
            open_orders = self.exchange.fetch_open_orders(KRAKEN_SYMBOL)
            open_order_ids = {o["id"] for o in open_orders}
        except Exception as e:
            self.log(f"Błąd pobierania otwartych zleceń: {e}")
            return

        still_open = []
        state_changed = False

        for pos in positions:
            side = pos["side"]
            ep = float(pos["entry_price"])
            qty = float(pos["qty"])
            lev = float(pos["leverage"])
            margin = float(pos["margin"])
            tp_p = float(pos["tp_price"])
            sl_p = float(pos["sl_price"])
            base_tp_p = float(pos.get("base_tp_price", ep * (1.0102 if side == "LONG" else 0.9898)))
            tp_id = pos.get("tp_order_id")
            sl_id = pos.get("sl_order_id")
            exit_side = "sell" if side == "LONG" else "buy"

            # Obliczenie bars_held na podstawie czasu trwania pozycji
            try:
                t_start = datetime.fromisoformat(pos["entry_time"])
                elapsed_sec = (datetime.now(timezone.utc) - t_start).total_seconds()
                pos["bars_held"] = max(int(pos.get("bars_held", 0)), int(elapsed_sec // 900))
            except Exception:
                pass

            # Aktualizacja MAE (Maximum Adverse Excursion)
            cur_adv = (ep - curr_price) / ep if side == "LONG" else (curr_price - ep) / ep
            if cur_adv > float(pos.get("max_mae", 0.0)):
                pos["max_mae"] = round(cur_adv, 5)
                state_changed = True

            # ------------------------------------------------------------------
            # TARCZA 2: CROSS-EXCHANGE EARLY DUMP / SQUEEZE EXIT (BINANCE RADAR)
            # ------------------------------------------------------------------
            if self.cross_guard:
                should_exit, em_reason = self.cross_guard.check_emergency_exit(side, ep)
                if should_exit:
                    self.log(f"🚨 [CROSS-GUARD EMERGENCY EXIT] {em_reason}")
                    try:
                        em_order = self.exchange.create_order(
                            KRAKEN_SYMBOL, "market", exit_side, qty,
                            params={"reduceOnly": True}
                        )
                        self.log(f"  -> Złożono awaryjne rynkowe zlecenie wyjścia: ID={em_order.get('id')}")

                        if tp_id and (tp_id in open_order_ids):
                            try: self.exchange.cancel_order(tp_id, KRAKEN_SYMBOL)
                            except Exception: pass
                        if sl_id and (sl_id in open_order_ids):
                            try: self.exchange.cancel_order(sl_id, KRAKEN_SYMBOL)
                            except Exception: pass

                        state_changed = True
                        net_ret = ((curr_price - ep) / ep if side == "LONG" else (ep - curr_price) / ep) - 0.0007
                        pnl_usd = round(margin * lev * net_ret, 2)
                        win = 1 if pnl_usd > 0 else 0

                        old_eq = float(self.state.get("equity", 500.0))
                        new_eq = round(max(10.0, old_eq + pnl_usd), 2)
                        self.state["equity"] = new_eq
                        if new_eq > float(self.state.get("peak_equity", 500.0)):
                            self.state["peak_equity"] = new_eq

                        self.state["total_trades"] = int(self.state.get("total_trades", 0)) + 1
                        if win == 1:
                            self.state["wins"] = int(self.state.get("wins", 0)) + 1
                        else:
                            self.state["losses"] = int(self.state.get("losses", 0)) + 1
                        self.state["win_rate"] = round((self.state["wins"] / self.state["total_trades"]) * 100.0, 2)

                        closed_rec = {
                            "id": pos["id"],
                            "side": side,
                            "win": win,
                            "pnl_usd": pnl_usd,
                            "reason": f"CROSS-GUARD EARLY EXIT: {em_reason}",
                            "closed_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                            "equity_after": new_eq
                        }
                        self.state.setdefault("history", []).append(closed_rec)

                        em_tg = (
                            f"🚨 <b>ZEC OMEGA: AWARYJNA EWAKUACJA Z POZYCJI!</b>\n\n"
                            f"Powód: <i>{em_reason}</i>\n"
                            f"Kierunek: <code>{side}</code> @ ${ep:.2f} -> Zamknięto @ ~${curr_price:.2f}\n"
                            f"PnL: <b>${pnl_usd:+.2f} USD</b>\n"
                            f"Saldo: <b>${new_eq:.2f} USD</b>"
                        )
                        self.send_telegram(em_tg, parse_mode="HTML")
                        continue
                    except Exception as em_e:
                        self.log(f"Błąd awaryjnego zamykania pozycji: {em_e}")

            # 1. Sprawdzenie aktywacji PROFIT-LOCK (+0.92% / +0.94%) po osiągnięciu progu +1.02%
            if not pos.get("profit_locked", False):
                hit_base_tp = (curr_price >= base_tp_p) if side == "LONG" else (curr_price <= base_tp_p)
                if hit_base_tp:
                    lock_pct = float(pos.get("profit_lock_pct", cfg.get("profit_lock_pct", 0.0092)))
                    new_sl_p = ep * (1.0 + lock_pct) if side == "LONG" else ep * (1.0 - lock_pct)
                    new_sl_p = float(self.exchange.price_to_precision(KRAKEN_SYMBOL, new_sl_p))

                    try:
                        if sl_id and (sl_id in open_order_ids):
                            self.exchange.cancel_order(sl_id, KRAKEN_SYMBOL)
                        new_sl_ord = self.exchange.create_order(
                            KRAKEN_SYMBOL, "market", exit_side, qty,
                            params={"stopPrice": new_sl_p, "reduceOnly": True}
                        )
                        pos["sl_order_id"] = new_sl_ord.get("id")
                        pos["sl_price"] = new_sl_p
                        pos["profit_locked"] = True
                        state_changed = True
                        self.log(f"🛡️ [PROFIT-LOCK ACTIVE] Zabezpieczono zysk +{lock_pct*100:.2f}% (${new_sl_p:.2f}) dla {side} ZEC! Polowanie na Runner +1.45% (${tp_p:.2f}).")
                        self.send_telegram(
                            f"🛡️ <b>ZEC OMEGA v5.5: PROFIT-LOCK AKTYWNY!</b>\n\n"
                            f"Pozycja <code>{side}</code> przebiła próg <code>+1.02%</code> (${base_tp_p:.2f}).\n"
                            f"✅ Stop-Loss przesunięty na gwarantowany zysk <b>+{lock_pct*100:.2f}%</b> (${new_sl_p:.2f})!\n"
                            f"🎯 Cel Runnera (+1.45%): ${tp_p:.2f}",
                            parse_mode="HTML"
                        )
                    except Exception as ple:
                        self.log(f"Błąd przestawiania Profit-Lock SL: {ple}")

            # 2. Sprawdzenie Intra-Trade Stress & Time-Decay Scratch (+0.12%)
            is_stressed = (int(pos.get("bars_held", 0)) >= 120) or (float(pos.get("max_mae", 0.0)) >= 0.042 and int(pos.get("bars_held", 0)) >= 12)
            if (not pos.get("profit_locked", False)) and is_stressed and (not pos.get("scratch_armed", False)):
                scratch_pct = float(cfg.get("scratch_tp_pct", 0.0012))
                new_tp_p = ep * (1.0 + scratch_pct) if side == "LONG" else ep * (1.0 - scratch_pct)
                new_tp_p = float(self.exchange.price_to_precision(KRAKEN_SYMBOL, new_tp_p))
                try:
                    if tp_id and (tp_id in open_order_ids):
                        self.exchange.cancel_order(tp_id, KRAKEN_SYMBOL)
                    new_tp_ord = self.exchange.create_order(
                        KRAKEN_SYMBOL, "limit", exit_side, qty, new_tp_p,
                        params={"reduceOnly": True}
                    )
                    pos["tp_order_id"] = new_tp_ord.get("id")
                    pos["tp_price"] = new_tp_p
                    pos["tp_pct"] = scratch_pct
                    pos["scratch_armed"] = True
                    state_changed = True
                    self.log(f"⏳ [DECISION SCRATCH] Obniżono TP do Breakeven+ (+0.12% @ ${new_tp_p:.2f}) dla ochrony kapitału.")
                except Exception as sce:
                    self.log(f"Błąd uzbrajania Time-Scratch: {sce}")

            # 3. Sprawdzenie zamknięcia pozycji (TP / Profit-Lock SL / Hard SL)
            tp_filled = False
            sl_filled = False

            if side == "LONG":
                if tp_id and (tp_id not in open_order_ids) and curr_price >= tp_p * 0.998:
                    tp_filled = True
                elif sl_id and (sl_id not in open_order_ids) and curr_price <= sl_p * 1.002:
                    sl_filled = True
            else:
                if tp_id and (tp_id not in open_order_ids) and curr_price <= tp_p * 1.002:
                    tp_filled = True
                elif sl_id and (sl_id not in open_order_ids) and curr_price >= sl_p * 0.998:
                    sl_filled = True

            if tp_filled or sl_filled:
                state_changed = True
                profit_locked = bool(pos.get("profit_locked", False))
                lock_pct_exit = float(pos.get("profit_lock_pct", 0.0092))

                if tp_filled:
                    win = 1
                    exit_reason = "SCRATCH +0.12% 🛡️" if pos.get("scratch_armed") else "RUNNER TP +1.45% 🏆🎯"
                    net_ret = float(pos["tp_pct"]) - 0.0004
                elif profit_locked:
                    win = 1
                    exit_reason = f"PROFIT-LOCK +{lock_pct_exit*100:.2f}% 🛡️💰"
                    net_ret = lock_pct_exit - 0.0007
                else:
                    win = 0
                    exit_reason = "HARD STOP-LOSS 🛑"
                    net_ret = -float(pos["sl_pct"]) - 0.0007

                pnl_usd = round(margin * lev * net_ret, 2)
                old_eq = float(self.state.get("equity", 500.0))
                new_eq = round(max(10.0, old_eq + pnl_usd), 2)
                self.state["equity"] = new_eq

                if new_eq > float(self.state.get("peak_equity", 500.0)):
                    self.state["peak_equity"] = new_eq
                dd = (float(self.state["peak_equity"]) - new_eq) / float(self.state["peak_equity"]) * 100.0
                if dd > float(self.state.get("max_dd_pct", 0.0)):
                    self.state["max_dd_pct"] = round(dd, 2)

                self.state["total_trades"] = int(self.state.get("total_trades", 0)) + 1
                if win == 1:
                    self.state["wins"] = int(self.state.get("wins", 0)) + 1
                else:
                    self.state["losses"] = int(self.state.get("losses", 0)) + 1

                if side == "LONG":
                    self.state["long_count"] = int(self.state.get("long_count", 0)) + 1
                    self.state["long_wins"] = int(self.state.get("long_wins", 0)) + win
                    self.state["long_pnl"] = round(float(self.state.get("long_pnl", 0.0)) + pnl_usd, 2)
                else:
                    self.state["short_count"] = int(self.state.get("short_count", 0)) + 1
                    self.state["short_wins"] = int(self.state.get("short_wins", 0)) + win
                    self.state["short_pnl"] = round(float(self.state.get("short_pnl", 0.0)) + pnl_usd, 2)

                self.state["win_rate"] = round((self.state["wins"] / self.state["total_trades"]) * 100.0, 2)

                # Anulowanie przeciwnego zlecenia
                cancel_id = pos.get("sl_order_id") if tp_filled else pos.get("tp_order_id")
                if cancel_id and (cancel_id in open_order_ids):
                    try:
                        self.exchange.cancel_order(cancel_id, KRAKEN_SYMBOL)
                    except Exception:
                        pass

                closed_rec = {
                    "id": pos["id"],
                    "side": side,
                    "win": win,
                    "pnl_usd": pnl_usd,
                    "reason": exit_reason,
                    "closed_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "equity_after": new_eq
                }
                self.state.setdefault("history", []).append(closed_rec)

                self.log(f"ZAMKNIĘTO {side} ZEC OMEGA: {exit_reason} | PnL=${pnl_usd:+.2f} | Saldo=${new_eq:.2f}")
                self.send_telegram(
                    f"🔔 <b>KRAKEN ZEC OMEGA v5.5 ZAMKNIĘTA: {exit_reason}</b>\n\n"
                    f"Wynik PnL: <b>${pnl_usd:+.2f} USD</b>\n"
                    f"💰 Nowe saldo compounding: <b>${new_eq:.2f} USD</b>\n"
                    f"Statystyki: <code>{self.state['wins']}W / {self.state['losses']}L</code> (<code>{self.state['win_rate']:.1f}%</code> WR)",
                    parse_mode="HTML"
                )
            else:
                still_open.append(pos)

        if state_changed:
            self.state["positions"] = still_open
            self._save_state()
            self._update_multi_bot_registry()

    def _update_multi_bot_registry(self):
        if not REGISTRY_FILE.exists():
            return
        try:
            with open(REGISTRY_FILE, "r", encoding="utf-8") as f:
                reg = json.load(f)

            bots = reg.setdefault("bots", {})
            omega_entry = bots.setdefault("zec_omega", {
                "bot_key": "zec_omega",
                "name": "💎 ZEC OMEGA v5.5 (Volume Personality + Smart ALO + ML) [LIVE]",
                "symbol": "PF_ZECUSD"
            })

            cur_eq = float(self.state.get("equity", 500.0))
            init_eq = float(self.state.get("initial_equity", 500.0))
            roi = (cur_eq - init_eq) / init_eq * 100.0

            omega_entry.update({
                "name": "💎 ZEC OMEGA v5.5 (Volume Personality + Smart ALO + ML) [LIVE]",
                "initial_equity": init_eq,
                "equity": round(cur_eq, 2),
                "live_equity": round(cur_eq, 2),
                "peak_equity": round(float(self.state.get("peak_equity", init_eq)), 2),
                "net_roi_pct": round(roi, 2),
                "live_roi_pct": round(roi, 2),
                "max_dd_pct": round(float(self.state.get("max_dd_pct", 0.0)), 2),
                "total_trades": int(self.state.get("total_trades", 0)),
                "wins": int(self.state.get("wins", 0)),
                "losses": int(self.state.get("losses", 0)),
                "win_rate": round(float(self.state.get("win_rate", 0.0)), 2),
                "long_count": int(self.state.get("long_count", 0)),
                "long_wins": int(self.state.get("long_wins", 0)),
                "long_pnl": round(float(self.state.get("long_pnl", 0.0)), 2),
                "short_count": int(self.state.get("short_count", 0)),
                "short_wins": int(self.state.get("short_wins", 0)),
                "short_pnl": round(float(self.state.get("short_pnl", 0.0)), 2),
                "open_positions": self.state.get("positions", []),
                "closed_trades": self.state.get("history", []),
                "last_processed_candle": str(self.state.get("last_processed_candle", ""))[:19],
                "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            })

            reg["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            with open(REGISTRY_FILE, "w", encoding="utf-8") as f:
                json.dump(reg, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.log(f"Błąd aktualizacji multi_bot_live_registry: {e}")

    def get_next_candle_target(self, timeframe_sec: int = 900, delay_sec: float = 1.2) -> float:
        now = time.time()
        base_boundary = (int(now) // timeframe_sec) * timeframe_sec
        candidate = base_boundary + delay_sec
        return candidate if now < candidate else base_boundary + timeframe_sec + delay_sec

    def run_cycle(self):
        self.monitor_positions()
        if self.state.get("halted", False):
            return
        sig = self.evaluate_signals()
        if sig:
            self.execute_entry(sig)

    def run_forever(self):
        self.log(
            f"🚀 Start bota 💎 ZEC OMEGA v5.5 LIVE (Osobowość Wolumenowa: Buy/Sell Volume + VWAP) na Kraken Futures ({KRAKEN_SYMBOL}). "
            f"Pula compounding: ${self.state.get('equity', 500.0):.2f} USD (3 sloty po 33.3%)"
        )
        self.monitor_positions()
        self._update_multi_bot_registry()

        while True:
            target_ts = self.get_next_candle_target(timeframe_sec=900, delay_sec=1.2)
            while time.time() < target_ts:
                if self.state.get("positions"):
                    self.monitor_positions()
                    sleep_time = min(2.5, max(0.2, target_ts - time.time()))
                else:
                    sleep_time = min(3.0, max(0.2, target_ts - time.time()))
                time.sleep(sleep_time)

            wake_str = datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3]
            self.log(f"⏰ [CANDLE CLOSE 15m] {wake_str} UTC — ewaluacja silnika ZEC OMEGA v5.5 (Osobowość Wolumenowa)...")
            if self.cross_guard:
                m = self.cross_guard.get_metrics()
                self.log(
                    f"📡 [BINANCE TELEMETRY] Cena=${m.get('binance_price', 0):.2f} | "
                    f"Δ60s={m.get('delta_60s_pct', 0):+.2f}% | CVD60s=${m.get('cvd_60s_usd', 0):,.0f} | "
                    f"Orderbook Imb={m.get('book_imbalance', 0):+.2f} | Status={'ONLINE ✅' if m.get('healthy') else 'SYNCING ⏳'}"
                )
            try:
                self.run_cycle()
            except Exception as e:
                self.log(f"Błąd w cyklu głównym ZEC OMEGA: {e}")
            time.sleep(1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    bot = ZecOmegaKrakenBot(dry_run=args.dry_run)
    if args.once:
        bot.run_cycle()
    else:
        bot.run_forever()


if __name__ == "__main__":
    main()
