"""
CrossExchangeGuard v1.0 (Binance Futures Telemetry Engine)
===========================================================
Lekki, asynchroniczny silnik telemetryczny dla bota handlującego na Kraken Futures.
Pobiera publiczne dane w czasie rzeczywistym z Binance Futures (największego globalnego rynku ZEC):
1. Transakcje tick-by-tick (CVD, wolumen agresywny kupna/sprzedaży)
2. Głębokość arkusza zleceń L2 (Book Imbalance, płynność)
3. Kaskady likwidacji (!forceOrder)
4. Detektor wczesnego zrzutu/wzrostu (Early Dump/Pump Warning)
5. Walidator sygnałów wejścia (Lead-Lag Pre-Entry Shield)

Działa w 100% na publicznym protokole WebSocket.
Zero kluczy API, zero kosztów, zero ryzyka wycieku danych.
"""

import asyncio
import json
import logging
import threading
import time
from collections import deque
from typing import Dict, Optional, Tuple

import websockets


class CrossExchangeGuard:
    def __init__(
        self,
        symbol: str = "zecusdt",
        history_window_sec: int = 180,
        logger: Optional[logging.Logger] = None,
    ):
        self.symbol = symbol.lower()
        self.history_window_sec = history_window_sec
        self.logger = logger or logging.getLogger("CrossExchangeGuard")

        # Stan telemetryczny
        self.lock = threading.Lock()
        self.is_connected = False
        self.last_heartbeat = 0.0

        self.latest_price = 0.0
        self.best_bid = 0.0
        self.best_ask = 0.0
        self.bid_depth_usd = 0.0
        self.ask_depth_usd = 0.0

        # Bufory kołowe
        # (timestamp, price, qty, is_taker_buy, notional_usd)
        self.trades = deque()
        # (timestamp, side, qty, price, notional_usd)
        self.liquidations = deque()

        # Wątek i pętla asynchroniczna
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.loop: Optional[asyncio.AbstractEventLoop] = None

    def start(self):
        """Uruchamia proces w tle jako daemon thread."""
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._run_loop, daemon=True, name="CrossExchangeGuardThread")
        self.thread.start()
        self.logger.info(f"🛡️ [CROSS-GUARD] Uruchomiono nasłuch Binance Futures dla {self.symbol.upper()}...")

    def stop(self):
        """Zatrzymuje nasłuch."""
        self.running = False
        if self.loop and self.loop.is_running():
            self.loop.call_soon_threadsafe(self.loop.stop)
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        self.logger.info("🛡️ [CROSS-GUARD] Zatrzymano nasłuch.")

    def _run_loop(self):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self._connect_and_listen())
        except Exception as e:
            self.logger.warning(f"[CROSS-GUARD] Pętla zakończona: {e}")
        finally:
            self.loop.close()

    async def _connect_and_listen(self):
        # Combined stream: trades + depth5 co 100ms + likwidacje
        streams = f"{self.symbol}@trade/{self.symbol}@depth5@100ms/!forceOrder@arr"
        uri = f"wss://fstream.binance.com/stream?streams={streams}"

        while self.running:
            try:
                self.logger.info(f"[CROSS-GUARD] Łączenie z {uri}...")
                async with websockets.connect(
                    uri,
                    ping_interval=20,
                    ping_timeout=10,
                    close_timeout=5,
                    max_size=2**22,
                ) as ws:
                    with self.lock:
                        self.is_connected = True
                        self.last_heartbeat = time.time()
                    self.logger.info(f"✅ [CROSS-GUARD] Połączono z Binance Futures ({self.symbol.upper()})! Telemetria aktywna.")

                    while self.running:
                        try:
                            msg = await asyncio.wait_for(ws.recv(), timeout=12.0)
                            data = json.loads(msg)
                            self._handle_message(data)
                        except asyncio.TimeoutError:
                            # Heartbeat check
                            pong_waiter = await ws.ping()
                            await asyncio.wait_for(pong_waiter, timeout=5.0)
                            with self.lock:
                                self.last_heartbeat = time.time()
            except Exception as e:
                with self.lock:
                    self.is_connected = False
                if self.running:
                    self.logger.warning(f"[CROSS-GUARD] Zerwano połączenie ({e}). Reconnect za 2.5s...")
                    await asyncio.sleep(2.5)

    def _handle_message(self, data: dict):
        stream = data.get("stream", "")
        payload = data.get("data", {})
        now = time.time()

        with self.lock:
            self.last_heartbeat = now

            if "trade" in stream:
                # payload: e=trade, p=price, q=qty, m=is_buyer_maker
                px = float(payload.get("p", 0.0))
                qty = float(payload.get("q", 0.0))
                # Jeśli m=True, to kupujący był makerem, więc zlecenie rynkowe było SELL
                # Jeśli m=False, to rynkowy kupujący (agresywny BUY)
                is_taker_buy = not bool(payload.get("m", False))
                notional = px * qty

                self.latest_price = px
                self.trades.append((now, px, qty, is_taker_buy, notional))

            elif "depth" in stream:
                # payload: b=bids, a=asks
                bids = payload.get("b", [])
                asks = payload.get("a", [])
                if bids:
                    self.best_bid = float(bids[0][0])
                    self.bid_depth_usd = sum(float(b[0]) * float(b[1]) for b in bids)
                if asks:
                    self.best_ask = float(asks[0][0])
                    self.ask_depth_usd = sum(float(a[0]) * float(a[1]) for a in asks)

            elif "forceOrder" in stream:
                # payload = array of liquidation orders
                o_list = payload if isinstance(payload, list) else [payload]
                for o in o_list:
                    ord_data = o.get("o", {})
                    sym = ord_data.get("s", "").lower()
                    if sym == self.symbol:
                        side = ord_data.get("S", "")  # SELL = likwidacja LONGA, BUY = likwidacja SHORTA
                        l_qty = float(ord_data.get("q", 0.0))
                        l_px = float(ord_data.get("p", 0.0))
                        l_notional = l_qty * l_px
                        self.liquidations.append((now, side, l_qty, l_px, l_notional))
                        self.logger.info(f"💥 [BINANCE LIQUIDATION] {side} {l_qty} {sym.upper()} @ ${l_px:.2f} (${l_notional:,.0f} USD)")

            # Czyszczenie starych danych z bufora
            cutoff = now - self.history_window_sec
            while self.trades and self.trades[0][0] < cutoff:
                self.trades.popleft()
            while self.liquidations and self.liquidations[0][0] < cutoff:
                self.liquidations.popleft()

    # =========================================================================
    # METRYKI TELEMETRYCZNE
    # =========================================================================
    def is_healthy(self) -> bool:
        """Zwraca True, jeśli strumień danych jest świeży (< 5.0 sekundy)."""
        with self.lock:
            return self.is_connected and (time.time() - self.last_heartbeat < 5.0) and (self.latest_price > 0)

    def get_metrics(self) -> Dict:
        """Oblicza kluczowe wskaźniki w czasie rzeczywistym."""
        now = time.time()
        with self.lock:
            healthy = self.is_healthy()
            cur_p = self.latest_price
            b_bid = self.best_bid
            b_ask = self.best_ask
            b_depth = self.bid_depth_usd
            a_depth = self.ask_depth_usd

            # Obliczenie zmian procentowych
            def _calc_change(sec: float) -> float:
                target_t = now - sec
                for t, p, _, _, _ in self.trades:
                    if t >= target_t:
                        return ((cur_p - p) / p) * 100.0 if p > 0 else 0.0
                if self.trades:
                    first_p = self.trades[0][1]
                    return ((cur_p - first_p) / first_p) * 100.0 if first_p > 0 else 0.0
                return 0.0

            delta_15s = _calc_change(15.0)
            delta_60s = _calc_change(60.0)
            delta_180s = _calc_change(180.0)

            # Obliczenie CVD (Cumulative Volume Delta) w oknach 60s i 180s
            t_60 = now - 60.0
            t_180 = now - 180.0
            cvd_60 = 0.0
            cvd_180 = 0.0
            vol_buy_60 = 0.0
            vol_sell_60 = 0.0

            for t, _, _, is_buy, notional in self.trades:
                if t >= t_180:
                    delta = notional if is_buy else -notional
                    cvd_180 += delta
                    if t >= t_60:
                        cvd_60 += delta
                        if is_buy:
                            vol_buy_60 += notional
                        else:
                            vol_sell_60 += notional

            # Likwidacje w ostatnich 120s
            t_liq = now - 120.0
            long_liqs = sum(n for t, side, _, _, n in self.liquidations if t >= t_liq and side == "SELL")
            short_liqs = sum(n for t, side, _, _, n in self.liquidations if t >= t_liq and side == "BUY")

            # Book Imbalance (-1.0 = czysta presja sprzedaży, +1.0 = czysta presja kupna)
            tot_depth = b_depth + a_depth
            imbalance = (b_depth - a_depth) / tot_depth if tot_depth > 0 else 0.0

            return {
                "healthy": healthy,
                "binance_price": cur_p,
                "best_bid": b_bid,
                "best_ask": b_ask,
                "delta_15s_pct": round(delta_15s, 3),
                "delta_60s_pct": round(delta_60s, 3),
                "delta_180s_pct": round(delta_180s, 3),
                "cvd_60s_usd": round(cvd_60, 2),
                "cvd_180s_usd": round(cvd_180, 2),
                "vol_buy_60s": round(vol_buy_60, 2),
                "vol_sell_60s": round(vol_sell_60, 2),
                "book_imbalance": round(imbalance, 3),
                "long_liqs_120s_usd": round(long_liqs, 2),
                "short_liqs_120s_usd": round(short_liqs, 2),
                "trade_count_buffer": len(self.trades),
            }

    # =========================================================================
    # 3 REGUŁY OCHRONY CROSS-EXCHANGE
    # =========================================================================

    def check_entry_permission(self, side: str, kraken_price: float) -> Tuple[bool, str, Dict]:
        """
        TARCZA 1: Walidator wejścia (Pre-Entry Lead-Lag Filter)
        Sprawdza czy globalny rynek Binance potwierdza sygnał na Krakenie.
        """
        metrics = self.get_metrics()
        if not metrics["healthy"]:
            # Fail-safe: jeśli feed Binance jest chwilowo niedostępny, nie blokujemy bota, ale ostrzegamy
            return True, "FEED_OFFLINE_BYPASS (Binance niedostępne — handel solo Kraken)", metrics

        bp = metrics["binance_price"]
        d60 = metrics["delta_60s_pct"]
        cvd60 = metrics["cvd_60s_usd"]
        long_liqs = metrics["long_liqs_120s_usd"]
        short_liqs = metrics["short_liqs_120s_usd"]

        # 1. Sprawdzenie anomalii spreadu / premii między Krakenem a Binance
        if bp > 0:
            premium_pct = ((kraken_price - bp) / bp) * 100.0
            # Jeśli Kraken odkleił się od Binance o więcej niż 1.2% w stronę zlecenia, to pułapka płynności
            if side == "LONG" and premium_pct > 1.20:
                return False, f"🛑 [PREMIUM TRAP] ZEC na Krakenie jest sztucznie przewartościowany o {premium_pct:+.2f}% względem Binance (${kraken_price:.2f} vs ${bp:.2f}).", metrics
            if side == "SHORT" and premium_pct < -1.20:
                return False, f"🛑 [DISCOUNT TRAP] ZEC na Krakenie jest sztucznie niedowartościowany o {premium_pct:+.2f}% względem Binance (${kraken_price:.2f} vs ${bp:.2f}).", metrics

        # 2. Walidacja kierunku dla LONG
        if side == "LONG":
            # Blokada gdy Binance ostro spada
            if d60 <= -0.45:
                return False, f"🛑 [BINANCE FALLING] Odrzucono LONG: Binance Futures ostro spada ({d60:+.2f}% w 60s). Ryzyko noża.", metrics
            # Blokada gdy instytucje agresywnie zrzucają na Binance
            if cvd60 < -120_000:
                return False, f"🛑 [SELLER DOMINANCE] Odrzucono LONG: Potężna agresywna sprzedaż na Binance (CVD 60s = ${cvd60:,.0f}).", metrics
            # Blokada w trakcie kaskady likwidacji longów
            if long_liqs > 250_000:
                return False, f"🛑 [LIQUIDATION CASCADE] Trwa kaskada likwidacji longów na Binance (${long_liqs:,.0f} w 120s). Czekamy na wygaszenie.", metrics

        # 3. Walidacja kierunku dla SHORT
        elif side == "SHORT":
            if d60 >= +0.45:
                return False, f"🛑 [BINANCE RISING] Odrzucono SHORT: Binance Futures ostro rośnie ({d60:+.2f}% w 60s). Ryzyko rajdu.", metrics
            if cvd60 > 120_000:
                return False, f"🛑 [BUYER DOMINANCE] Odrzucono SHORT: Potężna agresywna akumulacja na Binance (CVD 60s = +${cvd60:,.0f}).", metrics
            if short_liqs > 250_000:
                return False, f"🛑 [SHORT SQUEEZE CASCADE] Trwa short-squeeze na Binance (${short_liqs:,.0f} w 120s). Czekamy na wygaszenie.", metrics

        return True, "✅ [CROSS-GUARD CONFIRMED] Sygnał zgodny z globalnym przepływem Binance Futures.", metrics

    def check_emergency_exit(self, side: str, kraken_entry_price: float) -> Tuple[bool, str]:
        """
        TARCZA 2: Detektor Wczesnego Zrzutu / Wybicia (Early Dump Warning)
        Uruchamiany w pętli monitorującej pozycję. Wykrywa gwałtowne tąpnięcie na Binance
        i nakazuje natychmiastowe cięcie pozycji na Krakenie ZANIM Kraken zdąży zjechać!
        """
        metrics = self.get_metrics()
        if not metrics["healthy"]:
            return False, ""

        d15 = metrics["delta_15s_pct"]
        d60 = metrics["delta_60s_pct"]
        cvd60 = metrics["cvd_60s_usd"]
        long_liqs = metrics["long_liqs_120s_usd"]
        short_liqs = metrics["short_liqs_120s_usd"]

        # Ochrona otwartego LONGA przed nagłym tąpnięciem rynku
        if side == "LONG":
            # Warunek 1: Flash Crash na Binance (-0.55% w 15s lub -0.90% w 60s)
            if d15 <= -0.55 or (d60 <= -0.85 and cvd60 < -150_000):
                return True, f"🚨 [CROSS-GUARD DUMP DETECTED] Binance Futures zanurkowało ({d15:+.2f}% w 15s, {d60:+.2f}% w 60s, CVD=${cvd60:,.0f})! Ucieczka z pozycji przed zrzutem na Krakenie!"
            # Warunek 2: Potężna kaskada likwidacji longów
            if long_liqs > 400_000:
                return True, f"🚨 [CROSS-GUARD CASCADE EXIT] Wykryto potężną kaskadę likwidacji na Binance (${long_liqs:,.0f} w 120s). Awaryjne wyjście z pozycji!"

        # Ochrona otwartego SHORTA przed nagłym short-squeezem
        elif side == "SHORT":
            if d15 >= +0.55 or (d60 >= +0.85 and cvd60 > 150_000):
                return True, f"🚨 [CROSS-GUARD PUMP DETECTED] Binance Futures wystrzeliło w górę (+{d15:.2f}% w 15s, +{d60:.2f}% w 60s, CVD=+${cvd60:,.0f})! Ucieczka z shorta przed uderzeniem na Krakenie!"
            if short_liqs > 400_000:
                return True, f"🚨 [CROSS-GUARD SQUEEZE EXIT] Wykryto gwałtowny squeeze likwidacyjny shortów na Binance (${short_liqs:,.0f} w 120s). Awaryjne wyjście!"

        return False, ""
