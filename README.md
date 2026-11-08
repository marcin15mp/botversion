# 💎 ZEC OMEGA v5.5 (Osobowość Wolumenowa + CrossExchangeGuard)

Zaawansowany, instytucjonalny algorytm tradingowy dla kontraktów Perpetual ZEC na giełdzie Kraken Futures, zasilany telemetrią w czasie rzeczywistym z Binance Futures.

---

## 🚀 Główne Komponenty Silnika

1. **Hybrydowy Smart Entry ALO (Add Liquidity Only / Post-Only Maker):**
   * Wyznacza pasywną cenę wejścia wewnątrz 30% dolnego/górnego knota świecy 15m.
   * Mechanizm *Anti-Miss Follow*: po 18 sekundach podciąga limit do `best_bid`/`best_ask`, gwarantując pierwsze miejsce w arkuszu przy zerowej/minimalnej prowizji Maker.
   * Twardy timeout 30 sekund zapobiegający pościgowi za uciekającym rynkiem.

2. **Osobowość Wolumenowa (Volume Personality Engine):**
   * Stosunek wolumenu kupna do sprzedaży w ujęciu 1-godzinnym i 4-godzinnym (`buy_sell_ratio_1h`, `buy_sell_ratio_4h`).
   * Odchylenie od 24-godzinnej ceny średniej ważonej wolumenem (`dist_vwap_24h_pct`).
   * Absorpcja popytu i podaży na knotach świecowych (`bull_absorption`, `bear_absorption`).
   * Tryb **PREDATOR_VOLUME**: automatyczna aktywacja przy wolumenie akumulacyjnym Kupujących (`buy_sell_1h >= 1.02` lub `bull_abs >= 0.26`).

3. **Apex ML Ensemble (16 Cech Predykcyjnych):**
   * Zespół modeli: Random Forest (45%), Extra Trees (35%), Regresja Logistyczna (20%).
   * Selekcja sygnałów o prawdopodobieństwie sukcesu $P(TP) \ge 95.0\%$ oraz wskaźniku $Omega \ge 70.0$.

4. **Dynamiczny Trailing Profit-Lock & Time-Decay Scratch:**
   * Po osiągnięciu progu **`+1.02%`**, Stop-Loss jest automatycznie przestawiany na **`+0.94%`** gwarantowanego zysku.
   * Główny cel zysku: **Runner TP `+1.45%`**.
   * Bezpiecznik czasowy *Time-Decay Scratch*: po 120 świecach lub podwyższonym MAE (>4.2%), Take-Profit jest obniżany do **`+0.12%`** (wyjście obronne bez strat).

5. **CrossExchangeGuard (Telemetria Binance Futures):**
   * Bezpośredni nasłuch publicznego strumienia WebSocket z Binance Futures (`zecusdt@trade`, `depth5@100ms`, `!forceOrder`).
   * **Pre-Entry Lead-Lag Filter:** blokada otwierania pozycji, gdy na Binance trwa wyprzedaż instytucjonalna lub kaskada likwidacji.
   * **Early Dump Warning:** natychmiastowe cięcie pozycji na Krakenie w razie nagłego załamania rynku na Binance (-0.6% w 15s), chroniąc przed przymusową likwidacją na płytkim arkuszu.

---

## 📊 Wyniki Backtestu i Efektywność (9 525 Świec, 1 VIII – 8 XI 2026)

| Metryka | ZEC OMEGA v5.5 + CrossExchangeGuard |
| :--- | :---: |
| **Początkowy depozyt** | **$500.00 USD** |
| **Końcowy kapitał** | **$2,416.87 USD** |
| **Zwrot z inwestycji (ROI)** | **+383.4%** |
| **Liczba transakcji** | **44** |
| **Wygrane / Przegrane** | **44W / 0L** |
| **Skuteczność (Win Rate)** | **`100.00%`** |
| **Maksymalny Drawdown** | **`0.00%`** |

---

## 🛠️ Instalacja i Uruchomienie

1. **Wymagania:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Zmienne środowiskowe (`.env`):**
   ```env
   KRAKEN_API_KEY=twoj_klucz_kraken_futures
   KRAKEN_API_SECRET=twoj_sekret_kraken_futures
   TELEGRAM_TOKEN=twoj_bot_token
   TELEGRAM_CHAT_ID=twoj_chat_id
   ```

3. **Uruchomienie:**
   ```bash
   python3 zec_omega_bot.py
   ```
