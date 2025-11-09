import ccxt
import pandas as pd
import time
import csv
from datetime import datetime
from strategy import addIndicators, get_signal

# CONFIG
SYMBOL = "SOL/USDT"
TIMEFRAME = "1m"
LOOKBACK_BARS = 100
CSV_FILE = "trades.csv"
INITIAL_CAPITAL = 10000.0

# Parameters (from optimization or manual)
PRICE_SPIKE_THRESHOLD = 0.005
VOLUME_SPIKE_MULTIPLIER = 1.5
LOOKBACK_PERIOD = 10

# Exchange connection
exchange = ccxt.binance({
    "apiKey": "key",
    "secret": "secret",
    "enableRateLimit": True,
    "options": {"defaultType": "spot"},
    "urls": {
        "api": {
            "public": "https://testnet.binance.vision/api",
            "private": "https://testnet.binance.vision/api"
        }
    }
})

# CSV header
with open(CSV_FILE, mode="a", newline="") as file:
    writer = csv.writer(file)
    if file.tell() == 0:
        writer.writerow(["timestamp", "symbol", "side", "price", "quantity", "pnl", "balance"])

# Portfolio state
capital = INITIAL_CAPITAL
position = None
entry_price = None
position_size = 0.0

print(f"🚀 Live paper trading started with ${INITIAL_CAPITAL} capital...")

try:
    while True:
        # Get market data
        ohlcv = exchange.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, limit=LOOKBACK_BARS)
        df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")

        # Add indicators
        df = addIndicators(df)

        # Get signal
        signal = get_signal(df, PRICE_SPIKE_THRESHOLD, VOLUME_SPIKE_MULTIPLIER, LOOKBACK_PERIOD)
        latest_price = df["close"].iloc[-1]
        side = None
        pnl = 0.0

        # Execute simulated trade
        if signal == "BUY" and position is None:
            allocation_pct = 0.02
            position_size = (capital * allocation_pct) / latest_price
            capital -= position_size * latest_price
            entry_price = latest_price
            position = "LONG"
            side = "BUY"

        elif signal == "SELL" and position == "LONG":
            pnl = (latest_price - entry_price) * position_size
            capital += position_size * latest_price + pnl
            position = None
            position_size = 0
            side = "SELL"

        # Log trade
        if side:
            with open(CSV_FILE, mode="a", newline="") as file:
                writer = csv.writer(file)
                writer.writerow([
                    datetime.utcnow().isoformat(),
                    SYMBOL,
                    side,
                    latest_price,
                    position_size if position_size else "",
                    round(pnl, 2),
                    round(capital, 2)
                ])
            print(f"[{datetime.utcnow()}] {side} {SYMBOL} @ {latest_price} | Balance: {round(capital,2)} USDT")

        # Wait for next update
        time.sleep(60)

except KeyboardInterrupt:
    print("\n🛑 Stopped trading.")
    print(f"Final balance: {round(capital, 2)} USDT")
