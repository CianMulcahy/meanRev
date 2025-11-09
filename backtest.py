import ccxt # type: ignore
import pandas as pd
import numpy as np
from itertools import product
import matplotlib.pyplot as plt
import ta  # type: ignore

exchange = ccxt.binance({
    'enableRateLimit': True,
})

def fetchOHLCV(symbol, timeframe, limit, since=None):
    if since:
        since = int(pd.Timestamp(since).timestamp() * 1000)  # convert to ms
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe, limit=limit, since=since)
    df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    return df

def fetchOhlcvRange(symbol, timeframe, start_time, end_time):
    limit = 1000
    timeframe_mins = int(timeframe[:-1]) * {'m':1, 'h':60, 'd':1440}[timeframe[-1]]  # convert timeframe to minutes
    
    start_ms = int(pd.Timestamp(start_time).timestamp() * 1000)
    end_ms = int(pd.Timestamp(end_time).timestamp() * 1000)
    
    all_ohlcv = []
    fetch_since = start_ms

    while True:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=fetch_since, limit=limit)
        if not ohlcv:
            break

        all_ohlcv.extend(ohlcv)

        last_timestamp = ohlcv[-1][0]

        fetch_since = last_timestamp + timeframe_mins * 60 * 1000

        if fetch_since >= end_ms:
            break

    df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')

    df = df[(df['timestamp'] >= pd.Timestamp(start_time)) & (df['timestamp'] <= pd.Timestamp(end_time))]

    df.reset_index(drop=True, inplace=True)
    return df

def addIndicators(df):
    df['EMA_5'] = df['close'].ewm(span=5).mean()
    df['EMA_20'] = df['close'].ewm(span=20).mean()
    df['RSI'] = ta.momentum.RSIIndicator(close=df['close'], window=14).rsi()
    df['ATR'] = ta.volatility.AverageTrueRange(high=df['high'], low=df['low'], close=df['close'], window=14).average_true_range()
    df['ATR_spike'] = df['ATR'] > df['ATR'].rolling(20).mean()  # ATR spike condition
    return df

def backtestStrategy(df, priceSpikeThreshold, volumeSpikeMultiplier, lookbackPeriod):
    position = False
    entryPrice = 0
    entryIndex = 0
    capital = 10000
    equity = capital
    maxHoldingPeriods = lookbackPeriod * 2
    trailingStopPct = 0.003
    takeProfitPct = 0.01
    stopLossPct = -0.005

    trades = 0
    returnsPerTrade = []
    equityCurve = []
    positionSize = 0
    highestPriceSinceEntry = 0

    for i in range(lookbackPeriod, len(df)):
        priceNow = df['close'].iloc[i]
        pricePrev = df['close'].iloc[i - lookbackPeriod]
        volumeNow = df['volume'].iloc[i]
        avgVolume = df['volume'].iloc[i - lookbackPeriod:i].mean()
        priceChange = (priceNow - pricePrev) / pricePrev

        ema5 = df['EMA_5'].iloc[i]
        ema20 = df['EMA_20'].iloc[i]
        ema5_prev = df['EMA_5'].iloc[i - 1]
        ema20_prev = df['EMA_20'].iloc[i - 1]
        rsi = df['RSI'].iloc[i]
        atr_spike = df['ATR_spike'].iloc[i]

        score = 0
        if priceChange > priceSpikeThreshold and volumeNow > volumeSpikeMultiplier * avgVolume:
            score += 1
        if ema5_prev < ema20_prev and ema5 > ema20:
            score += 1
        if rsi < 30:
            score += 1
        if atr_spike:
            score += 1

        allocationPct = 0
        if score == 2:
            allocationPct = 0.01
        elif score == 3:
            allocationPct = 0.02
        elif score == 4:
            allocationPct = 0.03

        if not position and allocationPct > 0:
            position = True
            entryPrice = priceNow
            entryIndex = i
            highestPriceSinceEntry = priceNow
            positionSize = equity * allocationPct
            trades += 1

        elif position:
            gainPct = (priceNow - entryPrice) / entryPrice
            holdingPeriod = i - entryIndex
            highestPriceSinceEntry = max(highestPriceSinceEntry, priceNow)
            trailingStop = (highestPriceSinceEntry - entryPrice) / entryPrice - trailingStopPct

            exitTrade = False

            if gainPct >= takeProfitPct:
                exitTrade = True
            elif gainPct <= stopLossPct:
                exitTrade = True
            elif rsi >= 70:
                exitTrade = True
            elif gainPct < trailingStop and highestPriceSinceEntry > entryPrice:
                exitTrade = True
            elif holdingPeriod >= maxHoldingPeriods:
                exitTrade = True

            if exitTrade:
                pnl = positionSize * gainPct
                equity += pnl
                returnsPerTrade.append(gainPct)
                equityCurve.append(equity)
                position = False
                positionSize = 0

    winningTrades = [r for r in returnsPerTrade if r > 0]
    losingTrades = [r for r in returnsPerTrade if r <= 0]

    numWins = len(winningTrades)
    numLosses = len(losingTrades)

    avgWin = np.mean(winningTrades) if winningTrades else 0
    avgLoss = np.mean(losingTrades) if losingTrades else 0
    winRate = (numWins / trades) * 100 if trades > 0 else 0
    profitFactor = -sum(winningTrades) / sum(losingTrades) if sum(losingTrades) != 0 else float('inf')

    equityCurve = np.cumsum(returnsPerTrade)
    peak = np.maximum.accumulate(equityCurve)
    drawdowns = (peak - equityCurve)
    maxDrawdown = np.max(drawdowns) if len(drawdowns) > 0 else 0

    print(f"Total Trades: {trades}")
    print(f"Wins: {numWins}, Losses: {numLosses}")
    print(f"Win Rate: {winRate:.2f}%")
    print(f"Average Win: {avgWin * 100:.2f}%")
    print(f"Average Loss: {avgLoss * 100:.2f}%")
    print(f"Profit Factor: {profitFactor:.2f}")
    print(f"Max Drawdown: {maxDrawdown * 100:.2f}%")

    return equity - capital, trades, returnsPerTrade, equityCurve

def optimizeParameters(df, trainSplit=0.7):
    trainSize = int(len(df) * trainSplit)
    trainDf = df.iloc[:trainSize]
    testDf = df.iloc[trainSize:]

    priceSpikeThresholds = np.arange(0.002, 0.01, 0.001)  # 0.2% to 1%
    volumeSpikeMultipliers = np.arange(1.1, 2.0, 0.1)     # 1.1x to 2.0x
    lookbackPeriods = [3, 5, 10, 15, 20]

    bestProfit = -np.inf
    bestParams = {}

    for priceSpikeThreshold, volumeSpikeMultiplier, lookbackPeriod in product(priceSpikeThresholds, volumeSpikeMultipliers, lookbackPeriods):
        profit, trades, _, _ = backtestStrategy(trainDf, priceSpikeThreshold, volumeSpikeMultiplier, lookbackPeriod)
        if profit > bestProfit and trades > 10:  # Avoid overfitting
            bestProfit = profit
            bestParams = {
                'priceSpikeThreshold': priceSpikeThreshold,
                'volumeSpikeMultiplier': volumeSpikeMultiplier,
                'lookbackPeriod': lookbackPeriod
            }

    print(f"Best Parameters Found: {bestParams}")
    return priceSpikeThreshold, volumeSpikeMultiplier, lookbackPeriod, testDf

symbol = 'ADA/USDT'
timeframe = '5m'
start_time = '2025-08-01 00:00:00'
end_time = '2025-08-08 23:59:59'

df = fetchOhlcvRange(symbol, timeframe, start_time, end_time)
df = addIndicators(df)
priceSpikeThreshold, volumeSpikeMultiplier, lookbackPeriod, testDf = optimizeParameters(df)
df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')

startTime = df['timestamp'].iloc[0]
endTime = df['timestamp'].iloc[-1]

print(f"Backtest timeframe: From {startTime} to {endTime}")

finalProfit, totalTrades, returnsPerTrade, equityCurve = backtestStrategy(testDf, priceSpikeThreshold, volumeSpikeMultiplier, lookbackPeriod)

print(f"Test Set Profit: {finalProfit*100:.2f}% over {totalTrades} trades.")

# Cumulative Profit Curve
cumulativeReturns = np.cumsum(returnsPerTrade)

plt.figure(figsize=(12, 6))

plt.subplot(2, 1, 1)
plt.plot(cumulativeReturns, label='Cumulative Profit')
plt.title('Cumulative Profit Over Trades')
plt.xlabel('Trade Number')
plt.ylabel('Cumulative Return')
plt.grid()
plt.legend()

# Histogram of Trade Returns
plt.subplot(2, 1, 2)
plt.hist(np.array(returnsPerTrade) * 100, bins=30, color='orange', edgecolor='black')
plt.title('Distribution of Returns per Trade')
plt.xlabel('Return (%)')
plt.ylabel('Frequency')
plt.grid()

plt.tight_layout()
plt.show()
