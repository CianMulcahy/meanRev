import numpy as np 
import ta #type: ignore
from itertools import product

def addIndicators(df):
    df['EMA_5'] = df['close'].ewm(span=5).mean()
    df['EMA_20'] = df['close'].ewm(span=20).mean()
    df['RSI'] = ta.momentum.RSIIndicator(close=df['close'], window=14).rsi()
    df['ATR'] = ta.volatility.AverageTrueRange(high=df['high'], low=df['low'], close=df['close'], window=14).average_true_range()
    df['ATR_spike'] = df['ATR'] > df['ATR'].rolling(20).mean()  # ATR spike condition
    return df

# Backtesting function
def algo(df, priceSpikeThreshold, volumeSpikeMultiplier, lookbackPeriod):
    position = False
    entryPrice = 0
    entryIndex = 0
    capital = 10000  # Starting capital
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

        # Capital allocation based on signal strength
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

            # Exit Conditions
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

    # Max Drawdown
    equityCurve = np.cumsum(returnsPerTrade)
    peak = np.maximum.accumulate(equityCurve)
    drawdowns = (peak - equityCurve)
    maxDrawdown = np.max(drawdowns) if len(drawdowns) > 0 else 0

    # Print results
    print(f"Total Trades: {trades}")
    print(f"Wins: {numWins}, Losses: {numLosses}")
    print(f"Win Rate: {winRate:.2f}%")
    print(f"Average Win: {avgWin * 100:.2f}%")
    print(f"Average Loss: {avgLoss * 100:.2f}%")
    print(f"Profit Factor: {profitFactor:.2f}")
    print(f"Max Drawdown: {maxDrawdown * 100:.2f}%")

    return equity - capital, trades, returnsPerTrade, equityCurve

# Parameter Optimization (Grid Search)
def optimizeParameters(df, trainSplit=0.7):
    trainSize = int(len(df) * trainSplit)
    trainDf = df.iloc[:trainSize]
    testDf = df.iloc[trainSize:]

    # Parameter grids
    priceSpikeThresholds = np.arange(0.002, 0.01, 0.001)  # 0.2% to 1%
    volumeSpikeMultipliers = np.arange(1.1, 2.0, 0.1)     # 1.1x to 2.0x
    lookbackPeriods = [3, 5, 10, 15, 20]

    bestProfit = -np.inf
    bestParams = {}

    for priceSpikeThreshold, volumeSpikeMultiplier, lookbackPeriod in product(priceSpikeThresholds, volumeSpikeMultipliers, lookbackPeriods):
        profit, trades, _, _ = algo   (trainDf, priceSpikeThreshold, volumeSpikeMultiplier, lookbackPeriod)
        if profit > bestProfit and trades > 10:  # Avoid overfitting on tiny trade counts
            bestProfit = profit
            bestParams = {
                'priceSpikeThreshold': priceSpikeThreshold,
                'volumeSpikeMultiplier': volumeSpikeMultiplier,
                'lookbackPeriod': lookbackPeriod
            }

    print(f"Best Parameters Found: {bestParams}")
    return priceSpikeThreshold, volumeSpikeMultiplier, lookbackPeriod, testDf


def get_signal(df, priceSpikeThreshold, volumeSpikeMultiplier, lookbackPeriod):
    """
    Returns the trading signal ("BUY", "SELL", or "HOLD") based on the most recent candle.
    """
    if len(df) < lookbackPeriod + 1:
        return "HOLD"  # Not enough data

    # Use the latest candle
    i = len(df) - 1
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

    # Score logic (same as backtest)
    score = 0
    if priceChange > priceSpikeThreshold and volumeNow > volumeSpikeMultiplier * avgVolume:
        score += 1
    if ema5_prev < ema20_prev and ema5 > ema20:
        score += 1
    if rsi < 30:
        score += 1
    if atr_spike:
        score += 1

    # Convert score to signal
    if score >= 2:
        return "BUY"
    elif rsi >= 70:
        return "SELL"
    else:
        return "HOLD"