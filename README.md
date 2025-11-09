# Mean Reversion Straegy

Basic Mean reversion strategy for medium volatility cryptocurrencies. Uses machine learning through a grid search over backtested data to fit input parameters for thresholds to enter a position and capital allocation. Basically enters a position based on fitted RSI threshold, a crossover in EMA5 and EMA20 of token and a change in price and volume differing from parameters found in the grid search. Strategy achieved ~900% ROI on 'ADA/USDT' token on 5m candles over 2022-08-15 to 2022-09-15, though ROI varies widely.
