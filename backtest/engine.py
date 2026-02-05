def backtest(returns):
    equity = 1.0
    curve = []

    for r in returns:
        equity *= (1 + r)
        curve.append(equity)

    return curve
