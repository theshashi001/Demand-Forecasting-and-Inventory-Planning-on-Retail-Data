# ================================================================
#                   AUTO-ARIMA MODEL
# ================================================================

from pmdarima import auto_arima

def train_auto_arima(series, target_col=None):
    """
    series: 1D pandas Series
    """
    model = auto_arima(
        series,
        seasonal=False,
        trace=False,
        error_action="ignore",
        suppress_warnings=True,
        stepwise=True
    )
    return model


def predict_arima(model, periods=4):
    return model.predict(n_periods=periods)
