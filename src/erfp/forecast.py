"""Demand forecasting: on-the-books, booking curves, pickup and time-series methods,
monthly cancel-rate forecasts, seasonal recalibration, weekly and forward forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from erfp.config import get_logger, load_config

_log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _season_map() -> dict[int, str]:
    """Return arrival-month -> season from config.engineered.seasons."""
    out: dict[int, str] = {}
    for season, months in load_config()["engineered"]["seasons"].items():
        for m in months:
            out[int(m)] = str(season)
    return out


def capacity_map() -> dict[str, int]:
    """Return {hotel: capacity rooms} from the prepare stage's capacity sheet."""
    from erfp.config import resolve
    cfg = load_config()
    cap = pd.read_csv(resolve(cfg["paths"]["sheets"]) / "capacity.csv")
    return {str(r["hotel"]): int(r["est_rooms"]) for _, r in cap.iterrows()}


# ---------------------------------------------------------------------------
# On the books
# ---------------------------------------------------------------------------

def on_the_books(df: pd.DataFrame, leads: list[int]) -> pd.DataFrame:
    """Return one row per hotel x night in the occupancy window with final and otb_<L> per lead.

    For night n and lead L the as-of day is n - L. A booking covering night n is on the books
    at the as-of day if it was made by then (booking_date <= n-L) and had not been cancelled by
    then. reservation_status_date is the cancellation date; it is banned as a *model feature*
    (columns.leakage) but is used correctly here to reconstruct what the hotel knew on each past
    day — we count only cancellations dated on or before the as-of day. final(n) = otb_0(n) =
    stayed rooms (a no-show or a booking cancelled on/before the night is not counted).
    """
    from erfp.occupancy import expand_nights
    cfg = load_config()
    win_start = np.datetime64(pd.Timestamp(cfg["occupancy"]["window_start"]), "D")
    win_end = np.datetime64(pd.Timestamp(cfg["occupancy"]["window_end"]), "D")

    src = df[df["total_nights"] > 0].copy()
    src["cancel_date"] = src["reservation_status_date"].where(src["is_canceled"] == 1)
    exp = expand_nights(src, stayed_only=False, extra_cols=["booking_date", "cancel_date"])

    night = exp["date"].to_numpy("datetime64[D]")
    in_win = (night >= win_start) & (night <= win_end)
    exp, night = exp.loc[in_win], night[in_win]
    bdate = exp["booking_date"].to_numpy("datetime64[D]")
    cdate = exp["cancel_date"].to_numpy("datetime64[D]")      # NaT where the booking stayed
    cancelled = ~np.isnat(cdate)

    agg = pd.DataFrame({"hotel": exp["hotel"].to_numpy(), "night": night})
    for L in [0] + list(leads):
        asof = night - np.timedelta64(L, "D")
        on_books = (bdate <= asof) & ~(cancelled & (cdate <= asof))
        agg["final" if L == 0 else f"otb_{L}"] = on_books.astype(int)

    g = agg.groupby(["hotel", "night"], observed=True).sum().reset_index()

    # Complete hotel x night grid so empty nights are explicit zeros
    hotels = sorted(g["hotel"].unique())
    all_nights = pd.date_range(pd.Timestamp(win_start), pd.Timestamp(win_end), freq="D")
    grid = pd.MultiIndex.from_product([hotels, all_nights], names=["hotel", "night"]).to_frame(index=False)
    out = grid.merge(g, on=["hotel", "night"], how="left").fillna(0)

    count_cols = ["final"] + [f"otb_{L}" for L in leads]
    out[count_cols] = out[count_cols].astype(int)
    out = out.rename(columns={"night": "date"})
    smap = _season_map()
    out["season"] = out["date"].dt.month.map(smap).astype(str)
    out["weekday"] = out["date"].dt.day_of_week
    out["year"] = out["date"].dt.year
    _log.info("on_the_books: %d hotel-night rows, leads=%s", len(out), leads)
    return out


def booking_curve(otb: pd.DataFrame, leads: list[int], by: list[str]) -> pd.DataFrame:
    """Return mean otb_L / final (and mean pickup) per lead and group (e.g. hotel, season)."""
    rows = []
    for L in leads:
        d = otb[otb["final"] > 0].copy()
        d["lead"] = L
        d["share"] = d[f"otb_{L}"] / d["final"]
        d["pickup"] = d["final"] - d[f"otb_{L}"]
        rows.append(d[by + ["lead", "share", "pickup"]])
    long = pd.concat(rows, ignore_index=True)
    out = (long.groupby(by + ["lead"], observed=True)
           .agg(mean_share=("share", "mean"), mean_pickup=("pickup", "mean"),
                n=("share", "size"))
           .reset_index())
    return out


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score(actual, forecast) -> dict:
    """Return MAE, RMSE, WAPE (sum|e|/sum actual), bias (mean e) and n, ignoring missing forecasts."""
    a = np.asarray(actual, dtype=float)
    f = np.asarray(forecast, dtype=float)
    ok = ~np.isnan(a) & ~np.isnan(f)
    a, f = a[ok], f[ok]
    if len(a) == 0:
        return {"mae": np.nan, "rmse": np.nan, "wape": np.nan, "bias": np.nan, "n": 0}
    e = f - a
    denom = np.abs(a).sum()
    return {
        "mae": float(np.abs(e).mean()),
        "rmse": float(np.sqrt((e ** 2).mean())),
        "wape": float(np.abs(e).sum() / denom) if denom > 0 else np.nan,
        "bias": float(e.mean()),
        "n": int(len(a)),
    }


# ---------------------------------------------------------------------------
# Booking-method forecasts
# ---------------------------------------------------------------------------

def booking_forecasts(otb: pd.DataFrame, lead: int, fit_end, start, end,
                      capacity: dict) -> pd.DataFrame:
    """Return booking-method forecasts for target nights in [start, end] made `lead` days ahead.

    Columns: hotel, date, actual, otb_only, seasonal_naive, additive_pickup,
    multiplicative_pickup, seasonal_pickup, pickup_regression (all clipped to [0, capacity]).
    Fitted pickup-regression coefficients per hotel are attached in .attrs["coefficients"].
    """
    cfg = load_config()["forecast"]
    N = cfg["pickup_history_weeks"]
    lag = cfg["last_year_lag_days"]
    clip = cfg["clip_to_capacity"]
    fit_end, start, end = map(pd.Timestamp, (fit_end, start, end))
    otb_col = f"otb_{lead}"
    k = int(np.ceil(lead / 7))        # same-weekday weeks between the night and its as-of day
    out_rows, coef_rows = [], []

    for hotel, d in otb.groupby("hotel", observed=True):
        d = d.sort_values("date").reset_index(drop=True)
        cap = capacity.get(str(hotel), np.inf)
        otb_L = d[otb_col].astype(float)
        final = d["final"].astype(float)

        # Same-weekday rolling pickup/ratios realized by the as-of day (shift by k weeks)
        d["_pickup"] = final - otb_L
        add_pick = d.groupby("weekday")["_pickup"].transform(lambda s: s.rolling(N).mean().shift(k))
        sum_final = d.groupby("weekday")["final"].transform(lambda s: s.rolling(N).sum().shift(k))
        d["_otbL"] = otb_L
        sum_otb = d.groupby("weekday")["_otbL"].transform(lambda s: s.rolling(N).sum().shift(k))
        ratio = np.where(sum_otb.to_numpy() > 0, sum_final.to_numpy() / sum_otb.to_numpy(), 1.0)

        # Last-year (364-day) values
        lu_final = d.set_index("date")["final"]
        lu_otb = d.set_index("date")[otb_col]
        date_ly = d["date"] - pd.Timedelta(days=lag)
        final_ly = date_ly.map(lu_final).to_numpy(dtype=float)
        otb_ly = date_ly.map(lu_otb).to_numpy(dtype=float)
        pickup_ly = final_ly - otb_ly

        # Pickup regression: final ~ otb_L + final_ly + weekday dummies (fit on <= fit_end)
        dummies = pd.get_dummies(d["weekday"], prefix="wd")
        for c in [f"wd_{i}" for i in range(7)]:
            if c not in dummies:
                dummies[c] = 0
        dummy_cols = [f"wd_{i}" for i in range(1, 7)]
        design = np.column_stack([
            np.ones(len(d)), otb_L.to_numpy(), final_ly,
            dummies[dummy_cols].to_numpy(dtype=float),
        ])
        fit_mask = (d["date"] <= fit_end).to_numpy() & ~np.isnan(final_ly)
        reg_pred = np.full(len(d), np.nan)
        if fit_mask.sum() >= len(dummy_cols) + 3:
            beta, *_ = np.linalg.lstsq(design[fit_mask], final.to_numpy()[fit_mask], rcond=None)
            valid = ~np.isnan(design).any(axis=1)
            reg_pred[valid] = design[valid] @ beta
            names = ["intercept", otb_col, "final_ly"] + dummy_cols
            coef_rows.append({"hotel": hotel, "lead": lead,
                              **{n: float(b) for n, b in zip(names, beta)}})

        fc = pd.DataFrame({
            "hotel": hotel, "date": d["date"], "actual": final.to_numpy(),
            "otb_only": otb_L.to_numpy(),
            "seasonal_naive": final_ly,
            "additive_pickup": otb_L.to_numpy() + add_pick.to_numpy(),
            "multiplicative_pickup": otb_L.to_numpy() * ratio,
            "seasonal_pickup": otb_L.to_numpy() + pickup_ly,
            "pickup_regression": reg_pred,
        })
        method_cols = ["otb_only", "seasonal_naive", "additive_pickup",
                       "multiplicative_pickup", "seasonal_pickup", "pickup_regression"]
        if clip:
            for c in method_cols:
                fc[c] = fc[c].clip(lower=0, upper=cap)
        out_rows.append(fc[(fc["date"] >= start) & (fc["date"] <= end)])

    out = pd.concat(out_rows, ignore_index=True)
    out.attrs["coefficients"] = coef_rows
    return out


# ---------------------------------------------------------------------------
# Time-series forecasts
# ---------------------------------------------------------------------------

def _fourier_terms(dates: pd.DatetimeIndex, k: int, period: float = 365.25) -> np.ndarray:
    """Return annual Fourier sin/cos features for the given dates."""
    t = dates.day_of_year.to_numpy(dtype=float)
    cols = []
    for i in range(1, k + 1):
        cols.append(np.sin(2 * np.pi * i * t / period))
        cols.append(np.cos(2 * np.pi * i * t / period))
    return np.column_stack(cols)


def ts_forecasts(series: pd.Series, fit_end, start, end, methods: list[str],
                 sarimax_maxiter: int | None = None) -> pd.DataFrame:
    """Fixed-origin time-series forecasts for nights in [start, end]; point + 80% interval where available."""
    import time
    cfg = load_config()["forecast"]
    fit_end, start, end = map(pd.Timestamp, (fit_end, start, end))
    series = series.sort_index()
    fit = series[series.index <= fit_end]
    horizon = pd.date_range(fit_end + pd.Timedelta(days=1), end, freq="D")
    rows = []

    def _emit(method, idx, mean, lower=None, upper=None, secs=0.0):
        r = pd.DataFrame({"date": idx, "method": method, "forecast": np.asarray(mean, dtype=float)})
        r["lower"] = np.asarray(lower, dtype=float) if lower is not None else np.nan
        r["upper"] = np.asarray(upper, dtype=float) if upper is not None else np.nan
        r["fit_seconds"] = round(secs, 3)
        rows.append(r)

    if "seasonal_naive" in methods:
        lag = cfg["last_year_lag_days"]
        vals = series.reindex(horizon - pd.Timedelta(days=lag)).to_numpy()
        _emit("seasonal_naive", horizon, vals)

    if "holt_winters" in methods:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        hw = cfg["holt_winters"]
        t0 = time.perf_counter()
        res = ExponentialSmoothing(
            fit, trend=hw["trend"], damped_trend=hw["damped_trend"],
            seasonal=hw["seasonal"], seasonal_periods=hw["seasonal_periods"],
        ).fit()
        fc = res.forecast(len(horizon))
        _emit("holt_winters", horizon, fc.to_numpy(), secs=time.perf_counter() - t0)

    if "sarimax_fourier" in methods:
        import statsmodels.api as sm
        sx = cfg["sarimax"]
        maxiter = sarimax_maxiter if sarimax_maxiter is not None else sx["maxiter"]
        kf = sx["fourier_terms"]
        t0 = time.perf_counter()
        try:
            exog_fit = _fourier_terms(fit.index, kf)
            exog_fc = _fourier_terms(horizon, kf)
            mod = sm.tsa.SARIMAX(
                fit, order=tuple(sx["order"]), seasonal_order=tuple(sx["seasonal_order"]),
                exog=exog_fit, enforce_stationarity=False, enforce_invertibility=False,
            )
            res = mod.fit(disp=False, maxiter=maxiter)
            pred = res.get_forecast(steps=len(horizon), exog=exog_fc)
            ci = pred.conf_int(alpha=0.2)
            _emit("sarimax_fourier", horizon, pred.predicted_mean.to_numpy(),
                  np.asarray(ci)[:, 0], np.asarray(ci)[:, 1], time.perf_counter() - t0)
        except Exception as exc:
            _log.warning("SARIMAX failed: %s", exc)

    if "prophet" in methods:
        t0 = time.perf_counter()
        try:
            from prophet import Prophet
            import logging as _lg
            _lg.getLogger("cmdstanpy").setLevel(_lg.ERROR)
            pc = cfg["prophet"]
            m = Prophet(yearly_seasonality=pc["yearly_seasonality"],
                        weekly_seasonality=pc["weekly_seasonality"],
                        daily_seasonality=pc["daily_seasonality"],
                        interval_width=pc["interval_width"])
            m.fit(pd.DataFrame({"ds": fit.index, "y": fit.to_numpy()}))
            pf = m.predict(pd.DataFrame({"ds": horizon}))
            _emit("prophet", horizon, pf["yhat"].to_numpy(),
                  pf["yhat_lower"].to_numpy(), pf["yhat_upper"].to_numpy(),
                  time.perf_counter() - t0)
        except Exception as exc:
            _log.warning("Prophet skipped: %s", exc)

    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["date", "method", "forecast", "lower", "upper", "fit_seconds"])
    return out[(out["date"] >= start) & (out["date"] <= end)]


# ---------------------------------------------------------------------------
# Monthly cancellation-rate forecasts
# ---------------------------------------------------------------------------

def monthly_cancel_rates(df: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Return per hotel x arrival month: actual cancel rate, bookings and mean calibrated probability."""
    m = df[["booking_id", "hotel", "arrival_date", "is_canceled"]].merge(
        predictions[["booking_id", "p_cal"]], on="booking_id", how="left")
    m["month"] = m["arrival_date"].dt.to_period("M").astype(str)
    out = (m.groupby(["hotel", "month"], observed=True)
           .agg(cancel_rate=("is_canceled", "mean"),
                bookings=("is_canceled", "size"),
                mean_p=("p_cal", "mean"))
           .reset_index())
    return out


def cancel_rate_forecasts(monthly: pd.DataFrame, horizons, origins, methods,
                          trend_window) -> pd.DataFrame:
    """For every target month and horizon h, forecast the rate using only months <= target - h."""
    start = pd.Period(origins["start"], "M")
    end = pd.Period(origins["end"], "M")
    targets = pd.period_range(start, end, freq="M")
    rows = []
    for hotel, g in monthly.groupby("hotel", observed=True):
        rate = {pd.Period(r.month, "M"): r.cancel_rate for r in g.itertuples()}
        meanp = {pd.Period(r.month, "M"): r.mean_p for r in g.itertuples()}
        for target in targets:
            if target not in rate:
                continue
            actual = rate[target]
            for h in horizons:
                cutoff = target - h
                known = [m for m in rate if m <= cutoff]
                for method in methods:
                    fc = np.nan
                    if method == "model_mean":
                        fc = meanp.get(target, np.nan)      # model's own monthly average
                    elif method == "last_month":
                        if known:
                            fc = rate[max(known)]
                    elif method == "seasonal_naive":
                        fc = rate.get(target - 12, np.nan)
                    elif method == "seasonal_trend":
                        base = rate.get(target - 12, np.nan)
                        recent = [rate[cutoff - i] for i in range(trend_window)
                                  if (cutoff - i) in rate]
                        year_ago = [rate[cutoff - i - 12] for i in range(trend_window)
                                    if (cutoff - i - 12) in rate]
                        if not np.isnan(base) and recent and year_ago and sum(year_ago) > 0:
                            fc = base * (sum(recent) / sum(year_ago))
                    rows.append({"hotel": hotel, "target_month": str(target),
                                 "horizon": h, "method": method,
                                 "forecast": fc, "actual": actual})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Seasonal recalibration
# ---------------------------------------------------------------------------

def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def recalibrate(p: np.ndarray, groups: pd.Series, target_by_group: pd.Series,
                weight: float) -> np.ndarray:
    """Shift probabilities on the logit scale, per group, so each group's mean equals
    mean(p) + weight * (target - mean(p)). Root-finds the shift (brentq); ranking is preserved."""
    from scipy.optimize import brentq
    p = np.asarray(p, dtype=float)
    groups = pd.Series(np.asarray(groups)).reset_index(drop=True)
    out = p.copy()
    for g, idx in groups.groupby(groups).groups.items():
        sel = np.asarray(idx, dtype=int)
        base = p[sel]
        cur_mean = base.mean()
        if g not in target_by_group.index or pd.isna(target_by_group[g]):
            continue
        target_mean = cur_mean + weight * (float(target_by_group[g]) - cur_mean)
        target_mean = float(np.clip(target_mean, 1e-6, 1 - 1e-6))
        if abs(target_mean - cur_mean) < 1e-12:
            continue
        lg = _logit(base)

        def gap(delta):
            return _sigmoid(lg + delta).mean() - target_mean

        try:
            delta = brentq(gap, -20, 20, xtol=1e-10)
        except ValueError:
            delta = -20.0 if gap(0) > 0 else 20.0     # target beyond reach -> clamp
        out[sel] = _sigmoid(lg + delta)
    return np.clip(out, 1e-6, 1 - 1e-6)


def nightly_cancel_check(df: pd.DataFrame, p: np.ndarray, mask) -> pd.DataFrame:
    """Return per hotel x night: expected cancelled rooms (sum of p over covering bookings) and actual."""
    from erfp.occupancy import expand_nights
    sub = df.loc[mask].copy()
    sub["p"] = np.asarray(p)[np.asarray(mask)]
    exp = expand_nights(sub, stayed_only=False, extra_cols=["p"])
    out = (exp.groupby(["hotel", "date"], observed=True)
           .agg(expected=("p", "sum"), actual=("is_canceled", "sum"))
           .reset_index())
    return out


# ---------------------------------------------------------------------------
# Weekly demand and forward forecast
# ---------------------------------------------------------------------------

def _week_start(dates: pd.Series) -> pd.Series:
    """Return the Monday of each date's week (Mon-Sun weeks)."""
    dates = pd.to_datetime(dates)
    return dates - pd.to_timedelta(dates.dt.day_of_week, unit="D")


def weekly_demand(forecast_nights: pd.DataFrame, actual: pd.DataFrame,
                  capacity: dict) -> pd.DataFrame:
    """Return per hotel x week (Mon-Sun): forecast and actual room-nights, capacity room-nights,
    and forecast occupancy. The weekly forecast is the sum of the nightly forecasts."""
    f = forecast_nights.copy()
    f["week_start"] = _week_start(f["date"])
    a = actual.copy()
    a["week_start"] = _week_start(a["date"])
    fw = (f.groupby(["hotel", "week_start"], observed=True)
          .agg(forecast_room_nights=("forecast", "sum"), nights=("date", "size")).reset_index())
    aw = (a.groupby(["hotel", "week_start"], observed=True)
          .agg(actual_room_nights=("actual", "sum")).reset_index())
    out = fw.merge(aw, on=["hotel", "week_start"], how="left")
    out["capacity_room_nights"] = out.apply(
        lambda r: capacity.get(str(r["hotel"]), np.nan) * r["nights"], axis=1)
    out["forecast_occupancy"] = out["forecast_room_nights"] / out["capacity_room_nights"]
    return out.sort_values(["hotel", "week_start"]).reset_index(drop=True)


def forward_forecast(series: pd.Series, start, weeks: int, method: str,
                     capacity: float | None = None) -> pd.DataFrame:
    """Return daily and weekly forecasts with 80% intervals beyond the data end (no OTB there).

    When forecast.clip_to_capacity is true and a capacity is given, the point forecast and both
    interval bounds are clipped to [0, capacity] per night (the weekly rows sum the clipped nights).
    """
    start = pd.Timestamp(start)
    end = start + pd.Timedelta(days=weeks * 7 - 1)
    fit_end = series.index.max()
    daily = ts_forecasts(series, fit_end, start, end, [method])
    daily = daily[["date", "forecast", "lower", "upper"]].copy()
    if load_config()["forecast"]["clip_to_capacity"] and capacity is not None:
        for c in ["forecast", "lower", "upper"]:
            daily[c] = daily[c].clip(lower=0, upper=capacity)
    daily["freq"] = "daily"

    d = daily.copy()
    d["week_start"] = _week_start(d["date"])
    weekly = (d.groupby("week_start", observed=True)
              .agg(forecast=("forecast", "sum"), lower=("lower", "sum"),
                   upper=("upper", "sum")).reset_index()
              .rename(columns={"week_start": "date"}))
    weekly["freq"] = "weekly"
    return pd.concat([daily, weekly], ignore_index=True)
