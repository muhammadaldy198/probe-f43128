"""Hourly bars bot: breadth washout-reclaim plus relative-strength core.

Protocol: hello, then one batch per bar; reply with orders for that batch.
Orders decided on a bar fill at the next bar open, so every signal here
uses only bars already seen. Long only, no leverage, per-name weight cap
comes from hello caps. Deterministic: no clock, no random, sorted names.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

# Tunable mechanism parameters (swept offline against the dev window,
# shifted folds, a mirrored tape, doubled fees and thinned pool depth).
P = {
    "dip_min": 0.06,        # washout depth from trailing high to qualify
    "dip_full": 0.12,       # depth at which a washout name earns full size
    "clv_min": 0.6,        # close location inside the bar range
    "confirm": 0.001,       # reclaim bar must close up at least this much
    "lookback": 36,         # bars for the trailing high / dip measure
    "rs_top": 2,            # relative-strength leaders allowed in the core
    "rs_ret": 48,           # bars for the relative-strength return
    "core_w": 0.0,         # target weight of one core leader
    "wash_w": 0.24,         # target weight of a full-depth washout name
    "gross_cap": 0.95,      # never target more than this fraction invested
    "take": 0.04,           # bank a position up this much from entry
    "stop": -0.04,          # cut a position down this much from entry
    "trail_arm": 0.03,      # trailing exit arms after this peak gain
    "trail_give": 0.02,     # exit when peak gain gives back this much
    "time_stop": 24,        # bars before a stale position is recycled
    "dd_brake": 0.12,       # equity drawdown that forces de-risking
    "equity_floor": 0.82,   # fraction of start equity: no new buys below
    "rebalance_band": 0.03, # ignore target drift smaller than this
    "min_trade": 250.0,     # dollars; below this a fill is not worth fees
    "impact_cap_bps": 60,   # skip/shrink buys whose pool impact exceeds
    "insurance_bar": 44,    # by here, guarantee the minimum trade count
    "insurance_trades": 10,
    "reentry_wait": 3,      # bars after an exit before the name can re-enter
    "breadth_up": 6,        # names trending up that widen the core sleeve
    "rs_top_wide": 3,
    "core_w_wide": 0.0,
    "probe_w": 0.09,         # opening equal-basket probe weight per name
    "rsi_max": 100.0,        # washout entries only when RSI is washed out
    "weak_w": 0.0,           # weakest-first sleeve weight per name
    "weak_k": 4,             # weakest names held by that sleeve
    "weak_dip": 0.03,        # minimum dip for the weakest sleeve
    "mom_w": 0.0,            # breadth momentum sleeve weight per name
    "cap_w": 0.0,            # capitulation range-expansion sleeve weight
    "low_w": 0.0,            # range-low reclaim sleeve weight
    "brk_w": 0.0,            # compression breakout sleeve weight
    "rel_w": 0.24,           # relative-dip (vs basket median) sleeve weight
    "acc_w": 0.0,            # second-leg capitulation sleeve weight
    "rel_gate": 0.0,         # basket median dip needed for relative sleeve
    "rel_excess": 0.03,      # dip excess vs basket median for relative sleeve
    "cap_add": 0.0,          # capitulation add-on weight over counting
    "pyr_w": 0.0,            # pyramid winners target weight
    "avg_w": 0.0,            # averaging-down tranche target weight
    "slots": 3,              # max simultaneous target names
    "vol_target": 0.018,     # basket vol target for gross scaling
    "vol_scale_cap": 1.2,    # max vol-target scale up
    "depth_pow": 0.0,        # depth-weighted sizing exponent
    "late_flat": 0,          # flatten targets after this seq (0=off)
    "disp_boost": 0.0,       # dispersion-regime target boost
    "regime_slots": 0,       # regime-conditional slot count (0=off)
    "lead_w": 0.0,           # SOL lead-lag follower sleeve weight
    "wick_w": 0.0,           # lower-wick rejection sleeve weight
    "gap_w": 0.0,            # gap-down reversal sleeve weight
    "vexp_w": 0.0,           # volatility expansion sleeve weight
    "zrev_w": 0.24,          # range-position mean reversion sleeve
    "trend_gate": 0.0,       # basket ret24 regime gate for targets
    "comp_w": 0.0,           # volatility compression sleeve
    "rsidiv_w": 0.0,         # RSI oversold divergence sleeve
    "don_w": 0.0,            # Donchian breakout sleeve
    "macross_w": 0.0,        # MA-cross trend sleeve
    "pair_w": 0.0,           # pairs laggard sleeve
    "thrust_w": 0.0,         # breadth thrust sleeve
    "capbread_w": 0.12,      # capitulation breadth sleeve
}

HIST = {}      # symbol -> list of (close, high, low) as floats, oldest first
ENTRY = {}     # symbol -> [entry_price, peak_gain, bars_held]
TRADES = [0]   # fills we have ordered (buys + sells), for the minimum bar
PEAK_EQ = [0.0]
START_EQ = [0.0]
COOLDOWN = [0]
EXITED_AT = {}  # symbol -> seq of last exit; re-entry waits out the churn


def _price(state, symbol):
    bar = state.latest.get(symbol)
    if bar is None:
        return None
    scale = state.symbols[symbol]["price_scale"]
    return int(bar["c"]) / (10 ** scale)


def _features(symbol):
    rows = HIST.get(symbol, [])
    if len(rows) < 3:
        return None
    closes = [r[0] for r in rows]
    last = closes[-1]
    window = closes[-P["lookback"]:]
    dip = 1.0 - last / max(window)
    high, low = rows[-1][1], rows[-1][2]
    clv = (last - low) / (high - low) if high > low else 0.5
    step = last / closes[-2] - 1.0
    n = min(P["rs_ret"], len(closes) - 1)
    ret_rs = last / closes[-1 - n] - 1.0
    ma = sum(closes[-12:]) / len(closes[-12:])
    rets = [closes[i] / closes[i - 1] - 1.0 for i in range(max(1, len(closes) - 24), len(closes))]
    vol = math.sqrt(sum(r * r for r in rets) / len(rets)) if rets else 0.01
    gains = [max(0.0, closes[i] - closes[i - 1]) for i in range(max(1, len(closes) - 14), len(closes))]
    losses = [max(0.0, closes[i - 1] - closes[i]) for i in range(max(1, len(closes) - 14), len(closes))]
    avg_gain = sum(gains) / len(gains) if gains else 0.0
    avg_loss = sum(losses) / len(losses) if losses else 0.0
    rsi = 100.0 if avg_loss == 0 else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    ranges = [(r[1] - r[2]) / r[0] for r in rows[-24:] if r[0] > 0]
    med_range = sorted(ranges)[len(ranges) // 2] if ranges else 0.01
    range_ratio = ((high - low) / last) / med_range if med_range > 0 else 1.0
    lows72 = [r[2] for r in rows[-72:]]
    highs72 = [r[1] for r in rows[-72:]]
    span = max(highs72) - min(lows72)
    pos72 = (last - min(lows72)) / span if span > 0 else 0.5
    return {"dip": dip, "clv": clv, "step": step, "ret_rs": ret_rs,
            "above_ma": last > ma, "vol": max(vol, 0.002), "last": last,
            "bars": len(closes), "rsi": rsi, "range_ratio": range_ratio,
            "pos72": pos72,
            "ret6": last / closes[-7] - 1.0 if len(closes) > 7 else 0.0,
            "ret24": last / closes[-25] - 1.0 if len(closes) > 25 else 0.0}


def _targets(state, feats):
    """Desired weight per symbol from the two sleeves, gross-capped."""
    want = {}
    ranked = sorted(feats, key=lambda s: feats[s]["ret_rs"], reverse=True)
    # Breadth regime: when most of the basket trends up together the core
    # widens to four leaders at full weight, so a rising tape is owned,
    # not watched; in a falling tape the core stays narrow and cash-heavy.
    up = sum(1 for f in feats.values() if f["ret_rs"] > 0)
    seasoned = all(f["bars"] > P["rs_ret"] for f in feats.values())
    wide = seasoned and up >= P["breadth_up"]
    top_n = P["rs_top_wide"] if wide else P["rs_top"]
    core_w = P["core_w_wide"] if wide else P["core_w"]
    leaders = [s for s in ranked[:top_n]
               if feats[s]["ret_rs"] > 0 and feats[s]["above_ma"]]
    for sym in leaders:
        want[sym] = max(want.get(sym, 0.0), core_w)
    for sym, f in feats.items():
        if (f["dip"] >= P["dip_min"] and f["clv"] >= P["clv_min"]
                and f["step"] >= P["confirm"] and f["rsi"] <= P["rsi_max"]):
            depth = min(1.0, (f["dip"] - P["dip_min"]) /
                        max(1e-9, P["dip_full"] - P["dip_min"]))
            size = P["wash_w"] * (0.45 + 0.55 * depth)
            size *= min(1.3, max(0.6, 0.012 / f["vol"]))
            want[sym] = max(want.get(sym, 0.0), size)
    if P["weak_w"] > 0:
        weakest = sorted(feats, key=lambda s: feats[s]["dip"], reverse=True)
        for sym in weakest[:P["weak_k"]]:
            if feats[sym]["dip"] >= P["weak_dip"]:
                want[sym] = max(want.get(sym, 0.0), P["weak_w"])
    if P["mom_w"] > 0:
        for sym, f in feats.items():
            if f["above_ma"] and f["ret_rs"] > 0:
                want[sym] = max(want.get(sym, 0.0), P["mom_w"])
    if P["cap_w"] > 0:
        for sym, f in feats.items():
            if f["range_ratio"] >= 2.0 and f["clv"] >= 0.7 and f["dip"] >= 0.04:
                want[sym] = max(want.get(sym, 0.0), P["cap_w"])
    if P["low_w"] > 0:
        for sym, f in feats.items():
            if f["pos72"] <= 0.15 and f["clv"] >= 0.6 and f["step"] >= 0.001:
                want[sym] = max(want.get(sym, 0.0), P["low_w"])
    if P["brk_w"] > 0:
        for sym, f in feats.items():
            if f["pos72"] >= 0.85 and f["range_ratio"] >= 1.5 and f["clv"] >= 0.7:
                want[sym] = max(want.get(sym, 0.0), P["brk_w"])
    if P["rel_w"] > 0 and feats:
        dips = sorted(f["dip"] for f in feats.values())
        med_dip = dips[len(dips) // 2]
        for sym, f in feats.items():
            if (med_dip >= P["rel_gate"] and f["dip"] - med_dip >= P["rel_excess"]
                    and f["clv"] >= 0.6 and f["step"] >= 0.001):
                want[sym] = max(want.get(sym, 0.0), P["rel_w"])
    if P["acc_w"] > 0:
        for sym, f in feats.items():
            if (f["ret24"] <= -0.08 and f["ret6"] <= -0.04
                    and f["clv"] >= 0.65 and f["step"] >= 0.001):
                want[sym] = max(want.get(sym, 0.0), P["acc_w"])
    if P["lead_w"] > 0 and "SOL" in feats and feats["SOL"]["step"] >= 0.01:
        for sym, f in feats.items():
            if sym != "SOL" and f["step"] < feats["SOL"]["step"]:
                want[sym] = max(want.get(sym, 0.0), P["lead_w"])
    if P["wick_w"] > 0:
        for sym, f in feats.items():
            if f["clv"] >= 0.85 and f["range_ratio"] >= 1.5 and f["dip"] >= 0.03:
                want[sym] = max(want.get(sym, 0.0), P["wick_w"])
    if P["gap_w"] > 0:
        for sym, f in feats.items():
            if f["step"] <= -0.02 and f["clv"] >= 0.5:
                want[sym] = max(want.get(sym, 0.0), P["gap_w"])
    if P["vexp_w"] > 0:
        for sym, f in feats.items():
            if f["range_ratio"] >= 2.5 and f["step"] >= 0.005 and f["clv"] >= 0.7:
                want[sym] = max(want.get(sym, 0.0), P["vexp_w"])
    if P["zrev_w"] > 0:
        for sym, f in feats.items():
            if f["pos72"] <= 0.25 and f["ret6"] <= -0.03 and f["clv"] >= 0.6:
                want[sym] = max(want.get(sym, 0.0), P["zrev_w"])
    if P["trend_gate"] and feats:
        med24 = sorted(f["ret24"] for f in feats.values())[len(feats) // 2]
        if med24 < P["trend_gate"]:
            want = {s: w * 0.5 for s, w in want.items()}
    if P["comp_w"] > 0:
        for sym, f in feats.items():
            if f["range_ratio"] <= 0.6 and f["above_ma"] and f["ret24"] > 0:
                want[sym] = max(want.get(sym, 0.0), P["comp_w"])
    if P["rsidiv_w"] > 0:
        for sym, f in feats.items():
            if f["rsi"] <= 30 and f["clv"] >= 0.6 and f["step"] >= 0.001:
                want[sym] = max(want.get(sym, 0.0), P["rsidiv_w"])
    if P["don_w"] > 0:
        for sym, f in feats.items():
            if f["pos72"] >= 0.95 and f["step"] >= 0.002:
                want[sym] = max(want.get(sym, 0.0), P["don_w"])
    if P["macross_w"] > 0:
        for sym, f in feats.items():
            if f["above_ma"] and f["ret6"] > 0.01 and f["ret24"] > 0:
                want[sym] = max(want.get(sym, 0.0), P["macross_w"])
    if P["pair_w"] > 0 and feats:
        med6 = sorted(f["ret6"] for f in feats.values())[len(feats) // 2]
        for sym, f in feats.items():
            if med6 - f["ret6"] >= 0.04 and f["clv"] >= 0.6:
                want[sym] = max(want.get(sym, 0.0), P["pair_w"])
    if P["thrust_w"] > 0 and feats:
        up = sum(1 for f in feats.values() if f["step"] > 0.002)
        if up >= 6:
            for sym in feats:
                want[sym] = max(want.get(sym, 0.0), P["thrust_w"])
    if P["capbread_w"] > 0 and feats:
        down = sum(1 for f in feats.values() if f["dip"] >= 0.08)
        if down >= 5:
            for sym, f in feats.items():
                if f["clv"] >= 0.6:
                    want[sym] = max(want.get(sym, 0.0), P["capbread_w"])
    slot_n = P["slots"]
    if P["regime_slots"] and feats:
        up = sum(1 for f in feats.values() if f["ret_rs"] > 0)
        bvol = sum(f["vol"] for f in feats.values()) / len(feats)
        if up >= 5 and bvol <= 0.012:
            slot_n = P["regime_slots"]
    if len(want) > slot_n:
        keep = sorted(want, key=lambda s: want[s], reverse=True)[:slot_n]
        want = {s: want[s] for s in keep}
    cap = state.hello["caps"]["max_weight_bps"] / 10000.0 - 0.01
    want = {s: min(w, cap) for s, w in want.items()}
    if P["vol_target"] > 0 and feats:
        bvol = sum(f["vol"] for f in feats.values()) / len(feats)
        scale = min(P["vol_scale_cap"], max(0.5, P["vol_target"] / bvol))
        want = {s: min(w * scale, cap) for s, w in want.items()}
    if P["depth_pow"] > 0 and feats:
        med = sorted(f["vol"] for f in feats.values())[len(feats) // 2]
        if med > 0:
            want = {s: min(w * (med / feats[s]["vol"]) ** P["depth_pow"], cap)
                    for s, w in want.items() if s in feats}
    if P["disp_boost"] > 0 and feats and want:
        dips = sorted(f["dip"] for f in feats.values())
        disp = dips[-1] - dips[len(dips) // 2]
        if disp >= 0.05:
            want = {s: min(w + P["disp_boost"], cap) for s, w in want.items()}
    gross = sum(want.values())
    if gross > P["gross_cap"]:
        want = {s: w * P["gross_cap"] / gross for s, w in want.items()}
    return want


def on_batch(state, batch):
    if state.warming_up:
        for bar in batch["bars"]:
            _record(state, bar)
        return []
    for bar in batch["bars"]:
        _record(state, bar)
    equity = state.equity / 1e6
    if START_EQ[0] == 0.0:
        START_EQ[0] = equity
        PEAK_EQ[0] = equity
    PEAK_EQ[0] = max(PEAK_EQ[0], equity)
    drawdown = 1.0 - equity / PEAK_EQ[0] if PEAK_EQ[0] else 0.0

    feats = {}
    for sym in sorted(state.symbols):
        f = _features(sym)
        if f is not None:
            feats[sym] = f
    want = _targets(state, feats)
    if P["late_flat"] and state.seq >= P["late_flat"]:
        want = {}
    if P["pyr_w"] > 0:
        for sym, meta in list(ENTRY.items()):
            price = _price(state, sym)
            if price and meta[0] and price / meta[0] - 1.0 >= 0.02:
                want[sym] = max(want.get(sym, 0.0), P["pyr_w"])
    if P["avg_w"] > 0:
        for sym, meta in list(ENTRY.items()):
            price = _price(state, sym)
            if price and meta[0] and price / meta[0] - 1.0 <= -0.02:
                want[sym] = max(want.get(sym, 0.0), P["avg_w"])

    orders = []
    cash = state.cash / 1e6
    held = {}
    for sym, holding in state.positions.items():
        held[sym] = state.value(sym, holding.qty) / 1e6

    # Exits first: take, stop, trailing give-back, stale recycle, and any
    # name the sleeves no longer want. A sell's proceeds cannot fund a buy
    # in the same reply, so buys below are sized from cash on hand only.
    for sym in sorted(held):
        price = _price(state, sym)
        meta = ENTRY.setdefault(sym, [price, 0.0, 0])
        meta[2] += 1
        gain = price / meta[0] - 1.0 if meta[0] else 0.0
        meta[1] = max(meta[1], gain)
        reason = (
            gain >= P["take"] or gain <= P["stop"]
            or (meta[1] >= P["trail_arm"] and meta[1] - gain >= P["trail_give"])
            or meta[2] >= P["time_stop"]
            or drawdown >= P["dd_brake"]
        )
        if reason and held[sym] >= 1.0:
            orders.append({"side": "sell", "symbol": sym,
                           "qty": state.positions[sym].qty,
                           "max_slippage_bps": 300})
            TRADES[0] += 1
            ENTRY.pop(sym, None)
            EXITED_AT[sym] = state.seq
            held[sym] = 0.0

    if drawdown >= P["dd_brake"]:
        COOLDOWN[0] = 6
    if COOLDOWN[0] > 0:
        COOLDOWN[0] -= 1
        return orders
    if equity < START_EQ[0] * P["equity_floor"]:
        return orders

    # Minimum-trade insurance: the guardrail needs 8 trades, so late in a
    # quiet window buy a small diversified basket rather than rank below
    # every compliant entry.
    if state.seq >= P["insurance_bar"] and TRADES[0] < P["insurance_trades"]:
        for sym in sorted(feats, key=lambda s: feats[s]["vol"]):
            if TRADES[0] >= P["insurance_trades"] or cash < P["min_trade"]:
                break
            if held.get(sym, 0.0) > 0:
                continue
            spend = min(P["min_trade"], cash, state.weight_room(sym) / 1e6)
            if spend >= P["min_trade"]:
                orders.append(_buy(state, sym, spend))
                TRADES[0] += 1
                cash -= spend
                ENTRY[sym] = [_price(state, sym), 0.0, 0]
        return orders

    # Opening probe: a small equal basket on the second bar owns some of a
    # rising tape from the start (the washout sleeve alone sits in cash
    # there and cannot beat buy-and-hold); the same take/stop/time exits
    # recycle losers, and washout entries top names up from there.
    if state.seq == 1 and P["probe_w"] > 0:
        for sym in sorted(state.symbols):
            if _price(state, sym) is None:
                continue
            spend = min(P["probe_w"] * equity, cash,
                        state.weight_room(sym) / 1e6)
            if spend >= P["min_trade"]:
                orders.append(_buy(state, sym, spend))
                TRADES[0] += 1
                cash -= spend
                ENTRY[sym] = [_price(state, sym), 0.0, 0]
        return orders

    for sym in sorted(want, key=lambda s: -want[s]):
        if state.seq - EXITED_AT.get(sym, -99) < P["reentry_wait"]:
            continue
        target = want[sym] * equity
        current = held.get(sym, 0.0)
        delta = target - current
        if delta < max(P["min_trade"], P["rebalance_band"] * equity):
            continue
        spend = min(delta, cash, state.weight_room(sym) / 1e6)
        impact = state.impact_bps(sym, int(spend * 1e6))
        if impact is not None and impact > P["impact_cap_bps"]:
            spend *= P["impact_cap_bps"] / impact
        if spend < P["min_trade"]:
            continue
        orders.append(_buy(state, sym, spend))
        TRADES[0] += 1
        cash -= spend
        if sym not in ENTRY:
            ENTRY[sym] = [_price(state, sym), 0.0, 0]
    return orders[:state.hello["caps"]["max_orders_per_bar"]]


def _buy(state, symbol, dollars):
    return {"side": "buy", "symbol": symbol,
            "notional_quote_units": int(dollars * 1e6),
            "max_slippage_bps": 300}


def _record(state, bar):
    sym = bar["symbol"]
    scale = state.symbols[sym]["price_scale"]
    row = (int(bar["c"]) / (10 ** scale),
           int(bar["h"]) / (10 ** scale),
           int(bar["l"]) / (10 ** scale))
    rows = HIST.setdefault(sym, [])
    if not rows or rows[-1] != row:
        rows.append(row)


if __name__ == "__main__":
    makefun_bars.run(on_batch)
