"""SP2L live scanner for the hourly journal task.
Usage: python3 sp2l_live.py <hours_back> <outdir>
Reads https://raw.githubusercontent.com/goldbotcl/gold-data/xau/xau_m1.json (Yahoo GC=F 1m, UTC),
builds M5, finds SP2L setups whose spike ended in the last <hours_back> hours, evaluates them on M1
(spread 0.30, stop slip 0.10, SL first), draws one annotated PNG per setup, writes setups.json.
Rules: spike >=3 bars HH+HL (or LH+LL), <=6 bars, >=1 P-GAP; limit at last spike bar low/high;
SL first spike bar; TP 1R; 2X at 50%; cancel after 3 bars w/o pullback; risk >= $1; trend = EMA60(M1).
"""
import sys, json, os, urllib.request
import numpy as np, pandas as pd

HOURS = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
OUT = sys.argv[2] if len(sys.argv) > 2 else "sp2l_out"
SRC = sys.argv[3] if len(sys.argv) > 3 else "https://raw.githubusercontent.com/goldbotcl/gold-data/xau/xau_m1.json"
SPREAD, SLIP, MAXLEN, MINR, WAIT = 0.30, 0.10, 6, 1.0, 3
os.makedirs(OUT, exist_ok=True)

if SRC.startswith("http"):
    j = json.load(urllib.request.urlopen(SRC, timeout=30))
else:
    j = json.load(open(SRC))
m1 = pd.DataFrame(j["m1"], columns=["t", "open", "high", "low", "close"]).drop_duplicates("t", keep="last")
m1["time"] = pd.to_datetime(m1.t, unit="s")
m1 = m1.set_index("time").sort_index()
m1["ema"] = m1.close.ewm(span=60, adjust=False).mean()
m5 = m1.resample("5min", label="left", closed="left").agg(
    {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
# drop the still-forming last M5 bar
now = pd.Timestamp(j["updated"], unit="s")
m5 = m5[m5.index + pd.Timedelta("5min") <= now]
O, H, L, C = (m5[c].values for c in ["open", "high", "low", "close"])
T = m5.index
t1 = m1.index; O1, H1, L1, C1, E1 = (m1[c].values for c in ["open", "high", "low", "close", "ema"])


def tehran(ts): return (ts.tz_localize("UTC").tz_convert("Asia/Tehran")).strftime("%a %H:%M")
def broker(ts): return (ts.tz_localize("UTC").tz_convert("America/New_York").tz_localize(None) + pd.Timedelta(hours=7)).strftime("%H:%M")


def spike(i, d):
    s = i
    while s - 1 >= 0 and (T[s] - T[s - 1]) == pd.Timedelta("5min") and (
        (d == 1 and L[s] > L[s - 1] and H[s] > H[s - 1]) or (d == -1 and H[s] < H[s - 1] and L[s] < L[s - 1])):
        s -= 1
    n = i - s + 1
    if n < 3 or n > MAXLEN: return None
    for k in range(s + 1, i):
        if (d == 1 and L[k + 1] > H[k - 1] and C[k] > O[k]) or (d == -1 and H[k + 1] < L[k - 1] and C[k] < O[k]):
            return s
    return None


def ema_at(i):
    j = t1.searchsorted(T[i] + pd.Timedelta("5min")) - 1
    return E1[j]


def simulate(d, entry, sl, start_time):
    R = abs(entry - sl); tp = entry + d * R; e2 = entry - d * 0.5 * R
    pos, j0 = [], None
    for j in range(t1.searchsorted(start_time), len(t1)):
        o, h, l = O1[j], H1[j], L1[j]; new = False
        if not pos:
            if (d == 1 and l + SPREAD <= entry) or (d == -1 and h >= entry):
                pos.append(entry); new = True; j0 = j
        if len(pos) == 1 and ((d == 1 and l + SPREAD <= e2) or (d == -1 and h >= e2)):
            pos.append(e2); new = True
        if pos:
            if (d == 1 and l <= sl) or (d == -1 and h + SPREAD >= sl):
                ex = sl - d * SLIP; return "SL", pos, ex, t1[j0], t1[j]
            if not new and ((d == 1 and h >= tp) or (d == -1 and l + SPREAD <= tp)):
                return "TP", pos, tp, t1[j0], t1[j]
    return ("OPEN" if pos else "WAIT"), pos, None, (t1[j0] if pos else None), None


setups, i = [], 2
cut = now - pd.Timedelta(hours=HOURS)
while i < len(O) - 0:
    got = None
    for d in (1, -1):
        s = spike(i, d)
        if s is not None: got = (d, s); break
    if not got: i += 1; continue
    d, s = got; k = i; waited = 0; sig = None
    while True:
        nb = k + 1 + waited
        if nb >= len(O): sig = "PENDING"; break
        entry = L[k] if d == 1 else H[k]
        ext = nb == k + 1 and ((d == 1 and L[nb] > L[k] and H[nb] > H[k]) or (d == -1 and H[nb] < H[k] and L[nb] < L[k]))
        touched = (d == 1 and L[nb] + SPREAD <= entry) or (d == -1 and H[nb] >= entry)
        if touched: sig = nb; break
        if ext:
            k = nb; waited = 0
            if k - s + 1 > MAXLEN: sig = "WIDE"; break
            continue
        waited += 1
        if waited >= WAIT: sig = "NOPB"; break
    entry = L[k] if d == 1 else H[k]; sl = L[s] if d == 1 else H[s]; R = abs(entry - sl)
    e = ema_at(k)
    trend = (d == 1 and entry > e) or (d == -1 and entry < e)
    endt = T[k] + pd.Timedelta("5min")
    if endt >= cut and R >= MINR and trend and sig != "WIDE":
        pre = slice(max(0, s - 6), s)
        size = abs(C[k] - O[s]) or 1e-9
        pre_ratio = (H[pre].max() - L[pre].min()) / size if s > 0 else None
        lb = slice(max(0, s - 36), s)
        bo36 = bool(H[k] > H[lb].max()) if d == 1 else bool(L[k] < L[lb].min())
        lo, hi = min(O[s], C[k]), max(O[s], C[k])
        res, pos, ex, tf, tx = ("CANCELLED", [], None, None, None) if sig == "NOPB" else simulate(d, entry, sl, endt)
        pnl = sum(d * (ex - p) / abs(p - sl) for p in pos) if ex is not None else None
        setups.append(dict(
            id=f"{T[k]:%Y%m%d-%H%M}", side="BUY" if d == 1 else "SELL", spike_bars=k - s + 1,
            end_tehran=tehran(endt), end_broker=broker(endt), end_utc=str(endt),
            entry=round(entry, 2), entry2=round(entry - d * 0.5 * R, 2), sl=round(sl, 2),
            tp=round(entry + d * R, 2), risk_usd=round(R, 2), ema60=round(e, 2),
            ema_dist_R=round(abs(entry - e) / R, 2), pre_range_ratio=None if pre_ratio is None else round(pre_ratio, 2),
            bo_3h_extreme=bo36, round10_crossed=bool(np.floor(hi / 10) * 10 >= lo),
            result=res, n_pos=len(pos), pnl_pct_at_1pct_each=None if pnl is None else round(pnl, 2),
            filled_tehran=tehran(pd.Timestamp(tf)) if tf is not None else None,
            closed_tehran=tehran(pd.Timestamp(tx)) if tx is not None else None, s5=int(s), k5=int(k)))
    i = max(i + 1, k + 1)

# charts
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ema5 = m1.ema.resample("5min").last().reindex(T).values
    for st in setups:
        s, k = st["s5"], st["k5"]; a = max(0, k - 70); b = min(len(O) - 1, k + 24)
        fig, ax = plt.subplots(figsize=(12, 6.5), dpi=90)
        for x in range(a, b + 1):
            col = "#26a65b" if C[x] >= O[x] else "#e04040"
            al = 1.0 if x <= k else 0.35
            ax.plot([x, x], [L[x], H[x]], color=col, lw=0.9, alpha=al)
            ax.add_patch(plt.Rectangle((x - 0.35, min(O[x], C[x])), 0.7, max(abs(C[x] - O[x]), 0.05), color=col, alpha=al))
        ax.plot(range(a, b + 1), ema5[a:b + 1], color="#2f7ed8", lw=1.3, label="EMA60 (M1)")
        lo, hi = L[a:b + 1].min(), H[a:b + 1].max()
        for rn in np.arange(np.floor(lo / 10) * 10, hi + 10, 10):
            if lo <= rn <= hi: ax.axhline(rn, color="#aaa", lw=0.5, ls=":")
        ax.axvspan(s - 0.5, k + 0.5, color="#ffd54f", alpha=0.25)
        for nm, y, c, ls in [("E1", st["entry"], "black", "-"), ("2X", st["entry2"], "gray", ":"),
                             ("SL", st["sl"], "red", "--"), ("TP", st["tp"], "green", "--")]:
            ax.axhline(y, color=c, lw=1, ls=ls); ax.text(b + 0.5, y, f" {nm} {y}", va="center", fontsize=8, color=c)
        ax.axvline(k + 0.5, color="#555", lw=0.6)
        ax.set_xlim(a - 1, b + 8); ax.set_xticks([])
        ax.set_title(f"SP2L {st['side']} | spike end {st['end_tehran']} Tehran ({st['end_broker']} broker) | R={st['risk_usd']}$ | result: {st['result']}", fontsize=10)
        ax.legend(loc="upper left", fontsize=8)
        fig.tight_layout(); fig.savefig(f"{OUT}/sp2l_{st['id']}.png"); plt.close(fig)
        st["chart"] = f"{OUT}/sp2l_{st['id']}.png"
except Exception as ex:
    print("chart error:", ex)

for st in setups: st.pop("s5"); st.pop("k5")
json.dump(dict(updated_utc=str(now), last_price=float(C[-1]) if len(C) else None, setups=setups),
          open(f"{OUT}/setups.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(dict(updated_utc=str(now), n=len(setups)), ensure_ascii=False))
for st in setups: print(st["id"], st["side"], st["end_tehran"], st["result"], st["pnl_pct_at_1pct_each"])
