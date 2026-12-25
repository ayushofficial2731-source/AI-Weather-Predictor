"""
WEATHER WEBSITE - one file, one command.
Run in IDLE Editor (File -> New File -> paste -> Save -> F5).
"""

import json
import socket
import os
import threading
import time
import warnings
import webbrowser
from datetime import date
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import requests
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")

YEARS_OF_HISTORY = 10
DAYS_AHEAD = 7
RAIN_MM = 1.0

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

DAILY_VARS = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
    "surface_pressure_mean",
    "relative_humidity_2m_mean",
]
TEMP, TMAX, TMIN = "temperature_2m_mean", "temperature_2m_max", "temperature_2m_min"
PRECIP, HUM = "precipitation_sum", "relative_humidity_2m_mean"

MODEL_PARAMS = dict(
    n_estimators=250,
    learning_rate=0.06,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.7,
    min_child_weight=3,
    reg_lambda=2.0,
    tree_method="hist",
    n_jobs=-1,
    random_state=42,
)


def get_json(url, params, tries=3):
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last = e
            time.sleep(1.5 * (i + 1))
    raise ConnectionError(
        f"Couldn't reach the weather service ({last}). Check your internet connection."
    )


def find_city(query):
    parts = [p.strip() for p in query.split(",")]
    name, hint = parts[0], " ".join(parts[1:]).lower()
    data = get_json(
        GEO_URL, {"name": name, "count": 10, "language": "en", "format": "json"}
    )
    results = data.get("results") or []

    def matches(r):
        cc, country = r.get("country_code", "").lower(), r.get("country", "").lower()
        admin = r.get("admin1", "").lower()
        return hint in (cc, country, admin) or (
            len(hint) > 3 and (hint in country or hint in admin)
        )

    if hint:
        results = [r for r in results if matches(r)] or results
    if not results:
        return None
    r = results[0]
    bits = [r["name"]]
    for extra in (r.get("admin1"), r.get("country")):
        if extra and extra not in bits:
            bits.append(extra)
    return {
        "label": ", ".join(bits),
        "short": r["name"],
        "lat": r["latitude"],
        "lon": r["longitude"],
    }


def to_frame(payload):
    df = pd.DataFrame(payload["daily"]).rename(columns={"time": "date"})
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").dropna(how="all")


def fetch_history(lat, lon):
    today = pd.Timestamp.today().normalize()
    start = (today - pd.Timedelta(days=365 * YEARS_OF_HISTORY)).strftime("%Y-%m-%d")
    end = (today - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    archive = to_frame(
        get_json(
            ARCHIVE_URL,
            {
                "latitude": lat,
                "longitude": lon,
                "start_date": start,
                "end_date": end,
                "daily": ",".join(DAILY_VARS),
                "timezone": "auto",
            },
        )
    )

    today_ref = today
    df = archive
    try:
        recent = to_frame(
            get_json(
                FORECAST_URL,
                {
                    "latitude": lat,
                    "longitude": lon,
                    "daily": ",".join(DAILY_VARS),
                    "past_days": 14,
                    "forecast_days": 1,
                    "timezone": "auto",
                },
                tries=2,
            )
        )
        df = pd.concat([archive, recent[recent.index > archive.index.max()]])
        today_ref = recent.index[-1]
    except Exception:
        pass

    df = df[~df.index.duplicated()].sort_index().asfreq("D")
    df = df.interpolate(limit=3).ffill(limit=2).dropna()
    if len(df) < 400:
        raise ValueError("Not enough weather history for this location")
    return df, today_ref


def build_features(df):
    b = df.copy()
    b["temp_range"] = b[TMAX] - b[TMIN]
    b["pressure_change"] = b["surface_pressure_mean"].diff()
    b["rain_flag"] = (b[PRECIP] > RAIN_MM).astype(int)

    cols = {}
    lag_vars = [
        TEMP,
        TMAX,
        TMIN,
        PRECIP,
        "wind_speed_10m_max",
        "surface_pressure_mean",
        HUM,
    ]
    for lag in (1, 2, 3, 5, 7, 14):
        for c in lag_vars:
            cols[f"{c}_lag{lag}"] = b[c].shift(lag)
    for w in (3, 7, 14, 30):
        for c in (TEMP, HUM, "surface_pressure_mean"):
            cols[f"{c}_mean{w}"] = b[c].rolling(w).mean()
        cols[f"rain_sum{w}"] = b[PRECIP].rolling(w).sum()
        cols[f"rain_days{w}"] = b["rain_flag"].rolling(w).sum()
    doy = b.index.dayofyear
    cols["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    cols["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    cols["month"] = b.index.month
    return pd.concat([b, pd.DataFrame(cols, index=b.index)], axis=1).dropna()


def predict_days(df, today_ref):
    X = build_features(df)
    latest = X.iloc[[-1]]
    last_date = latest.index[0]
    gap = min(max(0, (today_ref - last_date).days), 10)

    days = []
    for k in range(DAYS_AHEAD):
        h = gap + 1 + k
        target = {
            name: df[col].shift(-h).reindex(X.index)
            for name, col in (("tmax", TMAX), ("tmin", TMIN), ("hum", HUM), ("rain", PRECIP))
        }
        ok = target["rain"].notna()
        Xtr = X[ok]

        out = {"date": last_date + pd.Timedelta(days=h)}
        for name, col in (("tmax", TMAX), ("tmin", TMIN), ("hum", HUM)):
            change = target[name][ok].values - Xtr[col].values
            m = XGBRegressor(**MODEL_PARAMS).fit(Xtr, change)
            out[name] = float(latest[col].values[0] + m.predict(latest)[0])

        rained = (target["rain"][ok] > RAIN_MM).astype(int)
        if rained.nunique() < 2:
            out["rain"] = float(rained.iloc[0])
        else:
            clf = XGBClassifier(
                **{**MODEL_PARAMS, "n_estimators": 200}, eval_metric="logloss"
            ).fit(Xtr, rained)
            out["rain"] = float(clf.predict_proba(latest)[0, 1])

        out["hum"] = float(np.clip(out["hum"], 5, 100))
        out["rain"] = float(np.clip(out["rain"], 0, 1))
        if out["tmin"] > out["tmax"]:
            out["tmin"], out["tmax"] = out["tmax"], out["tmin"]
        days.append(out)
    return days


def tips(day):
    out = []
    if day["rain"] >= 0.50:
        out.append("Carry an umbrella.")
    elif day["rain"] >= 0.30:
        out.append("An umbrella might be a good idea, just in case.")
    if day["tmax"] >= 35:
        out.append("Stay hydrated and avoid the midday sun.")
    elif day["tmax"] < 10 or day["tmin"] < 3:
        out.append("Wear a warm jacket.")
    return " ".join(out[:2])


CACHE_TTL = 6 * 3600
MAX_CACHED = 200
MAX_PARALLEL_TRAININGS = 2

_cache, _jobs = {}, {}
_lock = threading.Lock()
_slots = threading.BoundedSemaphore(MAX_PARALLEL_TRAININGS)


def sky_theme(rain, hum):
    if rain >= 0.60:
        return "rainy", "rainy", "🌧️"
    if rain >= 0.35:
        return "cloudy with a chance of showers", "rainy", "🌦️"
    if hum >= 70:
        return "humid with cloudy skies", "cloudy", "☁️"
    if hum >= 45:
        return "partly cloudy", "cloudy", "⛅"
    return "sunny", "sunny", "☀️"


def build_payload(place, days):
    out = []
    for d in days:
        label, theme, emoji = sky_theme(d["rain"], d["hum"])
        out.append({
            "date": d["date"].strftime("%Y-%m-%d"),
            "hi": round(d["tmax"], 1),
            "lo": round(d["tmin"], 1),
            "hum": round(d["hum"]),
            "rain": round(d["rain"] * 100),
            "sky": label,
            "theme": theme,
            "emoji": emoji,
            "tip": tips(d),
        })
    return {"place": place["label"], "short": place["short"], "days": out}


@lru_cache(maxsize=512)
def _geocode(query):
    return find_city(query)


def _train(key, place, job):
    try:
        with _slots:
            df, today_ref = fetch_history(place["lat"], place["lon"])
            days = predict_days(df, today_ref)
        payload = build_payload(place, days)
        with _lock:
            now = time.time()
            for k in [k for k, v in _cache.items() if now - v["ts"] > CACHE_TTL]:
                del _cache[k]
            if len(_cache) >= MAX_CACHED:
                del _cache[min(_cache, key=lambda k: _cache[k]["ts"])]
            _cache[key] = {"ts": now, "data": payload}
            _jobs.pop(key, None)
    except Exception as e:
        with _lock:
            job.update(state="error", error=str(e), ts=time.time())


def get_forecast(query):
    place = _geocode(query.strip().lower())
    if place is None:
        return {"status": "not_found"}
    key = (round(place["lat"], 2), round(place["lon"], 2), date.today().isoformat())
    now = time.time()
    with _lock:
        hit = _cache.get(key)
        if hit and now - hit["ts"] < CACHE_TTL:
            return {"status": "ready", **hit["data"]}
        job = _jobs.get(key)
        if job and job["state"] == "error":
            if now - job["ts"] < 30:
                return {
                    "status": "error",
                    "place": place["label"],
                    "message": (
                        f"Sorry, I couldn't build a forecast for "
                        f"{place['short']} ({job['error']})."
                    ),
                }
            job = None
        if job is None:
            job = {"state": "running", "ts": now}
            _jobs[key] = job
            threading.Thread(
                target=_train, args=(key, place, job), daemon=True
            ).start()
        return {"status": "training", "place": place["label"]}


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Weather Assistant</title>
<style>
:root{--bg:#f2f6fb;--card:#fff;--text:#14213d;--muted:#6b7a90;--line:#e3e9f2;--hi:#e8590c;--lo:#1c7ed6;--accent:#3b82f6;--chip:#e7eefb;--shadow:0 8px 30px rgba(20,33,61,.08)}
@media(prefers-color-scheme:dark){:root{--bg:#0c1420;--card:#152134;--text:#eaf0fa;--muted:#8fa0b8;--line:#243249;--hi:#ff8c4a;--lo:#5aa9ff;--accent:#5aa9ff;--chip:#1d2c44;--shadow:0 8px 30px rgba(0,0,0,.35)}}
*{box-sizing:border-box;margin:0}
html,body{background:var(--bg);color:var(--text);font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
body{min-height:100vh;padding:24px 16px 48px}
.wrap{max-width:860px;margin:0 auto}
header{display:flex;justify-content:space-between;align-items:center;margin-bottom:18px}
h1{font-size:1.25rem;font-weight:700;letter-spacing:-.01em}
.unit{display:flex;background:var(--chip);border-radius:999px;padding:3px}
.unit button{border:0;background:none;color:var(--muted);padding:6px 14px;border-radius:999px;font-weight:600;cursor:pointer}
.unit button.on{background:var(--card);color:var(--text);box-shadow:0 1px 4px rgba(0,0,0,.15)}
form{display:flex;gap:10px}
input{flex:1;min-width:0;padding:15px 18px;font-size:1rem;border-radius:14px;border:1px solid var(--line);background:var(--card);color:var(--text);box-shadow:var(--shadow);outline:none}
input:focus{border-color:var(--accent)}
.go{border:0;background:var(--accent);color:#fff;font-weight:700;padding:0 24px;border-radius:14px;cursor:pointer;font-size:1rem}
.go:disabled{opacity:.6}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0 22px}
.chip{border:0;background:var(--chip);color:var(--text);padding:7px 14px;border-radius:999px;cursor:pointer;font-size:.88rem}
.hero{border-radius:26px;padding:30px;color:#fff;box-shadow:var(--shadow);background:linear-gradient(135deg,#4facfe,#2b7de9);transition:background .4s}
.hero[data-sky=sunny]{background:linear-gradient(135deg,#ffb347,#f2761d)}
.hero[data-sky=cloudy]{background:linear-gradient(135deg,#8ea3bd,#566b88)}
.hero[data-sky=rainy]{background:linear-gradient(135deg,#4a6fa5,#27406b)}
.where{opacity:.9;font-size:.95rem}
.top{display:flex;justify-content:space-between;align-items:center;gap:12px;margin:8px 0 6px}
.temp{font-size:4.6rem;font-weight:800;line-height:1;letter-spacing:-.03em}
.icon{font-size:4.6rem;line-height:1}
.lead{font-size:1.1rem;line-height:1.5;margin:10px 0 18px;max-width:34em}
.tip{margin-top:-8px;margin-bottom:18px;opacity:.92;font-size:.95rem}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.stat{background:rgba(255,255,255,.18);border-radius:16px;padding:12px 14px}
.stat b{display:block;font-size:1.25rem}
.stat span{font-size:.8rem;opacity:.85}
.panel{background:var(--card);border-radius:22px;padding:20px;margin-top:18px;box-shadow:var(--shadow)}
.panel h2{font-size:1rem;margin-bottom:10px}
.chartbox{overflow-x:auto}
svg{width:100%;min-width:520px;height:auto;display:block}
.days{display:grid;grid-template-columns:repeat(auto-fit,minmax(104px,1fr));gap:10px;margin-top:18px}
.day{background:var(--card);border-radius:18px;padding:14px 8px;text-align:center;box-shadow:var(--shadow)}
.day .n{font-weight:700;font-size:.9rem}.day .d{color:var(--muted);font-size:.75rem}
.day .e{font-size:1.8rem;margin:6px 0}.day .t{font-weight:700}.day .t i{font-style:normal;color:var(--muted);font-weight:500}
.bar{height:5px;background:var(--line);border-radius:9px;margin:8px 8px 4px;overflow:hidden}
.bar div{height:100%;background:var(--lo)}
.day .r{font-size:.75rem;color:var(--muted)}
.note{margin-top:20px;text-align:center;color:var(--muted);font-size:.82rem;min-height:1.2em}
.msg{padding:30px;text-align:center;color:var(--muted)}
@media(max-width:520px){.temp,.icon{font-size:3.4rem}.hero{padding:22px}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Weather Assistant</h1>
    <div class="unit" role="group" aria-label="Units">
      <button id="uC" class="on">°C</button><button id="uF">°F</button>
    </div>
  </header>

  <form id="f">
    <input id="q" type="text" placeholder="Which city's weather would you like to know?" autocomplete="off" aria-label="City name">
    <button class="go" id="go">Predict</button>
  </form>
  <div class="chips" id="chips"></div>

  <div id="out"><div class="msg">Type a city above to see tomorrow's forecast.</div></div>
  <div class="note" id="note"></div>
</div>

<script>
const $ = id => document.getElementById(id);
let unit = "C", last = null, recent = [];
const SUGGEST = ["Delhi", "London", "Tokyo", "New York"];

const conv = c => unit === "C" ? c : c * 9 / 5 + 32;
const deg = c => Math.round(conv(c)) + "°";

function feel(t) {
  return t < 5 ? "freezing" : t < 12 ? "cold" : t < 18 ? "cool" : t < 25 ? "pleasant" : t < 31 ? "warm" : t < 37 ? "hot" : "very hot";
}
let token = 0;

const fmt = (d, o) => d.toLocaleDateString("en-US", o);

function chart(days) {
  const W = 700, H = 250, L = 40, R = 40, T = 34, B = 62, n = days.length;
  const mn = Math.min(...days.map(d => conv(d.lo))) - 3, mx = Math.max(...days.map(d => conv(d.hi))) + 3;
  const X = i => L + i * (W - L - R) / (n - 1), Y = v => T + (mx - v) * (H - T - B) / (mx - mn);
  const hi = days.map((d, i) => [X(i), Y(conv(d.hi))]), lo = days.map((d, i) => [X(i), Y(conv(d.lo))]);
  const pts = a => a.map(p => p.join(",")).join(" ");
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="7-day high and low temperature chart">`;
  s += `<polygon points="${pts(hi)} ${pts(lo.slice().reverse())}" fill="var(--hi)" opacity=".12"/>`;
  s += `<polyline points="${pts(hi)}" fill="none" stroke="var(--hi)" stroke-width="3" stroke-linejoin="round"/>`;
  s += `<polyline points="${pts(lo)}" fill="none" stroke="var(--lo)" stroke-width="3" stroke-linejoin="round"/>`;
  days.forEach((d, i) => {
    s += `<circle cx="${hi[i][0]}" cy="${hi[i][1]}" r="5" fill="var(--hi)"/><circle cx="${lo[i][0]}" cy="${lo[i][1]}" r="5" fill="var(--lo)"/>`;
    s += `<text x="${hi[i][0]}" y="${hi[i][1] - 12}" text-anchor="middle" font-size="14" font-weight="700" fill="var(--hi)">${deg(d.hi)}</text>`;
    s += `<text x="${lo[i][0]}" y="${lo[i][1] + 22}" text-anchor="middle" font-size="14" font-weight="700" fill="var(--lo)">${deg(d.lo)}</text>`;
    s += `<text x="${X(i)}" y="${H - 28}" text-anchor="middle" font-size="13" font-weight="600" fill="var(--text)">${i === 0 ? "Tomorrow" : fmt(d.date, { weekday: "short" })}</text>`;
    s += `<text x="${X(i)}" y="${H - 9}" text-anchor="middle" font-size="12" fill="${d.rain >= 40 ? "var(--lo)" : "var(--muted)"}" font-weight="${d.rain >= 40 ? 700 : 400}">Rain ${Math.round(d.rain)}%</text>`;
  });
  return s + "</svg>";
}

function render(place, days) {
  last = { place, days };
  const d = days[0], label = d.sky, emoji = d.emoji, theme = d.theme, t = d.tip;
  $("out").innerHTML = `
  <section class="hero" data-sky="${theme}">
    <div class="where">Tomorrow · ${fmt(d.date, { weekday: "long", month: "long", day: "numeric" })} · ${place.label}</div>
    <div class="top"><div class="temp">${deg(d.hi)}</div><div class="icon">${emoji}</div></div>
    <p class="lead">Tomorrow in ${place.short} looks ${feel(d.hi)} and ${label}, with a high around ${deg(d.hi)}${unit} and a low near ${deg(d.lo)}${unit}.</p>
    ${t ? `<p class="tip">${t}</p>` : ""}
    <div class="stats">
      <div class="stat"><b>${deg(d.hi)} / ${deg(d.lo)}</b><span>High / Low</span></div>
      <div class="stat"><b>${Math.round(d.hum)}%</b><span>Humidity</span></div>
      <div class="stat"><b>${Math.round(d.rain)}%</b><span>Rain chance</span></div>
    </div>
  </section>
  <section class="panel"><h2>7-day forecast</h2><div class="chartbox">${chart(days)}</div></section>
  <div class="days">${days.map((x, i) => `
    <div class="day"><div class="n">${i === 0 ? "Tomorrow" : fmt(x.date, { weekday: "short" })}</div>
    <div class="d">${fmt(x.date, { month: "short", day: "numeric" })}</div>
    <div class="e">${x.emoji}</div>
    <div class="t">${deg(x.hi)} <i>${deg(x.lo)}</i></div>
    <div class="bar"><div style="width:${Math.round(x.rain)}%"></div></div>
    <div class="r">${Math.round(x.rain)}% rain</div></div>`).join("")}</div>`;
}

function chips() {
  const list = recent.length ? recent : SUGGEST;
  $("chips").innerHTML = list.map(c => `<button type="button" class="chip">${c}</button>`).join("");
  document.querySelectorAll(".chip").forEach(b => b.onclick = () => { $("q").value = b.textContent; $("f").requestSubmit(); });
}

async function run(query) {
  const my = ++token;
  $("go").disabled = true; $("note").textContent = "";
  $("out").innerHTML = '<div class="msg">Looking up the city…</div>';
  const msg = t => { $("out").innerHTML = `<div class="msg">${t}</div>`; };
  try {
    let data;
    while (true) {
      const r = await fetch("/api/forecast?city=" + encodeURIComponent(query));
      data = await r.json();
      if (my !== token) return;
      if (data.status !== "training") break;
      msg(`<b>Teaching the AI ${data.place}'s weather patterns…</b><br>This takes about 20–40 seconds the first time. After that this city loads instantly.`);
      await new Promise(res => setTimeout(res, 2500));
      if (my !== token) return;
    }
    if (data.status === "not_found") {
      msg(`Sorry, I couldn't find "${query}". Try another spelling, or add the country, like "Paris, France".`);
    } else if (data.status !== "ready") {
      msg(data.message || "Something went wrong. Please try again.");
    } else {
      data.days.forEach(d => { d.date = new Date(d.date + "T12:00:00"); });
      render({ label: data.place, short: data.short }, data.days);
      $("note").textContent = "AI forecast: an XGBoost model trained on 10 years of this city's weather · data from Open-Meteo";
      recent = [data.short, ...recent.filter(x => x !== data.short)].slice(0, 5); chips();
    }
  } catch (e) {
    if (my === token) msg("Couldn't reach the server. Please check your connection and try again.");
  } finally { if (my === token) $("go").disabled = false; }
}

$("f").onsubmit = e => { e.preventDefault(); const v = $("q").value.trim(); if (v) run(v); };
[["uC", "C"], ["uF", "F"]].forEach(([id, u]) => $(id).onclick = () => {
  unit = u; $("uC").classList.toggle("on", u === "C"); $("uF").classList.toggle("on", u === "F");
  if (last) render(last.place, last.days);
});
chips();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, code, data):
        self._send(
            code,
            json.dumps(data, ensure_ascii=False).encode("utf-8"),
            "application/json; charset=utf-8",
        )

    def do_GET(self):
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            self._send(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif url.path == "/api/forecast":
            city = (parse_qs(url.query).get("city", [""])[0]).strip()
            if not city or len(city) > 80:
                return self._json(
                    400, {"status": "error", "message": "Please enter a city name."}
                )
            try:
                self._json(200, get_forecast(city))
            except ConnectionError as e:
                self._json(503, {"status": "error", "message": str(e)})
            except Exception as e:
                print("Forecast error:", e)
                self._json(
                    500,
                    {"status": "error", "message": "Something went wrong. Please try again."},
                )
        elif url.path == "/healthz":
            self._json(200, {"ok": True})
        else:
            self._send(404, b"Not found", "text/plain")

    def log_message(self, *args):
        pass


def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def make_server(port=5000):
    """Bind to all interfaces; cloud platforms provide the PORT environment variable."""
    return ThreadingHTTPServer(("0.0.0.0", int(port)), Handler), int(port)


def main():
    # Render and similar hosting platforms assign a port through the PORT variable.
    port = int(os.environ.get("PORT", "5000"))
    server, port = make_server(port)
    print(f"Weather Assistant server running on port {port}")
    # Only open a browser during local development, never on the hosted server.
    if os.environ.get("RENDER") != "true" and os.environ.get("OPEN_BROWSER", "1") == "1":
        local_url = "http://127.0.0.1:%d" % port
        threading.Timer(1.0, lambda: webbrowser.open(local_url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Goodbye!")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
