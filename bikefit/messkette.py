"""Messkette: reine Geometrie auf den 17 Koerperpunkten (COCO-Reihenfolge).

Alle Koordinaten sind PIXEL. Normierte Koordinaten (0..1, je Achse normiert)
stauchen jeden Winkel bei nicht-quadratischen Bildern und werden abgelehnt.
"""
from __future__ import annotations

import math

import numpy as np

MIN_CONF = 0.5

SEITEN = {
    "links": dict(schulter=5, ellbogen=7, handgelenk=9, huefte=11, knie=13, knoechel=15),
    "rechts": dict(schulter=6, ellbogen=8, handgelenk=10, huefte=12, knie=14, knoechel=16),
}

# --------------------------------------------------------------------------
# Bewertung. EINE Funktion je Groesse; Farbe UND Text kommen beide hieraus.
# --------------------------------------------------------------------------
TOLERANZ = 2.5  # Grad, Aufloesung eines Handyvideos (2-3 Grad)

KNIE_BAND = (30.0, 40.0)
RUMPF_BAND = (40.0, 50.0)       # Erfahrungswert, keine belegte Norm
ELLBOGEN_BAND = (15.0, 30.0)    # Erfahrungswert, keine belegte Norm


def _bewerte_band(wert, band):
    """-> 'gruen' | 'gelb' | 'rot' | None, und Richtung -1 (zu klein) / 0 / +1 (zu gross)."""
    if wert is None or not np.isfinite(wert):
        return None, 0
    lo, hi = band
    if lo <= wert <= hi:
        return "gruen", 0
    richtung = 1 if wert > hi else -1
    abstand = wert - hi if wert > hi else lo - wert
    return ("gelb" if abstand <= TOLERANZ else "rot"), richtung


def bewerte_knie(beugung):
    stufe, r = _bewerte_band(beugung, KNIE_BAND)
    text = {None: "NICHT MESSBAR", "gruen": "IM BEREICH", "gelb": "GRENZBEREICH"}.get(stufe)
    if stufe == "rot":
        text = "SATTEL ZU TIEF" if r > 0 else "SATTEL ZU HOCH"
    return dict(stufe=stufe, richtung=r, text=text, verstellen=(stufe == "rot"))


def bewerte_rumpf(grad):
    stufe, r = _bewerte_band(grad, RUMPF_BAND)
    text = {None: "NICHT MESSBAR", "gruen": "IM BEREICH", "gelb": "GRENZBEREICH"}.get(stufe)
    if stufe == "rot":
        text = "SEHR AUFRECHT" if r > 0 else "SEHR FLACH"
    return dict(stufe=stufe, richtung=r, text=text)


def bewerte_ellbogen(grad):
    stufe, r = _bewerte_band(grad, ELLBOGEN_BAND)
    text = {None: "NICHT MESSBAR", "gruen": "IM BEREICH", "gelb": "GRENZBEREICH"}.get(stufe)
    if stufe == "rot":
        text = "STARK GEBEUGT" if r > 0 else "ZU GESTRECKT"
    return dict(stufe=stufe, richtung=r, text=text)


# --------------------------------------------------------------------------
# Geometrie
# --------------------------------------------------------------------------
def winkel(a, b, c):
    """Innenwinkel a-b-c bei b in Grad. Punkte (...,2) in Pixeln."""
    v1 = np.asarray(a, float) - b
    v2 = np.asarray(c, float) - b
    n = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (v1 * v2).sum(-1) / n
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def gleitmittel(x, n):
    """NaN-festes gleitendes Mittel, Fensterlaenge n (ungerade)."""
    n = int(n)
    if n <= 1:
        return x.copy()
    k = np.ones(n)
    ok = np.isfinite(x)
    num = np.convolve(np.where(ok, x, 0.0), k, "same")
    den = np.convolve(ok.astype(float), k, "same")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[den < max(1, n // 2)] = np.nan
    return out


def gleitmedian(x, n):
    n = int(n) | 1
    h = n // 2
    p = np.pad(x, h, mode="edge")
    w = np.lib.stride_tricks.sliding_window_view(p, n)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(w, axis=1)


def fuelle_luecken(x, max_len):
    """Lineare Interpolation fuer Luecken bis max_len Bilder, laengere bleiben NaN."""
    x = x.copy()
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return x
    idx = np.arange(len(x))
    interp = np.interp(idx, idx[ok], x[ok])
    i = 0
    while i < len(x):
        if not ok[i]:
            j = i
            while j < len(x) and not ok[j]:
                j += 1
            if i > 0 and j < len(x) and (j - i) <= max_len:
                x[i:j] = interp[i:j]
            i = j
        else:
            i += 1
    return x


# --------------------------------------------------------------------------
# Auswahl
# --------------------------------------------------------------------------
def waehle_person(xy, conf):
    """xy (P,17,2), conf (P,17) eines Bildes -> Index der Person mit hoechster mittlerer Zuversicht."""
    if len(conf) == 0:
        return None
    return int(np.argmax(conf.mean(axis=1)))


def waehle_seite(conf):
    """Einmal fuer den ganzen Clip: Seite mit hoeherer mittlerer Zuversicht ist naeher an der Kamera."""
    l = np.nanmean(conf[:, list(SEITEN["links"].values())])
    r = np.nanmean(conf[:, list(SEITEN["rechts"].values())])
    return ("links" if l >= r else "rechts"), float(l), float(r)


# --------------------------------------------------------------------------
# Trittfrequenz, Tretphasen, Totpunkte
# --------------------------------------------------------------------------
def schaetze_periode(z, fps):
    """Periode (Bilder, Bruchteil erlaubt) aus der Autokorrelation des Hochpass-Signals z."""
    lo = max(3, int(0.33 * fps))   # 180 U/min
    hi = int(1.6 * fps)            # ~38 U/min
    ok = np.isfinite(z)
    zz = np.where(ok, z, 0.0)
    r = np.full(hi + 2, np.nan)
    for k in range(lo - 1, hi + 2):
        a, b = zz[:-k], zz[k:]
        m = ok[:-k] & ok[k:]
        if m.sum() < 3 * k:
            continue
        a, b = a[m], b[m]
        den = math.sqrt((a * a).sum() * (b * b).sum())
        r[k] = (a * b).sum() / den if den > 0 else np.nan
    rr = r[lo:hi + 1]
    if not np.isfinite(rr).any():
        return None, None
    gmax = np.nanmax(rr)
    # erstes lokales Maximum, das nahe am globalen liegt (sonst gewinnt evtl. 2T)
    for k in range(lo, hi + 1):
        if not np.isfinite(r[k]):
            continue
        if r[k] >= 0.8 * gmax and r[k] >= np.nan_to_num(r[k - 1], nan=-9) and r[k] >= np.nan_to_num(r[k + 1], nan=-9):
            y0, y1, y2 = r[k - 1], r[k], r[k + 1]
            d = y0 - 2 * y1 + y2
            off = 0.5 * (y0 - y2) / d if np.isfinite(d) and d != 0 else 0.0
            return k + float(np.clip(off, -0.5, 0.5)), float(r[k])
    return None, None


def parabel_scheitel(x, y):
    """Ausgleichsparabel y = a x^2 + b x + c; Scheitel (x_s, y_s) oder None."""
    ok = np.isfinite(y)
    if ok.sum() < 4:
        return None
    a, b, c = np.polyfit(x[ok], y[ok], 2)
    if a <= 0:
        return None
    xs = -b / (2 * a)
    return float(xs), float(c - b * b / (4 * a))


def analysiere(xy, conf, fps, seite=None):
    """Hauptrechnung.

    xy   (N,17,2) PIXEL-Koordinaten der gewaehlten Person je Bild (NaN wenn niemand)
    conf (N,17)   Zuversicht
    fps  Bildrate aus der Datei
    """
    xy = np.asarray(xy, float)
    conf = np.asarray(conf, float)
    N = len(xy)
    if np.nanmax(np.abs(xy)) <= 1.5:
        raise ValueError("Koordinaten sehen normiert aus (<=1). Die Messkette braucht Pixel.")

    if seite is None:
        seite, cl, cr = waehle_seite(conf)
    else:
        cl = cr = float("nan")
    S = SEITEN[seite]
    P = {k: xy[:, i, :] for k, i in S.items()}
    C = {k: conf[:, i] for k, i in S.items()}

    bein_ok = (C["huefte"] >= MIN_CONF) & (C["knie"] >= MIN_CONF) & (C["knoechel"] >= MIN_CONF)
    knie_winkel = winkel(P["huefte"], P["knie"], P["knoechel"])
    beugung = 180.0 - knie_winkel
    beugung[~bein_ok] = np.nan

    # --- Trittfrequenz aus der Knoechelhoehe -------------------------------
    ky = P["knoechel"][:, 1].copy()
    ky[C["knoechel"] < MIN_CONF] = np.nan
    ky = fuelle_luecken(ky, max_len=int(0.2 * fps))
    z = ky - gleitmedian(ky, int(2 * fps))     # Hochpass: Sitzposition raus, Schwingung bleibt
    rand = int(round(fps))                     # erste und letzte Sekunde weg
    z_kern = z.copy()
    z_kern[:rand] = np.nan
    z_kern[N - rand:] = np.nan
    T, r_T = schaetze_periode(z_kern, fps)

    ergebnis = dict(seite=seite, conf_links=cl, conf_rechts=cr, fps=fps, n_bilder=N,
                    beugung=beugung, bein_ok=bein_ok, periode=T, r_periode=r_T)
    if T is None:
        ergebnis.update(tretmaske=np.zeros(N, bool), zyklen=[], knie_ut=None,
                        grund="Keine regelmaessige Schwingung der Knoechelhoehe gefunden.")
        return ergebnis
    ergebnis["kadenz"] = 60.0 * fps / T

    # --- Tretmaske: regelmaessige Schwingung mit genug Hub -----------------
    unterschenkel_px = np.nanmedian(np.linalg.norm(P["knie"] - P["knoechel"], axis=1)[bein_ok])
    w = int(round(T))
    maske = np.zeros(N, bool)
    for i in range(w, N - w):
        a, b = z[i - w:i], z[i:i + w]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            continue
        if np.ptp(np.concatenate([a, b])) < 0.25 * unterschenkel_px:
            continue
        if a.std() == 0 or b.std() == 0:
            continue
        if np.corrcoef(a, b)[0, 1] > 0.6:
            maske[i] = True
    maske[:rand] = False
    maske[N - rand:] = False
    # Raender jeder Tretphase um eine halbe Periode einkuerzen
    e = max(1, w // 2)
    m2 = maske.copy()
    for i in range(N):
        if maske[i] and (not maske[max(0, i - e):i + e + 1].all()):
            m2[i] = False
    ergebnis["tretmaske"] = m2

    # --- Kurbelumdrehungen: zwischen zwei hoechsten Knoechelstellungen ----
    ky_s = gleitmittel(ky, max(3, int(round(T / 8))) | 1)
    h = max(2, int(round(0.3 * T)))
    oben = []
    for i in range(h, N - h):
        if not m2[i] or not np.isfinite(ky_s[i]):
            continue
        seg = ky_s[i - h:i + h + 1]
        if np.isfinite(seg).all() and ky_s[i] == seg.min():
            if not oben or i - oben[-1] > h:
                oben.append(i)

    # --- Totpunkt je Umdrehung: grober Ort, dann Parabelscheitel ----------
    n_fenster = int(round((T / 4 - 1) / 2)) * 2 + 1   # naechste ungerade Zahl an T/4
    n_fenster = max(5, n_fenster)
    hf = n_fenster // 2
    beug_s = gleitmittel(beugung, max(3, int(round(T / 10)) | 1))   # nur zum Finden des Ortes
    zyklen = []
    for i0, i1 in zip(oben[:-1], oben[1:]):
        L = i1 - i0
        if not (0.7 * T <= L <= 1.3 * T) or not m2[i0:i1 + 1].all():
            continue
        seg = beug_s[i0:i1 + 1]
        if not np.isfinite(seg).any():
            continue
        ort = i0 + int(np.nanargmin(seg))
        sch = None
        for _ in range(3):                                 # Fenster auf den Scheitel nachfuehren
            if ort - hf < 0 or ort + hf >= N:
                sch = None
                break
            idx = np.arange(ort - hf, ort + hf + 1)
            y = beugung[idx]                               # UNGEGLAETTET ablesen
            if np.isfinite(y).sum() < max(4, int(0.8 * n_fenster)):
                sch = None
                break
            sch = parabel_scheitel((idx - ort).astype(float), y)
            if sch is None or abs(sch[0]) > hf:
                sch = None
                break
            neu = ort + int(round(sch[0]))
            if neu == ort:
                break
            ort = neu
        if sch is None:
            continue
        zyklen.append(dict(start=i0, ende=i1, ort=ort, t_scheitel=ort + sch[0], wert=sch[1],
                           band_median=float(np.nanmedian(y)),
                           roh_min=float(np.nanmin(beugung[i0:i1 + 1]))))
    ergebnis["zyklen"] = zyklen
    ergebnis["fenster"] = n_fenster
    ergebnis["oben"] = oben

    werte = np.array([z_["wert"] for z_ in zyklen])
    if len(werte) >= 3:
        ergebnis["knie_ut"] = float(np.median(werte))
        ergebnis["knie_ut_iqr"] = (float(np.percentile(werte, 25)), float(np.percentile(werte, 75)))
        ergebnis["knie_ut_band_median"] = float(np.median([z_["band_median"] for z_ in zyklen]))
        ergebnis["knie_ut_roh_min"] = float(np.median([z_["roh_min"] for z_ in zyklen]))
    else:
        ergebnis["knie_ut"] = None
        ergebnis["grund"] = f"Nur {len(werte)} saubere Kurbelumdrehungen gefunden (mindestens 3 noetig)."

    # --- Oberkoerper (ueber alle Tretbilder, Median) -------------------------
    def med(serie, okm):
        m = m2 & okm & np.isfinite(serie)
        return (float(np.median(serie[m])), int(m.sum())) if m.sum() >= max(10, 0.2 * m2.sum()) else (None, int(m.sum()))

    ok_rumpf = (C["schulter"] >= MIN_CONF) & (C["huefte"] >= MIN_CONF)
    d = P["schulter"] - P["huefte"]
    rumpf = np.degrees(np.arctan2(np.abs(d[:, 1]), np.abs(d[:, 0])))
    ok_arm = ok_rumpf & (C["ellbogen"] >= MIN_CONF) & (C["handgelenk"] >= MIN_CONF)
    ellbogen = 180.0 - winkel(P["schulter"], P["ellbogen"], P["handgelenk"])
    schulter = winkel(P["huefte"], P["schulter"], P["ellbogen"])
    huefte = winkel(P["schulter"], P["huefte"], P["knie"])
    ok_huefte = ok_rumpf & (C["knie"] >= MIN_CONF)

    ergebnis["rumpf"], ergebnis["n_rumpf"] = med(rumpf, ok_rumpf)
    ergebnis["ellbogen"], ergebnis["n_ellbogen"] = med(ellbogen, ok_arm)
    ergebnis["schulter"], _ = med(schulter, ok_arm)
    # Hueftwinkel am geschlossensten Punkt (oben) je Umdrehung, Median
    hw = []
    for z_ in zyklen:
        s = huefte[z_["start"]:z_["ende"] + 1][ok_huefte[z_["start"]:z_["ende"] + 1]]
        if len(s):
            hw.append(np.min(s))
    ergebnis["huefte_min"] = float(np.median(hw)) if len(hw) >= 3 else None
    ergebnis["serien"] = dict(rumpf=rumpf, ellbogen=ellbogen, schulter=schulter, huefte=huefte)

    # --- mm je Grad aus den eigenen Beinlaengen (Kosinussatz) --------------
    ergebnis["oberschenkel_px"] = float(np.nanmedian(np.linalg.norm(P["huefte"] - P["knie"], axis=1)[m2 & bein_ok]))
    ergebnis["unterschenkel_px"] = float(np.nanmedian(np.linalg.norm(P["knie"] - P["knoechel"], axis=1)[m2 & bein_ok]))
    hub = []
    for z_ in zyklen:
        s = ky[z_["start"]:z_["ende"] + 1]
        if np.isfinite(s).all():
            hub.append(np.ptp(s))
    ergebnis["kurbelradius_px"] = float(np.median(hub) / 2) if hub else None
    return ergebnis


def mm_je_grad(oberschenkel, unterschenkel, beugung_grad):
    """d(Abstand Huefte-Pedal)/d(Kniewinkel) in Laengeneinheit je Grad.

    D^2 = t^2 + s^2 - 2 t s cos(alpha),  alpha = 180 - Beugung
    dD/dalpha = t s sin(alpha) / D
    """
    t, s = oberschenkel, unterschenkel
    a = math.radians(180.0 - beugung_grad)
    D = math.sqrt(t * t + s * s - 2 * t * s * math.cos(a))
    return t * s * math.sin(a) / D * math.pi / 180.0
