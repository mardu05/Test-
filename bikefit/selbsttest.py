"""Schritt 4: kuenstlicher Tretzyklus mit bekanntem Kniewinkel durch die Messkette schicken."""
import math, sys
import numpy as np
from messkette import analysiere, mm_je_grad

R, T_, S_ = 172.5, 430.0, 440.0       # Kurbel, Oberschenkel, Unterschenkel (mm)
BEUGUNG_SOLL = 35.0
PX_PRO_MM = 0.8
XB = 60.0                              # Huefte 60 mm hinter dem Tretlager

# Kosinussatz: Abstand Huefte-Pedal bei 35 Grad Beugung = Winkel 145 Grad im Knie
D = math.sqrt(T_**2 + S_**2 - 2*T_*S_*math.cos(math.radians(180 - BEUGUNG_SOLL)))
# Die Streckung ist maximal, wenn das Pedal auf der Geraden Huefte-Tretlager am weitesten weg ist:
# |Huefte| + R = D  ->  Huefthoehe
H = math.sqrt((D - R)**2 - XB**2)
HIP = np.array([-XB, H])

def kreisschnitt(c1, r1, c2, r2):
    """Knie = vorderer Schnittpunkt der Kreise (Huefte, T) und (Pedal, S)."""
    d = np.linalg.norm(c2 - c1)
    a = (r1*r1 - r2*r2 + d*d) / (2*d)
    h = math.sqrt(max(r1*r1 - a*a, 0))
    e = (c2 - c1) / d
    p = c1 + a*e
    n = np.array([-e[1], e[0]])
    cands = [p + h*n, p - h*n]
    return max(cands, key=lambda q: q[0])   # Knie zeigt nach vorn

def erzeuge(fps, rpm, dauer, phase, sigma_px, rng, W=1080, Hb=1920, conf=0.9):
    n = int(dauer*fps)
    t = np.arange(n)/fps
    ang = 2*math.pi*(rpm/60)*t + phase
    xy = np.zeros((n, 17, 2)); cf = np.full((n, 17), conf)
    schulter = HIP + np.array([330.0, 380.0])       # Rumpf ~49 Grad
    ellb = schulter + np.array([220.0, -150.0])
    hand = ellb + np.array([170.0, 100.0])
    wahr = np.zeros(n)
    for i in range(n):
        ped = np.array([R*math.sin(ang[i]), -R*math.cos(ang[i])])
        knie = kreisschnitt(HIP, T_, ped, S_)
        wahr[i] = 180 - math.degrees(math.acos(np.clip(np.dot(HIP-knie, ped-knie)/(T_*S_), -1, 1)))
        pts = {11: HIP, 13: knie, 15: ped, 5: schulter, 7: ellb, 9: hand}
        for k, p in pts.items():
            xy[i, k] = p
        # rechte Seite etwas verdeckt und versetzt (andere Kurbel, 180 Grad)
        ped2 = np.array([-R*math.sin(ang[i]), R*math.cos(ang[i])])
        knie2 = kreisschnitt(HIP, T_, ped2, S_)
        for k, p in {12: HIP+[10, 0], 14: knie2, 16: ped2, 6: schulter+[10, 0], 8: ellb+[10, 0], 10: hand+[10, 0]}.items():
            xy[i, k] = p
        cf[i, [12, 14, 16, 6, 8, 10]] = 0.6
    # mm -> Pixel, y nach unten, ins Bild setzen
    xy = xy*PX_PRO_MM
    xy[..., 1] *= -1
    xy[..., 0] += 0.45*W
    xy[..., 1] += 0.55*Hb
    xy += rng.normal(0, sigma_px, xy.shape)
    return xy, cf, wahr

if __name__ == "__main__":
    print(f"Kosinussatz: Abstand Huefte-Pedal bei {BEUGUNG_SOLL} Grad = {D:.1f} mm, Huefthoehe ueber Tretlager = {H:.1f} mm")
    print(f"mm je Grad (Kosinussatz, diese Masse): {mm_je_grad(T_, S_, BEUGUNG_SOLL):.3f}")
    rng = np.random.default_rng(1)
    gesamt = []
    for fps, rpm in [(30, 80), (30, 100), (60, 80), (60, 100)]:
        for sigma in (0.0, 3.0):
            fehler = []
            for lauf in range(24):
                phase = rng.uniform(0, 2*math.pi)
                xy, cf, wahr = erzeuge(fps, rpm, 30, phase, sigma, rng)
                er = analysiere(xy, cf, fps)
                if er["knie_ut"] is None:
                    fehler.append(np.nan); continue
                fehler.append(er["knie_ut"] - BEUGUNG_SOLL)
            f = np.array(fehler)
            ok = np.isfinite(f)
            print(f"{fps} fps {rpm:3d} U/min Rauschen {sigma:.0f}px: mittlerer |Fehler| {np.mean(np.abs(f[ok])):.2f} Grad, "
                  f"schlechtester {np.max(np.abs(f[ok])):.2f}, Vorzeichen-Mittel {np.mean(f[ok]):+.2f}, ausgefallen {np.sum(~ok)}/24")
            if sigma > 0: gesamt.append((fps, rpm, np.mean(np.abs(f[ok])), np.max(np.abs(f[ok]))))
