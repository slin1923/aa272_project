import pandas as pd
import numpy as np
import folium
import math
import os

# ============================================================
# GLOBAL TUNING PARAMS
# ============================================================
MEAS_SIGMA   = 1.0    # [m] assumed GPS 1-sigma
ACCEL_SIGMA_H = 4.0   # [m/s^2] for H∞
ACCEL_SIGMA_K = 8.0   # [m/s^2] for KF
GAMMA        = 5e-4   # H∞ robustness

# ============================================================
# H∞ (u-inf) FILTER
# ============================================================

def hinf_filter_xy(times, x_meas, y_meas,
                   meas_sigma=MEAS_SIGMA,
                   accel_sigma=ACCEL_SIGMA_H,
                   gamma=GAMMA):
    """
    H-infinity (u-inf) filter for 2D GNSS tracking.
    State: [x, y, vx, vy]
    Measurement: [x, y]
    """
    times = np.asarray(times, dtype=float)
    x_meas = np.asarray(x_meas, dtype=float)
    y_meas = np.asarray(y_meas, dtype=float)

    n = 4  # [x, y, vx, vy]
    r = 2  # measurement [x, y]

    Q_weight = np.diag([1.0, 1.0, 0.1, 0.1])
    V = (meas_sigma ** 2) * np.eye(r)
    Vinv = np.linalg.inv(V)

    # Initial state
    xhat = np.zeros((n, 1))
    xhat[0, 0] = x_meas[0]
    xhat[1, 0] = y_meas[0]
    P = np.eye(n) * 10.0

    C = np.array([[1, 0, 0, 0],
                  [0, 1, 0, 0]], dtype=float)
    CT = C.T

    xhat_hist = [xhat.copy()]

    for k in range(1, len(times)):
        dt = max(times[k] - times[k - 1], 1e-3)

        # Constant-velocity model
        A = np.array([[1, 0, dt, 0],
                      [0, 1, 0, dt],
                      [0, 0, 1, 0],
                      [0, 0, 0, 1]], dtype=float)

        # Process noise from white acceleration
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        q = accel_sigma ** 2

        W = q * np.array([
            [dt4 / 4,      0.0,     dt3 / 2,      0.0],
            [0.0,      dt4 / 4,         0.0,  dt3 / 2],
            [dt3 / 2,      0.0,      dt2,         0.0],
            [0.0,      dt3 / 2,         0.0,      dt2]
        ])

        z = np.array([[x_meas[k]], [y_meas[k]]])

        # H∞ gain calculation
        CTVinv = CT @ Vinv
        CTVinvC = CTVinv @ C
        CTVinvCP = CTVinvC @ P

        QP = Q_weight @ P
        QPgamma = gamma * QP

        Linv = np.eye(n) - QPgamma + CTVinvCP
        L = np.linalg.inv(Linv)

        AP = A @ P
        APL = AP @ L
        K = (APL @ CT) @ Vinv

        xhat = (A @ xhat) + K @ (z - C @ xhat)
        P = (APL @ A.T) + W

        xhat_hist.append(xhat.copy())

    xhat_hist = np.stack(xhat_hist, axis=0)
    xf = xhat_hist[:, 0, 0]
    yf = xhat_hist[:, 1, 0]
    return xf, yf


# ============================================================
# STANDARD KALMAN FILTER
# ============================================================

def kalman_filter_xy(times, x_meas, y_meas,
                     meas_sigma=MEAS_SIGMA,
                     accel_sigma=ACCEL_SIGMA_K):
    """
    Classic discrete-time Kalman filter for 2D position.
    State: [x, y, vx, vy]
    Measurement: [x, y]
    """
    times = np.asarray(times, dtype=float)
    x_meas = np.asarray(x_meas, dtype=float)
    y_meas = np.asarray(y_meas, dtype=float)

    n = 4
    r = 2

    R = (meas_sigma ** 2) * np.eye(r)

    # Initial state
    xhat = np.zeros((n, 1))
    xhat[0, 0] = x_meas[0]
    xhat[1, 0] = y_meas[0]
    P = np.eye(n) * 10.0

    C = np.array([[1, 0, 0, 0],
                  [0, 1, 0, 0]], dtype=float)
    CT = C.T

    xhat_hist = [xhat.copy()]

    for k in range(1, len(times)):
        dt = max(times[k] - times[k - 1], 1e-3)

        A = np.array([[1, 0, dt, 0],
                      [0, 1, 0, dt],
                      [0, 0, 1, 0],
                      [0, 0, 0, 1]], dtype=float)

        # Process noise from white acceleration
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        q = accel_sigma ** 2

        Q = q * np.array([
            [dt4 / 4,      0.0,     dt3 / 2,      0.0],
            [0.0,      dt4 / 4,         0.0,  dt3 / 2],
            [dt3 / 2,      0.0,      dt2,         0.0],
            [0.0,      dt3 / 2,         0.0,      dt2]
        ])

        z = np.array([[x_meas[k]], [y_meas[k]]])

        # Prediction
        x_pred = A @ xhat
        P_pred = A @ P @ A.T + Q

        # Update
        S = C @ P_pred @ CT + R
        K = P_pred @ CT @ np.linalg.inv(S)
        y_res = z - C @ x_pred
        xhat = x_pred + K @ y_res
        P = (np.eye(n) - K @ C) @ P_pred

        xhat_hist.append(xhat.copy())

    xhat_hist = np.stack(xhat_hist, axis=0)
    xf = xhat_hist[:, 0, 0]
    yf = xhat_hist[:, 1, 0]
    return xf, yf


# ============================================================
# PROCESS F1–F4
# ============================================================

R_EARTH = 6378137.0
files = ["data/F1_gps.csv", "data/F2_gps.csv", "data/F3_gps.csv", "data/F4_gps.csv"]

for fname in files:
    if not os.path.exists(fname):
        print(f"Skipping {fname} (not found)")
        continue

    print(f"Processing {fname} ...")
    df = pd.read_csv(fname)

    # Convert timestamp "0:00:00.03" → seconds
    if "Timestamp" in df.columns:
        t_rel = pd.to_timedelta(df["Timestamp"]).dt.total_seconds().values
    else:
        # fallback: assume 1 Hz if no timestamp column
        t_rel = np.arange(len(df), dtype=float)

    lat = df["Latitude"].values
    lon = df["Longitude"].values

    if len(lat) < 2:
        print(f"Not enough points in {fname}, skipping.")
        continue

    # Reference point + local projection
    lat0 = math.radians(lat[0])
    lon0 = math.radians(lon[0])
    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)

    dx = R_EARTH * (lon_rad - lon0) * math.cos(lat0)
    dy = R_EARTH * (lat_rad - lat0)

    # --- Run filters ---
    xf_h, yf_h = hinf_filter_xy(t_rel, dx, dy)
    xf_k, yf_k = kalman_filter_xy(t_rel, dx, dy)

    # Back to lat/lon
    lat_h = np.degrees((yf_h / R_EARTH) + lat0)
    lon_h = np.degrees((xf_h / (R_EARTH * math.cos(lat0))) + lon0)

    lat_k = np.degrees((yf_k / R_EARTH) + lat0)
    lon_k = np.degrees((xf_k / (R_EARTH * math.cos(lat0))) + lon0)

    df["lat_hinf"] = lat_h
    df["lon_hinf"] = lon_h
    df["lat_kf"] = lat_k
    df["lon_kf"] = lon_k

    # Save CSV
    base = os.path.splitext(fname)[0]
    out_csv = f"{base}_filters.csv"
    df.to_csv(out_csv, index=False)
    print(f"  Saved: {out_csv}")

    # ---------------- MAP ----------------
    center_lat = float(np.mean(lat_h))
    center_lon = float(np.mean(lon_h))

    m = folium.Map(location=[center_lat, center_lon], zoom_start=16)

    # Raw GPS points
    for la, lo in zip(lat, lon):
        folium.CircleMarker(
            location=[la, lo],
            radius=2,
            color="gray",
            fill=True,
            fill_opacity=0.5
        ).add_to(m)

    # H∞ filtered track (blue)
    folium.PolyLine(
        list(zip(lat_h, lon_h)),
        color="blue",
        weight=3,
        opacity=0.9,
        tooltip=f"{base}: H∞ filtered"
    ).add_to(m)

    # Kalman filtered track (orange)
    folium.PolyLine(
        list(zip(lat_k, lon_k)),
        color="orange",
        weight=3,
        opacity=0.9,
        tooltip=f"{base}: Kalman filtered"
    ).add_to(m)

    # Start / End markers (use H∞ track)
    folium.Marker(
        [lat_h[0], lon_h[0]],
        popup="Start (filtered)",
        icon=folium.Icon(color="green")
    ).add_to(m)

    folium.Marker(
        [lat_h[-1], lon_h[-1]],
        popup="End (filtered)",
        icon=folium.Icon(color="red")
    ).add_to(m)

    # Legend
    legend_html = f"""
         <div style="
           position: fixed; 
           bottom: 20px; left: 20px; width: 260px; 
           background-color: white;
           border:2px solid grey; z-index:9999; 
           font-size:14px;
           padding: 10px;
           ">
           <b>Legend – {base}</b><br>
           <i style="background:gray; width:12px; height:12px; 
                     float:left; margin-right:8px; opacity:0.6"></i>
           Raw GPS Points<br>
           <i style="background:blue; width:12px; height:12px; 
                     float:left; margin-right:8px;"></i>
           H∞ Filtered Track<br>
           <i style="background:orange; width:12px; height:12px; 
                     float:left; margin-right:8px;"></i>
           Kalman Filtered Track<br>
           <i style="background:green; width:12px; height:12px; 
                     float:left; margin-right:8px;"></i>
           Start Point<br>
           <i style="background:red; width:12px; height:12px; 
                     float:left; margin-right:8px;"></i>
           End Point<br>
           <br style="clear:both;">
           <small>MEAS_SIGMA={MEAS_SIGMA}, ACCEL_SIGMA_H={ACCEL_SIGMA_H}, ACCEL_SIGMA_K={ACCEL_SIGMA_K}, γ={GAMMA}</small>
         </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    out_html = f"{base}_filters_map.html"
    m.save(out_html)
    print(f"  Saved: {out_html}")

print("Done.")
