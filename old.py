import numpy as np
import folium
import math

# ----------------------------------------------------------------------
# 1. Load GNSS Fix data from file
# ----------------------------------------------------------------------
FILENAME = "data/gnss_log_hermit_gulch_trail.txt"

times = []
lats = []
lons = []

with open(FILENAME, "r") as f:
    for line in f:
        if not line.startswith("Fix,GPS"):
            continue
        parts = line.strip().split(",")
        if len(parts) < 9:
            continue
        try:
            lat = float(parts[2])
            lon = float(parts[3])
            t_ms = int(parts[8])  # UnixTimeMillis
        except ValueError:
            continue

        lats.append(lat)
        lons.append(lon)
        times.append(t_ms / 1000.0)  # seconds

times = np.array(times)
lats = np.array(lats)
lons = np.array(lons)

if len(times) < 2:
    raise RuntimeError("Not enough GPS Fix samples found in file.")

# ----------------------------------------------------------------------
# 2. Convert lat/lon to local tangent-plane coordinates (meters)
#    Simple equirectangular approximation around first point
# ----------------------------------------------------------------------
R_EARTH = 6378137.0  # meters
lat0 = np.deg2rad(lats[0])
lon0 = np.deg2rad(lons[0])

lat_rad = np.deg2rad(lats)
lon_rad = np.deg2rad(lons)

dx = R_EARTH * (lon_rad - lon0) * math.cos(lat0)
dy = R_EARTH * (lat_rad - lat0)

# ----------------------------------------------------------------------
# 3. u-∞ (H∞) filter setup
#    State: [x, y, vx, vy]^T
#    Measurement: [x, y]^T
#    Discrete-time constant-velocity model with H∞ recursion
#    Based on Daniel Simon's H∞ tutorial implementation.
# ----------------------------------------------------------------------

n = 4  # state dimension
r = 2  # measurement dimension

# Weighting matrices (tunable)
Q_weight = np.diag([1.0, 1.0, 0.1, 0.1])  # state weighting in cost J
meas_sigma = 5.0  # meters (rough guess)
V = (meas_sigma ** 2) * np.eye(r)         # measurement weighting
Vinv = np.linalg.inv(V)

# Process noise covariance W (will be recomputed per-step using dt)
accel_sigma = 1.0  # m/s^2 (tunable)

# H∞ design parameter gamma (smaller -> more conservative / robust)
gamma = 1e-2

# Initial state (at first sample)
xhat = np.zeros((n, 1))
xhat[0, 0] = dx[0]
xhat[1, 0] = dy[0]
xhat[2, 0] = 0.0
xhat[3, 0] = 0.0

# Initial covariance
P = np.eye(n) * 10.0

# Measurement matrix
C = np.array([[1, 0, 0, 0],
              [0, 1, 0, 0]], dtype=float)
CT = C.T

# Storage for filtered states
xhat_hist = [xhat.copy()]

# ----------------------------------------------------------------------
# 4. Run the H∞ filter over all measurements
# ----------------------------------------------------------------------
for k in range(1, len(times)):
    dt = max(times[k] - times[k - 1], 1e-3)  # avoid zero dt

    # State transition matrix (constant velocity)
    A = np.array([[1, 0, dt, 0],
                  [0, 1, 0, dt],
                  [0, 0, 1, 0],
                  [0, 0, 0, 1]], dtype=float)

    # Continuous white-accel noise discretization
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

    # Current measurement in local frame
    z = np.array([[dx[k]], [dy[k]]])

    # ---- H∞ gain computation (Daniel Simon Listing 1 style) ----
    # Precompute matrix terms
    CTVinv = CT @ Vinv
    CTVinvC = CTVinv @ C
    CTVinvCP = CTVinvC @ P

    QP = Q_weight @ P
    QPgamma = gamma * QP

    EYE = np.eye(n)
    Linv = EYE - QPgamma + CTVinvCP
    L = np.linalg.inv(Linv)

    AP = A @ P
    APL = AP @ L
    APLCT = APL @ CT
    K = APLCT @ Vinv  # H∞ gain

    # ---- State update ----
    Cxhat = C @ xhat
    y_minus_Cxhat = z - Cxhat
    Axhat = A @ xhat
    xhat = Axhat + K @ y_minus_Cxhat

    # ---- Covariance update ----
    AT = A.T
    APLAT = APL @ AT
    P = APLAT + W

    xhat_hist.append(xhat.copy())

xhat_hist = np.stack(xhat_hist, axis=0)  # shape (N,4,1)
xf = xhat_hist[:, 0, 0]
yf = xhat_hist[:, 1, 0]

# ----------------------------------------------------------------------
# 5. Convert filtered XY back to lat/lon
# ----------------------------------------------------------------------
lat_f = (yf / R_EARTH) + lat0
lon_f = (xf / (R_EARTH * math.cos(lat0))) + lon0

lat_f_deg = np.rad2deg(lat_f)
lon_f_deg = np.rad2deg(lon_f)

# ----------------------------------------------------------------------
# 6. Make an interactive map with raw & filtered traces
# ----------------------------------------------------------------------
center_lat = float(np.mean(lat_f_deg))
center_lon = float(np.mean(lon_f_deg))

m = folium.Map(location=[center_lat, center_lon], zoom_start=17)

# Raw measurements (light markers)
for la, lo in zip(lats, lons):
    folium.CircleMarker(
        location=[la, lo],
        radius=2,
        color="gray",
        fill=True,
        fill_opacity=0.5,
    ).add_to(m)

# Filtered polyline
folium.PolyLine(
    list(zip(lat_f_deg, lon_f_deg)),
    color="blue",
    weight=3,
    opacity=0.9,
    tooltip="H∞ filtered trajectory",
).add_to(m)

# Also mark start / end
folium.Marker(
    [lat_f_deg[0], lon_f_deg[0]],
    popup="Start (filtered)",
    icon=folium.Icon(color="green"),
).add_to(m)

folium.Marker(
    [lat_f_deg[-1], lon_f_deg[-1]],
    popup="End (filtered)",
    icon=folium.Icon(color="red"),
).add_to(m)

m.save("gnss_uinf_filtered_map.html")
print("Saved map to gnss_uinf_filtered_map.html")
