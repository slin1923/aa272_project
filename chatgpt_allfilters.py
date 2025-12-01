import pandas as pd
import numpy as np
import folium
from folium import Element
import matplotlib.pyplot as plt

# -------------------------------------------------
# 0. Paths
# -------------------------------------------------
raw_path  = "SDC_data/device_gnss_1.csv"
filt_path = "SDC_output/filtered_positions_with_geo.csv"

# -------------------------------------------------
# 1. Load RAW data and pull time + ECEF WLS positions
# -------------------------------------------------
df = pd.read_csv(raw_path)

cols = [
    "ArrivalTimeNanosSinceGpsEpoch",
    "WlsPositionXEcefMeters",
    "WlsPositionYEcefMeters",
    "WlsPositionZEcefMeters",
]
traj = df[cols].dropna().copy()

t_nanos = traj["ArrivalTimeNanosSinceGpsEpoch"].values
t = (t_nanos - t_nanos[0]) * 1e-9   # seconds from start

x = traj["WlsPositionXEcefMeters"].values
y = traj["WlsPositionYEcefMeters"].values
z = traj["WlsPositionZEcefMeters"].values

# -------------------------------------------------
# 2. ECEF -> geodetic (lat, lon, h) for RAW path
# -------------------------------------------------
# WGS-84
a = 6378137.0
f = 1 / 298.257223563
e2 = f * (2 - f)

def ecef_to_geodetic(x, y, z):
    """
    Vectorized ECEF -> (lat, lon, h)
    lat, lon in radians, h in meters.
    """
    b = a * (1 - f)
    ep2 = (a*a - b*b) / (b*b)
    p = np.sqrt(x*x + y*y)
    th = np.arctan2(a*z, b*p)
    lon = np.arctan2(y, x)
    lat = np.arctan2(
        z + ep2*b*np.sin(th)**3,
        p - e2*a*np.cos(th)**3
    )
    N = a / np.sqrt(1 - e2*np.sin(lat)**2)
    h = p/np.cos(lat) - N
    return lat, lon, h

lat_raw_rad, lon_raw_rad, h_raw = ecef_to_geodetic(x, y, z)
lat_raw_deg = np.degrees(lat_raw_rad)
lon_raw_deg = np.degrees(lon_raw_rad)
raw_coords = list(zip(lat_raw_deg, lon_raw_deg))

# -------------------------------------------------
# 3. ENU helpers
# -------------------------------------------------
def ecef_to_enu(x, y, z, x0, y0, z0):
    """
    ECEF -> ENU relative to reference (x0, y0, z0).
    Returns E, N, U arrays.
    """
    lat0, lon0, h0 = ecef_to_geodetic(x0, y0, z0)
    slat, clat = np.sin(lat0), np.cos(lat0)
    slon, clon = np.sin(lon0), np.cos(lon0)

    R = np.array([
        [-slon,          clon,          0      ],
        [-slat*clon, -slat*slon,   clat],
        [ clat*clon,  clat*slon,   slat],
    ])

    diff = np.vstack([x - x0, y - y0, z - z0])
    enu = R @ diff
    return enu[0], enu[1], enu[2]   # E, N, U

def enu_to_ecef(E, N, U, x0, y0, z0):
    """
    ENU -> ECEF given reference (x0, y0, z0).
    """
    lat0, lon0, h0 = ecef_to_geodetic(x0, y0, z0)
    slat, clat = np.sin(lat0), np.cos(lat0)
    slon, clon = np.sin(lon0), np.cos(lon0)

    R = np.array([
        [-slon,          clon,          0      ],
        [-slat*clon, -slat*slon,   clat],
        [ clat*clon,  clat*slon,   slat],
    ])

    enu = np.vstack([E, N, U])
    diff = R.T @ enu
    x = x0 + diff[0]
    y = y0 + diff[1]
    z = z0 + diff[2]
    return x, y, z

# -------------------------------------------------
# 4. Build ENU track relative to mean ECEF (for map H∞)
# -------------------------------------------------
x0 = x.mean()
y0 = y.mean()
z0 = z.mean()

E, Nn, U = ecef_to_enu(x, y, z, x0, y0, z0)

# -------------------------------------------------
# 5. H-infinity (u-inf) filter on ENU (E, N)
# -------------------------------------------------
def hinf_filter_xy(times, x_meas, y_meas,
                   meas_sigma=1.0,
                   accel_sigma=1.0,
                   gamma=5e-4):
    """
    H-infinity (u-inf) filter for 2D tracking.
    State: [x, y, vx, vy]
    Meas:  [x, y]
    """
    times = np.asarray(times, dtype=float)
    x_meas = np.asarray(x_meas, dtype=float)
    y_meas = np.asarray(y_meas, dtype=float)

    n = 4
    r = 2
    H = np.array([[1, 0, 0, 0],
                  [0, 1, 0, 0]])
    R = (meas_sigma ** 2) * np.eye(r)

    x_est = np.zeros((len(times), n))
    P = np.eye(n) * 1000.0

    # init
    x_est[0, 0] = x_meas[0]
    x_est[0, 1] = y_meas[0]

    for k in range(1, len(times)):
        dt = times[k] - times[k-1]
        if dt <= 0:
            dt = 1e-2
        if dt > 10:
            dt = 10.0

        F = np.array([[1, 0, dt, 0],
                      [0, 1, 0, dt],
                      [0, 0, 1,  0],
                      [0, 0, 0,  1]])

        G = np.array([[0.5*dt*dt, 0],
                      [0, 0.5*dt*dt],
                      [dt, 0],
                      [0, dt]])
        Q = (accel_sigma ** 2) * np.eye(2)
        Qk = G @ Q @ G.T

        # predict
        x_pred = F @ x_est[k-1]
        P_pred = F @ P @ F.T + Qk

        # update
        z = np.array([x_meas[k], y_meas[k]])
        S = H @ P_pred @ H.T + R

        S_gamma = S - (1.0 / gamma) * np.eye(r)
        try:
            np.linalg.cholesky(S_gamma)
        except np.linalg.LinAlgError:
            S_gamma = S  # fallback to KF

        K = P_pred @ H.T @ np.linalg.inv(S_gamma)
        x_new = x_pred + K @ (z - H @ x_pred)
        P_new = P_pred - K @ H @ P_pred

        x_est[k] = x_new
        P = P_new

    return x_est

# Run H∞ for map (using raw_path ENU)
x_state = hinf_filter_xy(
    t,
    E, Nn,
    meas_sigma=1.0,
    accel_sigma=0.5,
    gamma=5e-4
)

E_hinf = x_state[:, 0]
N_hinf = x_state[:, 1]
U_hinf = U.copy()

# Convert H∞ ENU -> ECEF -> geodetic for map
x_hinf, y_hinf, z_hinf = enu_to_ecef(E_hinf, N_hinf, U_hinf, x0, y0, z0)
lat_hinf_rad, lon_hinf_rad, h_hinf = ecef_to_geodetic(x_hinf, y_hinf, z_hinf)
lat_hinf_deg = np.degrees(lat_hinf_rad)
lon_hinf_deg = np.degrees(lon_hinf_rad)
hinf_coords = list(zip(lat_hinf_deg, lon_hinf_deg))

# -------------------------------------------------
# 6. Load SDC_output filtered & GT ENU (for filter comparison)
# -------------------------------------------------
df_sdc = pd.read_csv(filt_path)

lat_sdc_deg = df_sdc["lat_filt"].values
lon_sdc_deg = df_sdc["lon_filt"].values
sdc_coords = list(zip(lat_sdc_deg, lon_sdc_deg))

t_sdc   = df_sdc["time_s"].values
e_raw_s = df_sdc["e_raw"].values
n_raw_s = df_sdc["n_raw"].values
u_raw_s = df_sdc["u_raw"].values

e_sdc   = df_sdc["e_filt"].values
n_sdc   = df_sdc["n_filt"].values
u_sdc   = df_sdc["u_filt"].values

gt_e    = df_sdc["gt_e"].values
gt_n    = df_sdc["gt_n"].values
gt_u    = df_sdc["gt_u"].values

lat_raw_sdc = df_sdc["lat_raw"].values
lon_raw_sdc = df_sdc["lon_raw"].values

# -------------------------------------------------
# 7. UKF implementation
# -------------------------------------------------
def ukf_filter_xy(times, x_meas, y_meas,
                  meas_sigma=1.0,
                  accel_sigma=0.5,
                  alpha=0.1, beta=2.0, kappa=0.0):
    """
    Unscented Kalman Filter for 2D tracking.
    State: [x, y, vx, vy]
    Meas:  [x, y]
    """
    times = np.asarray(times, dtype=float)
    x_meas = np.asarray(x_meas, dtype=float)
    y_meas = np.asarray(y_meas, dtype=float)

    n = 4
    r = 2
    H = np.array([[1, 0, 0, 0],
                  [0, 1, 0, 0]])
    R = (meas_sigma ** 2) * np.eye(r)

    lam = alpha**2 * (n + kappa) - n
    c = n + lam
    wm = np.full(2*n + 1, 1.0 / (2*c))
    wc = np.full(2*n + 1, 1.0 / (2*c))
    wm[0] = lam / c
    wc[0] = lam / c + (1 - alpha**2 + beta)
    gamma = np.sqrt(c)

    x_est = np.zeros((len(times), n))
    P = np.eye(n) * 1000.0

    # init
    x_est[0, 0] = x_meas[0]
    x_est[0, 1] = y_meas[0]

    for k in range(1, len(times)):
        dt = times[k] - times[k-1]
        if dt <= 0:
            dt = 1e-2
        if dt > 10:
            dt = 10.0

        F = np.array([[1, 0, dt, 0],
                      [0, 1, 0, dt],
                      [0, 0, 1,  0],
                      [0, 0, 0,  1]])

        G = np.array([[0.5*dt*dt, 0],
                      [0, 0.5*dt*dt],
                      [dt, 0],
                      [0, dt]])
        Q = (accel_sigma ** 2) * np.eye(2)
        Qk = G @ Q @ G.T

        # Sigma points
        try:
            S = np.linalg.cholesky(P)
        except np.linalg.LinAlgError:
            S = np.linalg.cholesky(P + 1e-6*np.eye(n))
        X = np.zeros((2*n + 1, n))
        X[0] = x_est[k-1]
        for i in range(n):
            X[i+1]   = x_est[k-1] + gamma * S[:, i]
            X[i+1+n] = x_est[k-1] - gamma * S[:, i]

        # Predict sigma points
        for i in range(2*n + 1):
            X[i] = F @ X[i]

        # Predicted mean/cov
        x_pred = np.sum(wm[:, None] * X, axis=0)
        P_pred = np.zeros((n, n))
        for i in range(2*n + 1):
            dx = (X[i] - x_pred).reshape(-1, 1)
            P_pred += wc[i] * (dx @ dx.T)
        P_pred += Qk

        # Predict measurement
        Z = np.zeros((2*n + 1, r))
        for i in range(2*n + 1):
            Z[i] = H @ X[i]

        z_pred = np.sum(wm[:, None] * Z, axis=0)
        P_zz = np.zeros((r, r))
        P_xz = np.zeros((n, r))
        for i in range(2*n + 1):
            dz = (Z[i] - z_pred).reshape(-1, 1)
            dx = (X[i] - x_pred).reshape(-1, 1)
            P_zz += wc[i] * (dz @ dz.T)
            P_xz += wc[i] * (dx @ dz.T)
        P_zz += R

        # Update
        K = P_xz @ np.linalg.inv(P_zz)
        z = np.array([x_meas[k], y_meas[k]])
        x_new = x_pred + K @ (z - z_pred)
        P_new = P_pred - K @ P_zz @ K.T

        x_est[k] = x_new
        P = P_new

    return x_est

# -------------------------------------------------
# 8. Fixed Particle Filter (simpler, more stable)
# -------------------------------------------------
def particle_filter_xy(times, x_meas, y_meas,
                       meas_sigma=1.0,
                       accel_sigma=0.5,
                       Np=500):
    """
    Bootstrap particle filter for 2D tracking.
    State: [x, y, vx, vy]
    Meas:  [x, y]
    Simple constant-accel model with explicit accel noise.
    """
    times = np.asarray(times, dtype=float)
    x_meas = np.asarray(x_meas, dtype=float)
    y_meas = np.asarray(y_meas, dtype=float)

    n = 4
    r = 2
    H = np.array([[1, 0, 0, 0],
                  [0, 1, 0, 0]])

    # init particles around first measurement
    particles = np.zeros((Np, n))
    particles[:, 0] = x_meas[0] + np.random.randn(Np) * meas_sigma
    particles[:, 1] = y_meas[0] + np.random.randn(Np) * meas_sigma
    particles[:, 2] = np.random.randn(Np) * 1.0
    particles[:, 3] = np.random.randn(Np) * 1.0

    weights = np.ones(Np) / Np
    x_est = np.zeros((len(times), n))
    x_est[0] = np.average(particles, axis=0, weights=weights)

    for k in range(1, len(times)):
        dt = times[k] - times[k-1]
        if dt <= 0:
            dt = 1e-2
        if dt > 10:
            dt = 10.0

        # process noise: acceleration in x,y
        ax = np.random.randn(Np) * accel_sigma
        ay = np.random.randn(Np) * accel_sigma

        # propagate particles (constant accel in each coord)
        particles[:, 0] += particles[:, 2] * dt + 0.5 * ax * dt * dt
        particles[:, 1] += particles[:, 3] * dt + 0.5 * ay * dt * dt
        particles[:, 2] += ax * dt
        particles[:, 3] += ay * dt

        # measurement update
        z = np.array([x_meas[k], y_meas[k]])
        z_pred = (H @ particles.T).T
        dz = z - z_pred  # (Np, 2)

        # log-likelihood to avoid numerical issues
        invR = 1.0 / (meas_sigma ** 2)
        sq_maha = (dz[:, 0]**2 + dz[:, 1]**2) * invR
        log_w = -0.5 * sq_maha

        # normalize in log-space
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        w_sum = np.sum(w)
        if w_sum <= 0 or not np.isfinite(w_sum):
            weights[:] = 1.0 / Np
        else:
            weights = w / w_sum

        # estimate
        x_est[k] = np.average(particles, axis=0, weights=weights)

        # resample (multinomial)
        idx = np.random.choice(Np, size=Np, p=weights)
        particles = particles[idx]
        weights = np.ones(Np) / Np

    return x_est

# -------------------------------------------------
# 9. Run filters on SDC ENU for comparison
# -------------------------------------------------
# H∞
x_state_sdc = hinf_filter_xy(
    t_sdc,
    e_raw_s, n_raw_s,
    meas_sigma=1.0,
    accel_sigma=0.5,
    gamma=5e-4
)
e_hinf_s = x_state_sdc[:, 0]
n_hinf_s = x_state_sdc[:, 1]
u_hinf_s = u_raw_s.copy()

# UKF
x_state_ukf = ukf_filter_xy(
    t_sdc,
    e_raw_s, n_raw_s,
    meas_sigma=1.0,
    accel_sigma=0.5
)
e_ukf_s = x_state_ukf[:, 0]
n_ukf_s = x_state_ukf[:, 1]
u_ukf_s = u_raw_s.copy()

# Particle Filter
x_state_pf = particle_filter_xy(
    t_sdc,
    e_raw_s, n_raw_s,
    meas_sigma=1.5,    # a bit looser than 1.0 helps PF
    accel_sigma=0.5,
    Np=500
)
e_pf_s = x_state_pf[:, 0]
n_pf_s = x_state_pf[:, 1]
u_pf_s = u_raw_s.copy()

# -------------------------------------------------
# 10. Error metrics and plots (vs ground truth)
# -------------------------------------------------
def compute_errors(ex, nx, ux, label):
    err_3d = np.sqrt((ex - gt_e)**2 + (nx - gt_n)**2 + (ux - gt_u)**2)
    err_2d = np.sqrt((ex - gt_e)**2 + (nx - gt_n)**2)
    rmse_3d = float(np.sqrt(np.mean(err_3d**2)))
    rmse_2d = float(np.sqrt(np.mean(err_2d**2)))
    mae_3d = float(np.mean(np.abs(err_3d)))
    mae_2d = float(np.mean(np.abs(err_2d)))
    print(f"{label} RMSE 3D: {rmse_3d:.3f} m, RMSE 2D: {rmse_2d:.3f} m")
    print(f"{label} MAE  3D: {mae_3d:.3f} m, MAE  2D: {mae_2d:.3f} m\n")
    return err_3d, err_2d

err_raw_3d,  err_raw_2d  = compute_errors(e_raw_s,  n_raw_s,  u_raw_s,  "Raw WLS")
err_hinf_3d, err_hinf_2d = compute_errors(e_hinf_s, n_hinf_s, u_hinf_s, "H∞ filter")
err_ukf_3d,  err_ukf_2d  = compute_errors(e_ukf_s,  n_ukf_s,  u_ukf_s,  "UKF")
err_pf_3d,   err_pf_2d   = compute_errors(e_pf_s,   n_pf_s,   u_pf_s,   "Particle")
err_sdc_3d,  err_sdc_2d  = compute_errors(e_sdc,    n_sdc,    u_sdc,    "SDC filtered")



# Velocity & acceleration from ENU (finite differences)
def diff_central(t, x):
    """Central differences for velocity; forward/backward at ends."""
    v = np.zeros_like(x)
    v[0]  = (x[1]  - x[0])   / (t[1]  - t[0])
    v[-1] = (x[-1] - x[-2]) / (t[-1] - t[-2])
    dt = t[2:] - t[:-2]
    v[1:-1] = (x[2:] - x[:-2]) / dt
    return v

def vel_acc_from_pos(t, e, n, u):
    ve = diff_central(t, e)
    vn = diff_central(t, n)
    vu = diff_central(t, u)
    vmag = np.sqrt(ve**2 + vn**2 + vu**2)

    ae = diff_central(t, ve)
    an = diff_central(t, vn)
    au = diff_central(t, vu)
    amag = np.sqrt(ae**2 + an**2 + au**2)
    return vmag, amag

v_raw,  a_raw  = vel_acc_from_pos(t_sdc, e_raw_s,  n_raw_s,  u_raw_s)
v_hinf, a_hinf = vel_acc_from_pos(t_sdc, e_hinf_s, n_hinf_s, u_hinf_s)
v_ukf,  a_ukf  = vel_acc_from_pos(t_sdc, e_ukf_s,  n_ukf_s,  u_ukf_s)
v_pf,   a_pf   = vel_acc_from_pos(t_sdc, e_pf_s,   n_pf_s,   u_pf_s)
v_sdc,  a_sdc  = vel_acc_from_pos(t_sdc, e_sdc,    n_sdc,    u_sdc)



# -------------------------------------------------
# 11. Build Folium map with RAW + H∞ + UKF + PF + SDC
# -------------------------------------------------
# Approximate UKF & PF lat/lon using raw SDC lat/lon + ENU deltas
lat0_rad = np.radians(lat_sdc_deg.mean())
meters_per_deg_lat = 111320.0
meters_per_deg_lon = meters_per_deg_lat * np.cos(lat0_rad)

dE_ukf = e_ukf_s - e_raw_s
dN_ukf = n_ukf_s - n_raw_s
dLat_ukf = dN_ukf / meters_per_deg_lat
dLon_ukf = dE_ukf / meters_per_deg_lon
lat_ukf_deg = lat_raw_sdc + dLat_ukf
lon_ukf_deg = lon_raw_sdc + dLon_ukf

dE_pf = e_pf_s - e_raw_s
dN_pf = n_pf_s - n_raw_s
dLat_pf = dN_pf / meters_per_deg_lat
dLon_pf = dE_pf / meters_per_deg_lon
lat_pf_deg = lat_raw_sdc + dLat_pf
lon_pf_deg = lon_raw_sdc + dLon_pf

ukf_coords = list(zip(lat_ukf_deg, lon_ukf_deg))
pf_coords  = list(zip(lat_pf_deg,  lon_pf_deg))

all_lat = np.concatenate([
    lat_raw_deg, lat_hinf_deg,
    lat_sdc_deg, lat_ukf_deg, lat_pf_deg
])
all_lon = np.concatenate([
    lon_raw_deg, lon_hinf_deg,
    lon_sdc_deg, lon_ukf_deg, lon_pf_deg
])

center_lat = float(all_lat.mean())
center_lon = float(all_lon.mean())

m = folium.Map(location=[center_lat, center_lon],
               zoom_start=12,
               tiles="OpenStreetMap")

# Raw WLS path (ECEF->lat/lon)
folium.PolyLine(
    locations=raw_coords,
    weight=3,
    opacity=0.6,
    color="blue",
    tooltip="Raw WLS"
).add_to(m)

# H∞-filtered path (ECEF->lat/lon)
folium.PolyLine(
    locations=hinf_coords,
    weight=3,
    opacity=0.9,
    color="red",
    tooltip="H∞ filtered"
).add_to(m)

# UKF path (from SDC ENU)
folium.PolyLine(
    locations=ukf_coords,
    weight=3,
    opacity=0.9,
    color="purple",
    tooltip="UKF"
).add_to(m)

# Particle filter path
folium.PolyLine(
    locations=pf_coords,
    weight=3,
    opacity=0.9,
    color="orange",
    tooltip="Particle filter"
).add_to(m)

# SDC_output filtered path
folium.PolyLine(
    locations=sdc_coords,
    weight=3,
    opacity=0.9,
    color="green",
    tooltip="SDC filtered (file)"
).add_to(m)

# Start/end markers from raw
if raw_coords:
    folium.Marker(raw_coords[0],  popup="Start (raw)").add_to(m)
    folium.Marker(raw_coords[-1], popup="End (raw)").add_to(m)

# Legend
legend_html = """
<div style="
 position: fixed;
 bottom: 50px;
 left: 50px;
 z-index: 9999;
 font-size: 14px;
 background-color: white;
 padding: 10px;
 border: 2px solid grey;
 ">
<b>Legend</b><br>
<span style="color:blue;">&#9632;</span> Raw WLS<br>
<span style="color:red;">&#9632;</span> H&#8734; filtered<br>
<span style="color:purple;">&#9632;</span> UKF<br>
<span style="color:orange;">&#9632;</span> Particle filter<br>
<span style="color:green;">&#9632;</span> SDC filtered (file)
</div>
"""
m.get_root().html.add_child(Element(legend_html))

m.save("gnss_path_map_all_filters.html")
print("Saved map to gnss_path_map_all_filters.html")

# Horizontal error vs time
plt.figure(figsize=(8, 4))
plt.plot(t_sdc, err_raw_2d,  label="Raw WLS")
plt.plot(t_sdc, err_hinf_2d, label="H∞ filter")
plt.plot(t_sdc, err_ukf_2d,  label="UKF")
plt.plot(t_sdc, err_pf_2d,   label="Particle")
plt.plot(t_sdc, err_sdc_2d,  label="SDC filtered")
plt.xlabel("Time [s]")
plt.ylabel("Horizontal error [m]")
plt.title("Horizontal position error vs ground truth")
plt.ylim(bottom=0, top=20)
plt.legend()
plt.tight_layout()
plt.savefig("horizontal_error_vs_time.png", dpi=300)
plt.show()
plt.close()

# Histogram of 3D error
plt.figure(figsize=(8, 4))
plt.hist(err_raw_3d,  bins=50, alpha=0.4, label="Raw WLS")
plt.hist(err_hinf_3d, bins=50, alpha=0.4, label="H∞ filter")
plt.hist(err_ukf_3d,  bins=50, alpha=0.4, label="UKF")
plt.hist(err_pf_3d,   bins=50, alpha=0.4, label="Particle")
plt.hist(err_sdc_3d,  bins=50, alpha=0.4, label="SDC filtered")
plt.xlabel("3D error [m]")
plt.ylabel("Count")
plt.title("Distribution of 3D position errors")
plt.legend()
plt.xlim(left=0, right=100)
plt.tight_layout()
plt.savefig("error_hist_3d.png", dpi=300)
plt.show()
plt.close()

# Speed vs time
plt.figure(figsize=(8, 4))
plt.plot(t_sdc, v_raw,  label="Raw WLS")
plt.plot(t_sdc, v_hinf, label="H∞ filter")
plt.plot(t_sdc, v_ukf,  label="UKF")
plt.plot(t_sdc, v_pf,   label="Particle")
plt.plot(t_sdc, v_sdc,  label="SDC filtered")
plt.xlabel("Time [s]")
plt.ylabel("Speed [m/s]")
plt.title("Estimated speed vs time")
plt.legend()
plt.ylim(bottom=0, top=50)
plt.tight_layout()
plt.savefig("speed_vs_time.png", dpi=300)
plt.show()
plt.close()

# Acceleration vs time
plt.figure(figsize=(8, 4))
plt.plot(t_sdc, a_raw,  label="Raw WLS")
plt.plot(t_sdc, a_hinf, label="H∞ filter")
plt.plot(t_sdc, a_ukf,  label="UKF")
plt.plot(t_sdc, a_pf,   label="Particle")
plt.plot(t_sdc, a_sdc,  label="SDC filtered")
plt.xlabel("Time [s]")
plt.ylabel("Acceleration magnitude [m/s²]")
plt.title("Estimated acceleration vs time")
plt.legend()
plt.ylim(bottom=0, top=10)
plt.tight_layout()
plt.savefig("accel_vs_time.png", dpi=300)
plt.show()
plt.close()
