#!/usr/bin/env python3
"""
run_ekf_device_vs_gt.py

Usage:
  Place device_gnss.csv and ground_truth.csv in same folder and run:
    python run_ekf_device_vs_gt.py

Produces:
 - filtered_positions_with_geo.csv
 - plots: ENU tracks and residuals

Dependencies:
  pip install numpy pandas matplotlib
  (optional) pip install pyproj
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------- User parameters -----------------
DEVICE_CSV = "SDC_data/device_gnss_1.csv" # TO CHANGE!!!!!!!!!!
GT_CSV     = "SDC_data/ground_truth_1.csv" # TO CHANGE!!!!!!!!!!
OUT_CSV    = "SDC_output/filtered_positions_with_geo.csv"

# Kalman tuning
MEAS_VARIANCE = 0.1**2   # measurement variance in meters^2 per axis (uses WLS pos)
ACCEL_NOISE_STD = 0.5    # assumed accel noise std (m/s^2)
P0_POS = 100.0           # initial position variance (m^2)
P0_VEL = 25.0            # initial velocity variance (m^2/s^2)
# ---------------------------------------------------

# ---------- Helpers: reading & pruning ----------
def smart_read_csv(path):
    # try comma, fallback to tab
    try:
        df = pd.read_csv(path, sep=',', engine='python')
        if df.shape[1] <= 1:
            df = pd.read_csv(path, sep='\t', engine='python')
    except Exception:
        df = pd.read_csv(path, sep='\t', engine='python')
    return df

def prune_dataframe(df):
    # replace empty strings with NaN
    df = df.replace(r'^\s*$', np.nan, regex=True)
    # try numeric conversion where possible
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        except Exception:
            pass
    # drop all-NaN cols
    df = df.dropna(axis=1, how='all')
    # drop constant columns
    const_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if const_cols:
        df = df.drop(columns=const_cols)
    return df

# ---------- Collapse per-satellite rows -> per-epoch WLS pos ----------
def collapse_epochs(df):
    # pick time column
    if 'ArrivalTimeNanosSinceGpsEpoch' in df.columns:
        time_col = 'ArrivalTimeNanosSinceGpsEpoch'
    else:
        # try alternatives
        candidates = [c for c in df.columns if 'Arrival' in c or 'ChipsetElapsedRealtime' in c or 'Time' in c]
        if not candidates:
            raise ValueError("No suitable epoch/time column found in device_gnss.csv")
        time_col = candidates[0]

    pos_cols = ['WlsPositionXEcefMeters', 'WlsPositionYEcefMeters', 'WlsPositionZEcefMeters']
    for c in pos_cols:
        if c not in df.columns:
            raise ValueError(f"Missing expected WLS column: {c}")

    df = df.dropna(subset=pos_cols + [time_col])
    # Group by epoch time; keep first row per epoch (WLS repeated across satellites)
    grouped = df.groupby(time_col, sort=True, as_index=False).first()
    out = grouped[[time_col] + pos_cols].rename(columns={
        time_col: 'time_nanos',
        'WlsPositionXEcefMeters': 'x_ecef',
        'WlsPositionYEcefMeters': 'y_ecef',
        'WlsPositionZEcefMeters': 'z_ecef'
    })
    out['time_nanos'] = out['time_nanos'].astype(float)
    out = out.reset_index(drop=True)
    return out

# ---------- Geodesy: ECEF <-> LLA (pyproj optional, fallback implemented) ----------
def ecef_to_lla_pyproj(x, y, z):
    try:
        from pyproj import Transformer
        transformer = Transformer.from_crs("epsg:4978", "epsg:4979", always_xy=True)  # (x,y,z) -> (lon,lat,h)
        lon, lat, h = transformer.transform(x, y, z)
        return np.array(lat), np.array(lon), np.array(h)
    except Exception:
        return None

def ecef_to_lla_fallback(x, y, z):
    # iterative Bowring-like algorithm, returns lat (deg), lon (deg), h (m)
    a = 6378137.0
    f = 1 / 298.257223563
    e2 = f * (2 - f)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    lon = np.degrees(np.arctan2(y, x))
    p = np.sqrt(x**2 + y**2)
    lat = np.arctan2(z, p * (1 - e2))  # initial guess
    for _ in range(8):
        N = a / np.sqrt(1 - e2 * np.sin(lat)**2)
        h = p / np.cos(lat) - N
        lat = np.arctan2(z, p * (1 - e2 * (N / (N + h))))
    lat = np.degrees(lat)
    return lat, lon, h

def ecef_to_lla(x, y, z):
    out = ecef_to_lla_pyproj(x, y, z)
    if out is not None:
        return out
    return ecef_to_lla_fallback(x, y, z)

def lla_to_ecef(lat, lon, h):
    # lat/lon in degrees
    a = 6378137.0
    f = 1 / 298.257223563
    e2 = f * (2 - f)
    lat = np.radians(lat); lon = np.radians(lon)
    N = a / np.sqrt(1 - e2 * np.sin(lat)**2)
    x = (N + h) * np.cos(lat) * np.cos(lon)
    y = (N + h) * np.cos(lat) * np.sin(lon)
    z = (N * (1 - e2) + h) * np.sin(lat)
    return x, y, z

def ecef_to_enu_matrix(lat0_deg, lon0_deg):
    lat0 = np.radians(lat0_deg); lon0 = np.radians(lon0_deg)
    slat = np.sin(lat0); clat = np.cos(lat0)
    slon = np.sin(lon0); clon = np.cos(lon0)
    R = np.array([
        [-slon,        clon,       0],
        [-clon*slat, -slon*slat, clat],
        [clon*clat,  slon*clat,  slat]
    ])
    return R

# ---------- Kalman Filter (constant-velocity) in ENU ----------
class CVKalman3D:
    def __init__(self, meas_var=MEAS_VARIANCE, accel_std=ACCEL_NOISE_STD, p0_pos=P0_POS, p0_vel=P0_VEL):
        self.meas_var = meas_var
        self.accel_std = accel_std
        self.p0_pos = p0_pos
        self.p0_vel = p0_vel
        self.x = None  # 6x1
        self.P = None  # 6x6

    def initialize(self, meas_pos):
        x0 = np.zeros(6)
        x0[0:3] = meas_pos
        x0[3:6] = 0.0
        P0 = np.diag([self.p0_pos, self.p0_pos, self.p0_pos,
                      self.p0_vel, self.p0_vel, self.p0_vel])
        self.x = x0
        self.P = P0

    def predict(self, dt):
        F = np.eye(6)
        F[0,3] = dt; F[1,4] = dt; F[2,5] = dt
        # process noise from white acceleration with std = accel_std
        q = self.accel_std**2
        Q = np.zeros((6,6))
        idx_pairs = [(0,3),(1,4),(2,5)]
        for p_idx, v_idx in idx_pairs:
            Q[p_idx,p_idx] = q * (dt**3)/3.0
            Q[p_idx,v_idx] = q * (dt**2)/2.0
            Q[v_idx,p_idx] = q * (dt**2)/2.0
            Q[v_idx,v_idx] = q * dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, meas_pos):
        H = np.zeros((3,6)); H[0,0]=H[1,1]=H[2,2]=1.0
        R = np.eye(3) * self.meas_var
        z = np.asarray(meas_pos).reshape(3,)
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(6)
        self.P = (I - K @ H) @ self.P

    def step(self, dt, meas_pos):
        if self.x is None:
            self.initialize(meas_pos)
            return self.x.copy(), self.P.copy()
        self.predict(dt)
        self.update(meas_pos)
        return self.x.copy(), self.P.copy()

# ---------------- main ----------------
def main():
    if not os.path.exists(DEVICE_CSV):
        raise FileNotFoundError(f"{DEVICE_CSV} not found")
    if not os.path.exists(GT_CSV):
        raise FileNotFoundError(f"{GT_CSV} not found")

    # 1) Read device file, prune, collapse to epochs
    print("Reading device CSV...")
    df_dev_raw = smart_read_csv(DEVICE_CSV)
    print(f"Original device rows: {len(df_dev_raw)}, cols: {len(df_dev_raw.columns)}")
    df_dev = prune_dataframe(df_dev_raw)
    print(f"After prune cols: {df_dev.columns.tolist()}")
    df_epochs = collapse_epochs(df_dev)
    print(f"Epochs (unique times): {len(df_epochs)}")

    # convert device epoch times to seconds relative to first epoch
    df_epochs = df_epochs.sort_values('time_nanos').reset_index(drop=True)
    t0_nanos = df_epochs['time_nanos'].iloc[0]
    df_epochs['time_s'] = (df_epochs['time_nanos'] - t0_nanos) * 1e-9

    # 2) Convert WLS ECEF -> lat/lon/alt (for convenience) -> ENU
    print("Converting device WLS ECEF to lat/lon/enu...")
    lat_raw, lon_raw, h_raw = ecef_to_lla(df_epochs['x_ecef'].values,
                                          df_epochs['y_ecef'].values,
                                          df_epochs['z_ecef'].values)
    df_epochs['lat_deg'] = lat_raw
    df_epochs['lon_deg'] = lon_raw
    df_epochs['h_m'] = h_raw

    # choose ENU origin = first device epoch's lat/lon/alt
    lat0 = float(df_epochs['lat_deg'].iloc[0])
    lon0 = float(df_epochs['lon_deg'].iloc[0])
    h0   = float(df_epochs['h_m'].iloc[0])
    print(f"ENU origin (device first epoch): lat={lat0:.6f}, lon={lon0:.6f}, h={h0:.3f}")

    R_ecef2enu = ecef_to_enu_matrix(lat0, lon0)

    # device ECEF points as arrays
    x = df_epochs['x_ecef'].values; y = df_epochs['y_ecef'].values; z = df_epochs['z_ecef'].values
    x0, y0, z0 = lla_to_ecef(lat0, lon0, h0)
    dx = x - x0; dy = y - y0; dz = z - z0
    enu_dev = R_ecef2enu @ np.vstack((dx, dy, dz))
    df_epochs['e_raw'] = enu_dev[0,:]; df_epochs['n_raw'] = enu_dev[1,:]; df_epochs['u_raw'] = enu_dev[2,:]

    # 3) Read ground truth; convert LLA->ECEF->ENU and align timestamps
    print("Reading ground truth CSV...")
    df_gt_raw = smart_read_csv(GT_CSV)
    expected_gt_cols = ['LatitudeDegrees','LongitudeDegrees','AltitudeMeters','UnixTimeMillis']
    if not all(c in df_gt_raw.columns for c in expected_gt_cols):
        # try approximate column names (case-insensitive)
        cols_lower = {c.lower():c for c in df_gt_raw.columns}
        mapping = {}
        for c in expected_gt_cols:
            cl = c.lower()
            if cl in cols_lower:
                mapping[c] = cols_lower[cl]
        if len(mapping) < len(expected_gt_cols):
            raise ValueError(f"ground_truth.csv missing required columns. Found: {df_gt_raw.columns.tolist()}")
        df_gt_raw = df_gt_raw.rename(columns={mapping[c]:c for c in mapping})

    df_gt_raw = df_gt_raw.sort_values("UnixTimeMillis").reset_index(drop=True)
    # Convert UnixTimeMillis -> seconds relative to device first epoch
    # Need device first epoch absolute time: derive from device if it has unix time; otherwise align by index/time offset
    # Try to use 'utcTimeMillis' in device file if present
    if 'utcTimeMillis' in df_dev.columns:
        device_utc0_ms = float(df_dev['utcTimeMillis'].min())
        # find the device epoch closest to device_utc0_ms (or use t0)
        # But simpler: compute device epoch absolute times if chipset provided; else assume GT times overlapping raw times
        # We'll convert GT times to seconds and then interpolate GT ENU at df_epochs['time_s'] using absolute seconds.
        pass

    # convert GT LLA to ECEF
    gt_lat = df_gt_raw['LatitudeDegrees'].values
    gt_lon = df_gt_raw['LongitudeDegrees'].values
    gt_h   = df_gt_raw['AltitudeMeters'].values
    gt_times_s = df_gt_raw['UnixTimeMillis'].values / 1000.0  # absolute epoch seconds

    xg, yg, zg = lla_to_ecef(gt_lat, gt_lon, gt_h)
    dxg = xg - x0; dyg = yg - y0; dzg = zg - z0
    enu_gt = R_ecef2enu @ np.vstack((dxg, dyg, dzg))
    # GT times need to be represented relative to device first epoch absolute time.
    # To align, compute device absolute times if possible. We'll attempt:
    device_has_utc = 'utcTimeMillis' in df_dev.columns
    if device_has_utc:
        # create per-epoch device absolute time by taking the minimum chip/arrival mapping
        # map each epoch time_nanos -> corresponding utcTimeMillis from any row with that epoch
        # we earlier pruned and grouped using df_dev (per-satellite) -> we can reuse df_dev to find mapping
        print("Attempting to map device epochs to utcTimeMillis using original device rows...")
        # build mapping from ArrivalTimeNanosSinceGpsEpoch -> utcTimeMillis (take first occurrence)
        mapping = {}
        if 'ArrivalTimeNanosSinceGpsEpoch' in df_dev_raw.columns and 'utcTimeMillis' in df_dev_raw.columns:
            # iterate rows and store mapping
            for _, r in df_dev_raw.iterrows():
                at = r.get('ArrivalTimeNanosSinceGpsEpoch', np.nan)
                utc = r.get('utcTimeMillis', np.nan)
                if not np.isnan(at) and not np.isnan(utc) and at not in mapping:
                    mapping[float(at)] = float(utc)
        # map df_epochs.time_nanos -> epoch utc ms if available, else fallback
        abs_times_ms = []
        for tn in df_epochs['time_nanos'].values:
            if tn in mapping:
                abs_times_ms.append(mapping[tn])
            else:
                abs_times_ms.append(np.nan)
        abs_times_ms = np.array(abs_times_ms, dtype=float)
        # if many NaNs, fallback to using GT times as-is and align by nearest in time index
        if np.isnan(abs_times_ms).all():
            device_has_utc = False
        else:
            # compute device_time_s absolute (s)
            device_time_s_abs = abs_times_ms / 1000.0
            # derive device t0 absolute (first non-nan)
            first_valid_idx = np.where(~np.isnan(device_time_s_abs))[0][0]
            device_t0_abs = device_time_s_abs[first_valid_idx]
            # compute df_epochs.time_s relative to device_t0_abs:
            device_time_rel_s = device_time_s_abs - device_t0_abs
            # compute GT times relative to same device_t0_abs by shifting gt_times_s - device_t0_abs
            gt_times_rel = gt_times_s - device_t0_abs
            # We'll interpolate GT ENU (enu_gt) to device_time_rel_s
            device_t_query = device_time_rel_s
            # If device_time_rel_s has NaNs (some epochs missing utc), fall back to monotonic increasing mapping using time_s zero-based
            has_nan = np.isnan(device_t_query).any()
            if has_nan:
                # fallback: use df_epochs.time_s (our earlier relative times) and GT absolute times shifted by (gt_times_s[0] -> df_epochs['time_s'][0])
                device_t_query = df_epochs['time_s'].values
                # align GT times by shifting so first GT maps roughly to first device epoch
                offset = device_t_query[0] - (gt_times_s[0] - gt_times_s[0])
                gt_times_rel = gt_times_s - gt_times_s[0]  # now 0-based
            # Interpolate each ENU component
            from scipy.interpolate import interp1d
            f_e = interp1d(gt_times_rel, enu_gt[0,:], kind='linear', bounds_error=False, fill_value='extrapolate')
            f_n = interp1d(gt_times_rel, enu_gt[1,:], kind='linear', bounds_error=False, fill_value='extrapolate')
            f_u = interp1d(gt_times_rel, enu_gt[2,:], kind='linear', bounds_error=False, fill_value='extrapolate')
            enu_gt_at_dev = np.vstack((f_e(device_t_query), f_n(device_t_query), f_u(device_t_query)))
            # assign to arrays
            gt_interp_e = enu_gt_at_dev[0,:]
            gt_interp_n = enu_gt_at_dev[1,:]
            gt_interp_u = enu_gt_at_dev[2,:]
    if not device_has_utc:
        # Simpler path: align by index/time order — assume both are sampled similarly and overlapping.
        # Use df_epochs['time_s'] as device times and linearly interpolate GT ENU to that (by mapping GT absolute times to device relative)
        print("Device UTC not available or mapping failed. Aligning by nearest times using GT absolute times adjusted to device time base.")
        # shift GT times so that their first sample is at device first epoch time 0
        gt_times_rel = gt_times_s - gt_times_s[0]  # 0-based
        device_t_query = df_epochs['time_s'].values
        from scipy.interpolate import interp1d
        f_e = interp1d(gt_times_rel, enu_gt[0,:], kind='linear', bounds_error=False, fill_value='extrapolate')
        f_n = interp1d(gt_times_rel, enu_gt[1,:], kind='linear', bounds_error=False, fill_value='extrapolate')
        f_u = interp1d(gt_times_rel, enu_gt[2,:], kind='linear', bounds_error=False, fill_value='extrapolate')
        gt_interp_e = f_e(device_t_query)
        gt_interp_n = f_n(device_t_query)
        gt_interp_u = f_u(device_t_query)

    # store in df_epochs for later plotting/comparison
    df_epochs['gt_e'] = gt_interp_e
    df_epochs['gt_n'] = gt_interp_n
    df_epochs['gt_u'] = gt_interp_u

    # 4) Run Kalman filter in ENU using device e_raw,n_raw,u_raw as measurements
    print("Running Kalman filter on device ENU positions...")
    kf = CVKalman3D(meas_var=MEAS_VARIANCE, accel_std=ACCEL_NOISE_STD, p0_pos=P0_POS, p0_vel=P0_VEL)
    states = []
    covs = []
    prev_t = None
    times = df_epochs['time_s'].values
    for i, row in df_epochs.iterrows():
        t = row['time_s']
        meas = np.array([row['e_raw'], row['n_raw'], row['u_raw']])
        if prev_t is None:
            dt_local = 0.0
        else:
            dt_local = max(1e-6, t - prev_t)
        s, P = kf.step(dt_local, meas)
        states.append(s)
        covs.append(P)
        prev_t = t
    states = np.array(states)
    df_epochs['e_filt'] = states[:,0]; df_epochs['n_filt'] = states[:,1]; df_epochs['u_filt'] = states[:,2]
    df_epochs['ve_filt'] = states[:,3]; df_epochs['vn_filt'] = states[:,4]; df_epochs['vu_filt'] = states[:,5]

    # 5) Evaluation: compute residuals (raw - gt), (filt - gt), horizontal RMSE & vertical RMSE
    res_raw_e = df_epochs['e_raw'].values - df_epochs['gt_e'].values
    res_raw_n = df_epochs['n_raw'].values - df_epochs['gt_n'].values
    res_raw_h = np.sqrt(res_raw_e**2 + res_raw_n**2)
    res_f_e = df_epochs['e_filt'].values - df_epochs['gt_e'].values
    res_f_n = df_epochs['n_filt'].values - df_epochs['gt_n'].values
    res_f_h = np.sqrt(res_f_e**2 + res_f_n**2)

    rmse_raw_h = np.sqrt(np.mean(res_raw_h**2))
    rmse_filt_h = np.sqrt(np.mean(res_f_h**2))
    rmse_raw_v = np.sqrt(np.mean((df_epochs['u_raw'].values - df_epochs['gt_u'].values)**2))
    rmse_filt_v = np.sqrt(np.mean((df_epochs['u_filt'].values - df_epochs['gt_u'].values)**2))

    print(f"Horizontal RMSE (raw)  : {rmse_raw_h:.3f} m")
    print(f"Horizontal RMSE (filt) : {rmse_filt_h:.3f} m")
    print(f"Vertical   RMSE (raw)  : {rmse_raw_v:.3f} m")
    print(f"Vertical   RMSE (filt) : {rmse_filt_v:.3f} m")

    # 6) Save CSV with geo + enu + filter states
    # Also include lat/lon/h for filtered positions by converting ECEF filtered state back to LLA (optional)
    # We have only ENU filtered states; to get filtered ECEF: x_ecef_filtered = x0 + R_enu2ecef.T * [e_filt, n_filt, u_filt]
    R_e2 = R_ecef2enu
    R_enu2ecef = R_e2.T
    e_f = df_epochs['e_filt'].values; n_f = df_epochs['n_filt'].values; u_f = df_epochs['u_filt'].values
    dxe = R_enu2ecef @ np.vstack((e_f, n_f, u_f))
    x_filt_ecef = x0 + dxe[0,:]; y_filt_ecef = y0 + dxe[1,:]; z_filt_ecef = z0 + dxe[2,:]

    lat_filt, lon_filt, h_filt = ecef_to_lla(x_filt_ecef, y_filt_ecef, z_filt_ecef)

    df_epochs['lat_filt'] = lat_filt
    df_epochs['lon_filt'] = lon_filt
    df_epochs['h_filt'] = h_filt

    # add raw lat/lon/h we computed earlier
    df_epochs['lat_raw'] = df_epochs['lat_deg']
    df_epochs['lon_raw'] = df_epochs['lon_deg']
    df_epochs['h_raw'] = df_epochs['h_m']

    cols_out = ['time_nanos','time_s','e_raw','n_raw','u_raw','e_filt','n_filt','u_filt',
                've_filt','vn_filt','vu_filt','lat_raw','lon_raw','h_raw','lat_filt','lon_filt','h_filt',
                'gt_e','gt_n','gt_u']
    df_epochs.to_csv(OUT_CSV, columns=cols_out, index=False)
    print(f"Wrote {OUT_CSV}")

    # 7) Plots
    print("Plotting ENU tracks and residuals...")
    t = df_epochs['time_s'].values

    # ENU track (east vs north)
    plt.figure(figsize=(8,8))
    plt.plot(df_epochs['e_raw'], df_epochs['n_raw'], '.', alpha=0.5, markersize=4, label='Raw GNSS')
    plt.plot(df_epochs['e_filt'], df_epochs['n_filt'], '-', linewidth=2, label='Kalman Filter')
    plt.plot(df_epochs['gt_e'], df_epochs['gt_n'], '-', linewidth=2, label='Ground Truth (GT)')
    plt.xlabel('East (m)'); plt.ylabel('North (m)')
    plt.title('ENU horizontal track: Raw vs Filter vs GT')
    plt.legend(); plt.axis('equal'); plt.grid(True)
    plt.show()

    # Residuals over time (horizontal magnitude)
    plt.figure(figsize=(10,6))
    plt.plot(t, res_raw_h, '.', alpha=0.6, label='Raw horizontal error (|raw - GT|)')
    plt.plot(t, res_f_h, '-', linewidth=2, label='Filtered horizontal error (|filt - GT|)')
    plt.xlabel('time (s)'); plt.ylabel('Horizontal error (m)')
    plt.title('Horizontal errors vs time')
    plt.legend(); plt.grid(True)
    plt.show()

    # East/North/Up residuals as subplots
    plt.figure(figsize=(10,8))
    plt.subplot(3,1,1)
    plt.plot(t, res_raw_e, '.', alpha=0.6, label='Raw East resid')
    plt.plot(t, res_f_e, '-', linewidth=1.5, label='Filt East resid')
    plt.ylabel('East residual (m)'); plt.legend(); plt.grid(True)
    plt.subplot(3,1,2)
    plt.plot(t, res_raw_n, '.', alpha=0.6, label='Raw North resid')
    plt.plot(t, res_f_n, '-', linewidth=1.5, label='Filt North resid')
    plt.ylabel('North residual (m)'); plt.legend(); plt.grid(True)
    plt.subplot(3,1,3)
    res_raw_u = df_epochs['u_raw'].values - df_epochs['gt_u'].values
    res_f_u = df_epochs['u_filt'].values - df_epochs['gt_u'].values
    plt.plot(t, res_raw_u, '.', alpha=0.6, label='Raw Up resid')
    plt.plot(t, res_f_u, '-', linewidth=1.5, label='Filt Up resid')
    plt.ylabel('Up residual (m)'); plt.xlabel('time (s)'); plt.legend(); plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
