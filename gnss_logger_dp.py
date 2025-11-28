import gnss_lib_py as glp 
import numpy as np

file_path = "data/gnss_log_hermit_gulch_viewpoint.txt" # TO CHANGE

# reads raw data that we plan on applying filters to. 
raw_data = glp.AndroidRawGnss(input_path=file_path,
                              filter_measurements=True,
                              measurement_filters={"sv_time_uncertainty" : 500.},
                              verbose=True)
print(raw_data)

# reads fixed data (GNSS, Network(to ignore), Fused) and visualizes them on a map
# should collectivley define whether we want ground truth for our project to be GNSS alone, Fused alone, or a flavor of both
fix_data = glp.AndroidRawFixes(file_path)
fix_types = np.unique(fix_data["fix_provider"]).tolist()
fixes = []

for provider in fix_types:
    fix_provider = fix_data.where("fix_provider",provider)
    fix_provider.rename({"lat_rx_deg":"lat_rx_" + provider + "_deg",
                         "lon_rx_deg":"lon_rx_" + provider + "_deg",
                         "alt_rx_m":"alt_rx_" + provider + "_m",
                         }, inplace=True)
    fixes.append(fix_provider)

fig_fix = glp.plot_map(*fixes)
fig_fix.show()
