import numpy as np
import pyvista as pv

files = {
    "Dura": "Dura.vtk",
    "CSF": "CSF.vtk",
    "WM": "WM.vtk",
    "GM": "GM.vtk",
}

P_region = {}
vol_region = {}

for name, fname in files.items():
  m = pv.read(fname)

  # Extract E (V/m) and J (A/m^2) vectors (update keys if your VTK names differ)
  E = np.asarray(m.point_data["electric field"])
  J = np.asarray(m.point_data["volume current"])

  # Time-averaged volumetric power dissipation density: 0.5 * (J . E) [W/m^3]
  m.point_data["p_diss"] = 0.5 * np.sum(E * J, axis=1)

  # Convert point data to cell centers and integrate over 3D cell volumes
  m_cell = m.point_data_to_cell_data().compute_cell_sizes(
      length=False, area=False, volume=True
  )
  vol = m_cell.cell_data["Volume"]

  P_region[name] = float(np.sum(m_cell.cell_data["p_diss"] * vol))
  vol_region[name] = float(np.sum(vol))

P_total = sum(P_region.values())
print(f"Total Input Power (sum of 0.5 * int J.E dV): {P_total:.6e} W\n")

# 1. Power dissipated inside each individual tissue layer
print("=== 1. REGIONAL POWER DISSIPATION PER LAYER (0.5 * int J.E dV) ===")
for name in files:
  P = P_region[name]
  pct = 100.0 * P / P_total
  p_avg = P / vol_region[name]
  print(
      f"{name:12s}: P_diss = {P:.6e} W ({pct:6.3f}% of total) | "
      f"Mean density = {p_avg:.4e} W/m^3"
  )

# 2. Cumulative power reaching/entering each deeper interface (comparable to transmission %)
# Under energy conservation, power crossing interface i equals total power dissipated downstream of i
P_csf_entry = P_region["CSF"] + P_region["WM"] + P_region["GM"]
P_wm_entry = P_region["WM"] + P_region["GM"]
P_gm_entry = P_region["GM"]

print(
    "\n=== 2. CUMULATIVE POWER REACHING EACH INTERFACE (% OF TOTAL INPUT) ==="
)
print(
    f"Dura -> CSF  : {P_csf_entry:.6e} W ({100.0 * P_csf_entry / P_total:6.3f}%)"
)
print(
    f"CSF  -> WM   : {P_wm_entry:.6e} W ({100.0 * P_wm_entry  / P_total:6.3f}%)"
)
print(
    f"WM   -> GM   : {P_gm_entry:.6e} W ({100.0 * P_gm_entry  / P_total:6.3f}%)"
)
