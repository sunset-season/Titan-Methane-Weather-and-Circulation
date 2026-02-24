import numpy as np
import plotly.graph_objects as go
from scipy.ndimage import convolve

# -----------------------------
# PARAMETERS
# -----------------------------
latitudes = np.linspace(-90, 90, 36)
longitudes = np.linspace(-180, 180, 72)
altitudes = np.linspace(0, 40, 5)

P_total = 1.5e5
T_eq = 94
delta_T = 6
seasonal_amp = 4
orbital_period = 29.5
methane_fraction = 0.05
superrotation_speed = 50

# -----------------------------
# PHYSICS FUNCTIONS
# -----------------------------
def seasonal_temperature(lat, t):
    seasonal_phase = 2 * np.pi * t / orbital_period
    return (
        T_eq
        - delta_T * np.sin(np.radians(lat))**2
        + seasonal_amp * np.sin(seasonal_phase - np.radians(lat))
    )

        # Add small spatial perturbations to initial temperature and methane to
        # prevent perfect uniformity after condensation/diffusion.
        np.random.seed(0)
        T_grid += np.random.normal(0.0, 0.5, size=T_grid.shape)  # ~0.5 K noise
        methane_grid = np.full(lat_grid.shape, methane_fraction)
        methane_grid += np.random.normal(0.0, methane_fraction * 0.02, size=methane_grid.shape)  # ~2% methane noise
        np.clip(methane_grid, 0.0, 1.0, out=methane_grid)
def diffuse(field):
    kernel = np.array([[0.05,0.1,0.05],
                       [0.1,0.4,0.1],
                       [0.05,0.1,0.05]])
    if field.ndim == 3:
        out = np.empty_like(field)
        for k in range(field.shape[2]):
            out[:,:,k] = convolve(field[:,:,k], kernel, mode='wrap')
        return out
    return field

def methane_saturation_pressure(T):
    A = 1.2e7
    B = 1034
    return A * np.exp(-B / T)

def condensation(methane, T, removal_fraction=0.5):
    """Condense a fraction of excess methane instead of all of it.

    removal_fraction: fraction of the excess partial pressure removed each
    condensation step (0-1). Using a value <1 preserves some supersaturation
    and spatial variation.
    """
    P_methane = methane * P_total
    P_sat = methane_saturation_pressure(T)
    excess = np.maximum(P_methane - P_sat, 0)
    methane -= (removal_fraction * excess) / P_total
    return methane

def relative_humidity(methane, T):
    return (methane * P_total) / methane_saturation_pressure(T)

def apply_superrotation(field, t):
    shift = int(superrotation_speed * t / 3600) % field.shape[1]
    return np.roll(field, shift, axis=1)

# -----------------------------
# GRID SETUP
# -----------------------------
lat_grid, lon_grid, alt_grid = np.meshgrid(
    latitudes, longitudes, altitudes, indexing='ij'
)

R_surface = 1
phi = np.radians(90 - lat_grid)
theta = np.radians(lon_grid)
r = R_surface + alt_grid / 100

x = r * np.sin(phi) * np.cos(theta)
y = r * np.sin(phi) * np.sin(theta)
z = r * np.cos(phi)

x_flat = x.flatten()
y_flat = y.flatten()
z_flat = z.flatten()

# -----------------------------
# SIMULATION FUNCTION
# -----------------------------
def run_simulation(time_step):

    T_grid = seasonal_temperature(lat_grid, time_step)

    methane_grid = methane_fraction * (
        1 + 0.25 * np.sin(np.radians(lat_grid))
    )

    # Hadley uplift
    seasonal_phase = 2 * np.pi * time_step / orbital_period
    summer_hemisphere = np.sin(seasonal_phase - np.radians(lat_grid))
    uplift = 0.1 * np.maximum(summer_hemisphere, 0)
    methane_grid += uplift * methane_fraction

    for _ in range(2):
        T_grid = diffuse(T_grid)
        methane_grid = diffuse(methane_grid)
            methane_grid = condensation(methane_grid, T_grid, removal_fraction=0.5)
        methane_grid = apply_superrotation(methane_grid, time_step)

        for _ in range(2):
            T_grid = diffuse(T_grid)
            methane_grid = diffuse(methane_grid)

    grad_mag = np.zeros_like(RH)
    for k in range(RH.shape[2]):
        g_lat, g_lon = np.gradient(RH[:,:,k], lat_step, lon_step)
        grad_mag[:,:,k] = np.sqrt(g_lat**2 + g_lon**2)

    T_anom = T_grid - T_grid.mean(axis=(0,1), keepdims=True)

    def norm(f):
        return (f - f.min()) / (f.max() - f.min() + 1e-9)

    score = (
        0.6 * norm(RH) +
        0.3 * norm(grad_mag) +
        0.1 * norm(T_anom)
    )

    storm = 100 * np.clip(score, 0, 1)

    return storm.flatten()

# -----------------------------
# CREATE FRAMES FOR SLIDER
# -----------------------------
season_steps = np.linspace(0, orbital_period, 12)

frames = []
for t in season_steps:
    storm_flat = run_simulation(t)

    frames.append(go.Frame(
        data=[go.Mesh3d(
            x=x_flat,
            y=y_flat,
            z=z_flat,
            intensity=storm_flat,
            colorscale='RdYlBu_r',
            cmin=0,
            cmax=100,
            opacity=0.95
        )],
        name=f"{round(t,1)}"
    ))

# -----------------------------
# INITIAL FIGURE
# -----------------------------
initial_storm = run_simulation(season_steps[0])

fig = go.Figure(
    data=[go.Mesh3d(
        x=x_flat,
        y=y_flat,
        z=z_flat,
        intensity=initial_storm,
        colorscale='RdYlBu_r',
        cmin=0,
        cmax=100,
        colorbar=dict(title="Storm Probability %"),
        opacity=0.95
    )],
    frames=frames
)

# -----------------------------
# SLIDER CONFIGURATION
# -----------------------------
fig.update_layout(
    title="Titan Methane Storm Probability — Seasonal Simulation",
    scene=dict(
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        zaxis=dict(visible=False),
        aspectmode='data'
    ),
    sliders=[{
        "steps": [
            {
                "args": [[f"{round(t,1)}"], {"frame": {"duration": 500, "redraw": True}}],
                "label": f"{round(t,1)} yr",
                "method": "animate",
            }
            for t in season_steps
        ],
        "currentvalue": {"prefix": "Titan Seasonal Year: "}
    }],
    width=900,
    height=900
)

fig.show()