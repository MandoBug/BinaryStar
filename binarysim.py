import taichi as ti
import numpy as np

ti.init(arch=ti.gpu)

WIDTH, HEIGHT = 1200, 900
window = ti.ui.Window("Binary Star System", (WIDTH, HEIGHT), vsync=True)
canvas = window.get_canvas()
gui = window.get_gui()


# ── Fields ────────────────────────────────────────────────────────────────────
pixels  = ti.Vector.field(3, dtype=ti.f32, shape=(WIDTH, HEIGHT))
nebula  = ti.Vector.field(3, dtype=ti.f32, shape=(WIDTH, HEIGHT))

TRAIL_LEN = 2000
trail_px  = ti.Vector.field(2, dtype=ti.f32, shape=(2, TRAIL_LEN))
trail_a   = ti.field(dtype=ti.f32,           shape=(2, TRAIL_LEN))

# ── Smooth noise using many small sine waves (no blocky artifacts) ─────────────
@ti.func

def fbm(px: float, py: float) -> float:
    v = 0.0
    ax, ay, freq, amp = px, py, 1.0, 0.5
    for _ in range(6):
        v   += ti.math.sin(ax * freq + 1.3) * ti.math.cos(ay * freq * 0.9 + 2.1) * amp
        v   += ti.math.sin(ax * freq * 1.7 + 4.1) * ti.math.sin(ay * freq * 1.3 + 0.7) * amp * 0.5
        freq *= 2.1
        amp  *= 0.48
    return v 

@ti.kernel
def bake_nebula():
    for i, j in nebula:
        x = float(i) / float(WIDTH)
        y = float(j) / float(HEIGHT)

        # Smooth continuous noise — no grid artifacts
        n = fbm(x * 4.0, y * 4.0)
        n = n * 0.5 + 0.5   # remap to [0,1]

        # Very dark space base with subtle nebula tones
        r = n * n * 0.06
        g = n * n * 0.04
        b = n * 0.10 + n * n * 0.05

        # Radial vignette — brightest at center, dark edges
        dx = x - 0.5
        dy = y - 0.5
        vig = 1.0 - (dx*dx + dy*dy) * 2.2
        vig = ti.math.clamp(vig * vig, 0.0, 1.0)
        r *= vig; g *= vig; b *= vig

        # Background stars — tiny bright dots, no halos
        h1 = ti.math.fract(ti.math.sin(x * 2341.7 + y * 9871.3) * 43758.5)
        h2 = ti.math.fract(ti.math.sin(x * 1234.5 + y * 5678.9) * 12345.6)
        if h1 > 0.9975:
            br = (h1 - 0.9975) * 400.0 * h2
            nebula[i, j] = ti.math.vec3(
                ti.math.clamp(r + br,        0.0, 1.0),
                ti.math.clamp(g + br * 0.95, 0.0, 1.0),
                ti.math.clamp(b + br,        0.0, 1.0),
            )
        else:
            nebula[i, j] = ti.math.vec3(
                ti.math.clamp(r, 0.0, 1.0),
                ti.math.clamp(g, 0.0, 1.0),
                ti.math.clamp(b, 0.0, 1.0),
            )

bake_nebula()

# ── Clear ─────────────────────────────────────────────────────────────────────
@ti.kernel
def clear_pixels():
    for i, j in pixels:
        pixels[i, j] = nebula[i, j]

# ── Trails ────────────────────────────────────────────────────────────────────
@ti.kernel
def draw_trails():
    for k in range(TRAIL_LEN):
        a0 = trail_a[0, k]
        if a0 > 0.003:
            px = int(trail_px[0, k][0] * WIDTH)
            py = int(trail_px[0, k][1] * HEIGHT)
            if 0 <= px < WIDTH and 0 <= py < HEIGHT:
                pixels[px, py] += ti.math.vec3(a0*1.0, a0*0.45, a0*0.04)
        a1 = trail_a[1, k]
        if a1 > 0.003:
            px = int(trail_px[1, k][0] * WIDTH)
            py = int(trail_px[1, k][1] * HEIGHT)
            if 0 <= px < WIDTH and 0 <= py < HEIGHT:
                pixels[px, py] += ti.math.vec3(a1*0.05, a1*0.45, a1*1.0)

# ── Star glow — iterate every pixel, pure Gaussians guarantee no box edge ─────
@ti.kernel
def draw_star_glow_full(
    cx: float, cy: float,
    sr: float, sg: float, sb: float,
    core_s: float, halo_s: float, spike_s: float
):
    for nx, ny in pixels:
        dx = float(nx) - cx * WIDTH
        dy = float(ny) - cy * HEIGHT
        dist2 = dx*dx + dy*dy
        dist  = ti.math.sqrt(dist2)

        # All Gaussian — guaranteed smooth falloff to true zero
        core  = ti.math.exp(-dist2 / (2.0 * core_s  * core_s))  * 4.0
        halo  = ti.math.exp(-dist2 / (2.0 * halo_s  * halo_s))  * 1.2
        halo2 = ti.math.exp(-dist2 / (2.0 * halo_s  * halo_s * 4.0)) * 0.4

        # Diffraction spikes — Gaussian along each axis
        spk = (
            ti.math.exp(-dy*dy / (spike_s * 0.15)) * ti.math.exp(-dist2 / (2.0 * spike_s * spike_s * 3.0)) +
            ti.math.exp(-dx*dx / (spike_s * 0.15)) * ti.math.exp(-dist2 / (2.0 * spike_s * spike_s * 3.0))
        ) * 0.55

        # Faint diagonal spikes
        diag = (
            ti.math.exp(-(dx-dy)*(dx-dy) / (spike_s * 0.5)) * ti.math.exp(-dist2 / (2.0 * spike_s * spike_s * 2.0)) +
            ti.math.exp(-(dx+dy)*(dx+dy) / (spike_s * 0.5)) * ti.math.exp(-dist2 / (2.0 * spike_s * spike_s * 2.0))
        ) * 0.18

        b = core + halo + halo2 + spk + diag
        if b > 0.0005:
            pixels[nx, ny] += ti.math.vec3(sr*b, sg*b, sb*b)

# ── ACES tonemap ──────────────────────────────────────────────────────────────
@ti.kernel
def tonemap():
    for i, j in pixels:
        c = pixels[i, j]
        a = 2.51; b = 0.03; cc = 2.43; d = 0.59; e = 0.14
        r  = ti.math.clamp((c[0]*(a*c[0]+b))/(c[0]*(cc*c[0]+d)+e), 0.0, 1.0)
        g  = ti.math.clamp((c[1]*(a*c[1]+b))/(c[1]*(cc*c[1]+d)+e), 0.0, 1.0)
        bv = ti.math.clamp((c[2]*(a*c[2]+b))/(c[2]*(cc*c[2]+d)+e), 0.0, 1.0)
        pixels[i, j] = ti.math.vec3(
            ti.math.pow(r,  1.0/2.2),
            ti.math.pow(g,  1.0/2.2),
            ti.math.pow(bv, 1.0/2.2),
        )

# ── Physics ───────────────────────────────────────────────────────────────────
G          = 6.674e-11
AU         = 1.496e11
solar_mass = 1.989e30
DT_BASE    = 3600 * 6

m   = np.array([1.1 * solar_mass, 0.9 * solar_mass])
sep = 6.0 * AU
r1  = sep * m[1] / (m[0] + m[1])
r2  = sep * m[0] / (m[0] + m[1])
v_orb = np.sqrt(G * (m[0] + m[1]) / sep)
v1 = v_orb * m[1] / (m[0] + m[1])
v2 = v_orb * m[0] / (m[0] + m[1])

VIEW_AU = 8.0

def reset_sim():
    global pos, vel, trail_np, trail_head, frame_cnt
    pos        = np.array([[-r1, 0.0], [r2, 0.0]], dtype=np.float64)
    vel        = np.array([[0.0, v1], [0.0, -v2]], dtype=np.float64)
    trail_np[:]= 0
    trail_head = 0
    frame_cnt  = 0
    trail_px.fill(0)
    trail_a.fill(0)

trail_np   = np.zeros((2, TRAIL_LEN, 2), dtype=np.float32)
trail_head = 0
frame_cnt  = 0
pos        = np.array([[-r1, 0.0], [r2, 0.0]], dtype=np.float64)
vel        = np.array([[0.0, v1], [0.0, -v2]], dtype=np.float64)

def to_screen(p):
    return np.array([
        p[0] / (AU * VIEW_AU * 2) + 0.5,
        p[1] / (AU * VIEW_AU * 2) + 0.5,
    ], dtype=np.float32)

def physics_step(gm, sm):
    global pos, vel
    dt_sub = DT_BASE * sm / 16
    for _ in range(16):
        diff = pos[1] - pos[0]
        dist = max(np.linalg.norm(diff), 1e9)
        fmag = gm * G * m[0] * m[1] / dist**2
        fdir = diff / dist
        vel[0] +=  fdir * fmag / m[0] * dt_sub
        vel[1] += -fdir * fmag / m[1] * dt_sub
        pos[0] += vel[0] * dt_sub
        pos[1] += vel[1] * dt_sub

def update_trails():
    global trail_head, frame_cnt
    if frame_cnt % 2 == 0:
        for s in range(2):
            trail_np[s, trail_head] = to_screen(pos[s])
        trail_head = (trail_head + 1) % TRAIL_LEN
        a_np = np.zeros((2, TRAIL_LEN), dtype=np.float32)
        for s in range(2):
            for k in range(TRAIL_LEN):
                age = (trail_head - k) % TRAIL_LEN
                a_np[s, k] = max(0.0, 1.0 - age / TRAIL_LEN) ** 2.5
        trail_px.from_numpy(trail_np)
        trail_a.from_numpy(a_np)
    frame_cnt += 1

# ── Main loop ─────────────────────────────────────────────────────────────────
gravity_mult = 1.0
speed_mult   = 1.0
paused       = False

print("🌟 Binary Star System — close window to exit")

while window.running:
    with gui.sub_window("Controls", 0.01, 0.01, 0.20, 0.28):
        gui.text("  Binary Star System")
        gui.text("")
        gravity_mult = gui.slider_float("Gravity",    gravity_mult, 0.1, 5.0)
        speed_mult   = gui.slider_float("Time Speed", speed_mult,   0.1, 10.0)
        gui.text("")
        paused = gui.checkbox("Pause", paused)
        if gui.button("Restart"):
            reset_sim()
        gui.text("")
        sep_au = np.linalg.norm(pos[1] - pos[0]) / AU
        gui.text(f"Separation: {sep_au:.2f} AU")
        v_rel  = np.linalg.norm(vel[0] - vel[1]) / 1000
        gui.text(f"Rel speed:  {v_rel:.0f} km/s")
        ke = 0.5*m[0]*np.dot(vel[0],vel[0]) + 0.5*m[1]*np.dot(vel[1],vel[1])
        gui.text(f"KE: {ke:.2e} J")

    if not paused:
        physics_step(gravity_mult, speed_mult)
        update_trails()

    clear_pixels()
    draw_trails()

    sp0 = to_screen(pos[0])
    sp1 = to_screen(pos[1])

    # Orange-yellow star
    draw_star_glow_full(sp0[0], sp0[1], 1.0, 0.72, 0.18,
                        core_s=2.8, halo_s=12.0, spike_s=30.0)
    # Blue-white star
    draw_star_glow_full(sp1[0], sp1[1], 0.25, 0.62, 1.0,
                        core_s=2.8, halo_s=12.0, spike_s=30.0)
    

    tonemap()
    canvas.set_image(pixels)
    window.show()
    
