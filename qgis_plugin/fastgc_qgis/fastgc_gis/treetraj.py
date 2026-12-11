"""Scanner position of every point from what the file carries (numpy only).

A point record holds the GPS time, the scan angle, the flight line (point source id), the return number and the number
of returns: pulses are the points that share a GPS time, and a flight line is one pass. When a trajectory file
(time, x, y, z) is supplied, the sensor is simply interpolated at the GPS time of the pulse. Otherwise the pass is
recovered from the points themselves: the points near scan angle 0 lie under the sensor, so they trace the
ground track of the flight line (a straight line fitted to them); the cross-track distance of the ground returns
divided by the tangent of their scan angle gives the flying height above ground. Every point then has its sensor on
the track, at that height. Flat-terrain, straight-pass assumptions; with a trajectory file none of them is needed."""
import numpy as np


def from_trajectory(gps_time, traj_t, traj_x, traj_y, traj_z):
    return (np.interp(gps_time, traj_t, traj_x), np.interp(gps_time, traj_t, traj_y), np.interp(gps_time, traj_t, traj_z))


def estimate_flightlines(x, y, hag, scan_angle, psid, ground_cut=0.4, nadir_deg=1.0, min_angle=3.0):
    """Per flight line: a point on its ground track, the track direction (unit vector) and the flying height above ground."""
    lines = {}
    for p in np.unique(psid):
        m = psid == p
        near = m & (np.abs(scan_angle) <= nadir_deg) & (hag < ground_cut)
        if near.sum() < 20:
            near = m & (np.abs(scan_angle) <= nadir_deg + 1.0)
        if near.sum() < 20:
            continue
        P = np.c_[x[near], y[near]]
        c = np.median(P, axis=0)
        u, s, vt = np.linalg.svd(P - c, full_matrices=False)
        d = vt[0]
        # robust refit after dropping the far outliers
        r = np.abs((P - c) @ vt[1])
        keep = r <= np.median(r) + 3 * (np.median(np.abs(r - np.median(r))) + 1e-6)
        if keep.sum() >= 20:
            c = np.median(P[keep], axis=0)
            u, s, vt = np.linalg.svd(P[keep] - c, full_matrices=False)
            d = vt[0]
        g = m & (hag < ground_cut) & (np.abs(scan_angle) >= min_angle)
        if g.sum() < 20:
            alt = np.nan
        else:
            perp = np.abs((np.c_[x[g], y[g]] - c) @ np.array([-d[1], d[0]]))
            alt = float(np.median(perp / np.tan(np.radians(np.abs(scan_angle[g])))))
        lines[int(p)] = dict(point=c, dir=d, altitude=alt)
    return lines


def sensor_positions(x, y, psid, lines):
    """Sensor (x, y, z above ground) of every point: the foot of its point on the ground track of its flight line."""
    sx = np.full(len(x), np.nan)
    sy = np.full(len(x), np.nan)
    sz = np.full(len(x), np.nan)
    for p, ln in lines.items():
        m = psid == p
        if not m.any():
            continue
        t = (np.c_[x[m], y[m]] - ln["point"]) @ ln["dir"]
        foot = ln["point"][None, :] + t[:, None] * ln["dir"][None, :]
        sx[m], sy[m], sz[m] = foot[:, 0], foot[:, 1], ln["altitude"]
    return sx, sy, sz
