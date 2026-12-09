import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# SI units, stock KSP constants, vacuum Terrier engine.
MU = {'Kerbin': 3.5316e12, 'Sun': 1.1723327948324905e18, 'Duna': 3.013632119750977e11}
C = 345 * 9.80665
ATM = {'Kerbin': 70000, 'Sun': 600000, 'Duna': 50000}
R1, R2 = 13599840256, 20726155264


def hohmann(r1, r2, m):
    mu = MU['Sun']
    a = (R1 + R2) / 2
    t = np.pi * np.sqrt(a**3 / mu)
    phase = np.degrees(np.pi - t * np.sqrt(mu / R2**3))
    v1 = np.sqrt(mu * (2/R1 - 1/a)) - np.sqrt(mu/R1)
    v2 = np.sqrt(mu/R2) - np.sqrt(mu * (2/R2 - 1/a))
    dv1 = np.sqrt(v1**2 + 2*MU['Kerbin']/r1) - np.sqrt(MU['Kerbin']/r1)
    dv2 = np.sqrt(v2**2 + 2*MU['Duna']/r2) - np.sqrt(MU['Duna']/r2)
    fuel = m * (1 - np.exp(-(dv1 + dv2)/C))
    print(f'Ideal transfer: {t/21600:.3f} days, phase {phase:.3f} deg')
    print(f'Delta-v: {dv1:.3f} + {dv2:.3f} m/s; ideal fuel {fuel:.3f} kg')


def vectors(d, name):
    return d[[name + '_' + k for k in 'xyz']].to_numpy()


def replay(d, body, powered):
    t = d.UT_s.to_numpy() - d.UT_s.iloc[0]
    r, v = vectors(d, 'r_local_m'), vectors(d, 'v_local_m_s')
    m = d.mass_kg.to_numpy()
    f = vectors(d, 'thrust_est_local_N') if powered else np.zeros_like(r)
    q = d.thrust_N.to_numpy()/C if powered else np.zeros(len(t))

    if len(t) < 2 or np.any(np.diff(t) <= 0) or not np.isfinite(f).all():
        raise ValueError('Invalid telemetry interval')
    if powered and np.max(np.diff(t)) > 1:
        raise ValueError('Gap in powered telemetry')

    def rhs(s, y):
        x = y[:3]
        thrust = np.array([np.interp(s, t, f[:, i]) for i in range(3)])
        g = -MU[body] * x / np.linalg.norm(x)**3
        return np.r_[y[3:6], g + thrust/y[6], -np.interp(s, t, q)]

    sol = solve_ivp(rhs, (0, t[-1]), np.r_[r[0], v[0], m[0]], t_eval=t,
                    rtol=1e-10, atol=1e-7, max_step=.25 if powered else np.inf)
    if not sol.success:
        raise RuntimeError(sol.message)
    dr = np.linalg.norm(sol.y[:3].T - r, axis=1)
    dv = np.linalg.norm(sol.y[3:6].T - v, axis=1)
    return t, sol.y, dr, dv


def select(d, first, last, body, powered):
    good = (d['sample'].between(first, last) & (d.body == body)
            & (d.body_end == body) & d.UT_span_s.between(0, .1)
            & (d.stage == 2) & (d.stage_end == 2) & (d.altitude_m >= ATM[body]))
    if powered:
        good &= (~d.packed & (d.thrust_N > .1)
                 & (d.thrust_quality == 'single_nozzle_per_engine'))
    else:
        good &= d.thrust_N <= .1
    return d[good].drop_duplicates('UT_s')


def main():
    data = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path('simple_results')
    out.mkdir(parents=True, exist_ok=True)
    launch, _, transfer, capture = [pd.read_csv(p) for p in sorted(data.glob('*.csv'))]
    p, e = launch.iloc[-1], capture.iloc[-1]
    hohmann(600000 + (p.apoapsis_alt_m+p.periapsis_alt_m)/2,
            320000 + (e.apoapsis_alt_m+e.periapsis_alt_m)/2, p.mass_kg)
    # Fixed windows from the final flight, not selected by model error.
    cases = [('parking', launch, 1024, 1171, 'Kerbin', False),
             ('departure', transfer, 331, 569, 'Kerbin', True),
             ('solar_coast', transfer, 1132, 1404, 'Sun', False),
             ('duna_burn1', capture, 612, 827, 'Duna', True),
             ('duna_burn2', capture, 1501, 1551, 'Duna', True),
             ('duna_burn3', capture, 1916, 2001, 'Duna', True)]
    rows = []
    for name, raw, first, last, body, powered in cases:
        d = select(raw, first, last, body, powered)
        t, y, dr, dv = replay(d, body, powered)
        rows.append([name, len(d), t[-1], np.sqrt(np.mean(dr**2)), dr[-1], dv[-1],
                     y[6, -1] - d.mass_kg.iloc[-1]])
        if name == 'duna_burn1':
            def energy(r, v):
                return np.dot(v, v)/2 - MU[body]/np.linalg.norm(r)
            print('First Duna burn, specific energy (J/kg):',
                  energy(y[:3, 0], y[3:6, 0]), energy(y[:3, -1], y[3:6, -1]))
            print('KSP final energy:', energy(vectors(d, 'r_local_m')[-1],
                                             vectors(d, 'v_local_m_s')[-1]))
        solar = body == 'Sun'
        x = t/21600 if solar else t
        fig, ax = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
        ax[0].plot(x, dr, label='Position error, m')
        ax[1].plot(x, np.linalg.norm(vectors(d, 'v_local_m_s'), axis=1), label='KSP')
        ax[1].plot(x, np.linalg.norm(y[3:6], axis=0), '--', label='Model')
        ax[1].set_ylabel('Speed, m/s')
        ax[1].set_xlabel('Time, KSP days (6 h)' if solar else 'Time, s')
        ax[0].set_ylabel('Position error, m')
        for a in ax:
            a.grid()
            a.legend()
        fig.suptitle(name)
        fig.tight_layout()
        fig.savefig(out / (name+'.png'))
        plt.close(fig)
    table = pd.DataFrame(rows, columns=['arc', 'rows', 'duration_s', 'rms_m',
                                       'final_m', 'final_v_m_s', 'mass_error_kg'])
    table.to_csv(out/'summary.csv', index=False)
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
