"""Дополнительные проверки расчёта. Запуск из папки с model.py или с путём к ней.
Только читает CSV и reference/summary.csv. Ничего не меняет в файлах проекта.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


sys.dont_write_bytecode = True
root = Path(sys.argv[1] if len(sys.argv) > 1 else '.').resolve()
sys.path.insert(0, str(root))
import model as M

data = root / 'data' / '02_Final_telemetry'
logs = {}
for stamp in ('094422', '095403', '095639', '100317'):
    path, = data.glob(f'flight_20261202_{stamp}_*.csv')
    logs[stamp] = pd.read_csv(path)
    print(path.name, logs[stamp].shape)

a, b, c, e = logs.values()
arcs = [
    ('parking', a, 1024, 1171, 'Kerbin', False),
    ('departure', c, 331, 569, 'Kerbin', True),
    ('solar_coast', c, 1132, 1404, 'Sun', False),
    ('duna_burn1', e, 612, 827, 'Duna', True),
    ('duna_burn2', e, 1501, 1551, 'Duna', True),
    ('duna_burn3', e, 1916, 2001, 'Duna', True),
]


def norm(x):
    return np.linalg.norm(x, axis=-1)


def state(w):
    return M.vectors(w, 'r_local_m'), M.vectors(w, 'v_local_m_s')


def orbit(x, v):
    mu = M.MU['Duna']
    energy = norm(v)**2/2 - mu/norm(x)
    h = norm(np.cross(x, v))
    ecc = np.sqrt(1 + 2*energy*(h/mu)**2)
    sma = -mu/(2*energy)
    return energy, sma, ecc, sma*(1-ecc)-320000, sma*(1+ecc)-320000


ref = pd.read_csv(root / 'reference' / 'summary.csv').set_index('arc')
for name, raw, first, last, body, powered in arcs:
    w = M.select(raw, first, last, body, powered)
    t, y, dr, dv = M.replay(w, body, powered)
    x, v = state(w)
    dm = y[6, -1] - w.mass_kg.iloc[-1]
    print('\n', name, 'N, packed, max dt (s)', len(t), w.packed.sum(), max(np.diff(t)))
    row = [len(t), t[-1], np.sqrt(np.mean(dr**2)), dr[-1], dv[-1], dm]
    print('N, duration, RMS, dr_end, dv_end, dm_end', [float(k) for k in row])
    np.testing.assert_allclose(row, ref.loc[name].values, rtol=1e-5, atol=1e-7)
    print('max dr, dv', max(dr), max(dv))
    _, z, dr2, dv2 = M.replay(w, body, powered, rtol=1e-12, atol=1e-9, step=.05)
    print('control dr_end, RMS, dv_end, model shift (m)', dr2[-1],
          np.sqrt(np.mean(dr2**2)), dv2[-1], norm(z[:3, -1]-y[:3, -1]))
    if powered:
        np.testing.assert_allclose(y[6, 0]-y[6, -1], np.trapezoid(w.thrust_N, t)/M.C,
                                   rtol=0, atol=0.0001)
        print('propellant RK45, from F and KSP (kg)', y[6, 0]-y[6, -1], np.trapezoid(w.thrust_N, t)/M.C,
              w.mass_kg.iloc[0]-w.mass_kg.iloc[-1])
    if name == 'departure':
        print('dt, dr[1], v0*span, projected offset (s)', t[1], dr[1],
              norm(v[0])*w.UT_span_s.iloc[0], (y[:3, 1]-x[1])@v[1]/(v[1]@v[1]))
    if body == 'Duna':
        print('endpoint energy, a, e, hp, ha (SI)')
        for source, r, u in [('model', y[:3].T, y[3:6].T), ('KSP', x, v)]:
            elements = orbit(r, u)
            print(source, [float(k[-1]) for k in elements])
            if name == 'duna_burn1':
                energy = elements[0]
                k = np.flatnonzero(energy < 0)[0]
                np.testing.assert_array_equal(w['sample'].values[k-1:k+1], [785, 786])
                print('sign change', w['sample'].values[k-1:k+1], t[k-1:k+1], energy[k-1:k+1])

print('\nKSP around burns (energy in J/kg)')
for i in [611, 612, 827, 828, 1552, 2002, 2426]:
    w = e.loc[e['sample'] == i]
    print(i, 'thrust, energy, hp, ha', w.thrust_N.iloc[0], orbit(*state(w))[0][0],
          w.periapsis_alt_m.iloc[0], w.apoapsis_alt_m.iloc[0])
print('Mass used (kg)', a.mass_kg.iloc[-1]-e.mass_kg.iloc[-1])
print('Equivalent dv leaving and arriving (m/s)',
      M.C*np.log(a.mass_kg.iloc[-1]/c.mass_kg.iloc[-1]),
      M.C*np.log(c.mass_kg.iloc[-1]/e.mass_kg.iloc[-1]))
print('Burn start to burn start (KSP days)', (e.UT_s.iloc[612]-c.UT_s.iloc[188])/21600)
x, v, d = (M.vectors(c, key)[188] for key in ('kerbin_r_sun_m', 'kerbin_v_sun_m_s', 'duna_r_sun_m'))
print('Projected phase (deg)', np.degrees(np.arctan2(d@v/norm(v), d@x/norm(x))))
