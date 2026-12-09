import numpy as np
import pandas as pd
from model import MU, replay


def test_circle():
    radius = 750000.0
    mu = MU['Kerbin']
    w = np.sqrt(mu/radius**3)
    t = np.linspace(0, 2*np.pi/w, 101)
    r = radius*np.array([np.cos(w*t), np.sin(w*t), np.zeros_like(t)]).T
    v = radius*w*np.array([-np.sin(w*t), np.cos(w*t), np.zeros_like(t)]).T
    d = pd.DataFrame({'UT_s': t, 'mass_kg': 3000.0})
    for i, k in enumerate('xyz'):
        d['r_local_m_'+k] = r[:, i]
        d['v_local_m_s_'+k] = v[:, i]
    _, y, dr, dv = replay(d, 'Kerbin', False)
    assert max(dr) < .02
    assert max(dv) < 1e-4
    assert np.all(y[6] == 3000)
    print('Circular orbit: max error', max(dr), 'm')


if __name__ == '__main__':
    test_circle()
