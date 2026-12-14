import numpy as np
import pandas as pd
from model import MU, replay, select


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
    assert max(dr) < .02, 'Ошибка положения достигла 2 см.'
    assert max(dv) < 1e-4, 'Ошибка скорости достигла 0,0001 м/с.'
    assert np.all(y[6] == 3000), 'Без тяги масса должна оставаться постоянной.'
    print(f'Круговая орбита. Максимальная ошибка положения за один оборот: {max(dr)*1000:.3f} мм')



def test_inputs():
    # Ошибки вносим в копию тестовой таблицы.
    d = pd.DataFrame({'UT_s': [0., .25, .5], 'sample': [0, 1, 2],
                      'body': 'Duna', 'body_end': 'Duna', 'stage': 2, 'stage_end': 2,
                      'UT_span_s': 0., 'altitude_m': 400000., 'mass_kg': 3000.,
                      'packed': False, 'thrust_N': 100., 'thrust_quality': 'single_nozzle_per_engine'})
    for k in 'xyz':
        d['r_local_m_'+k] = 720000. if k == 'x' else 0.
        d['v_local_m_s_'+k] = 647. if k == 'y' else 0.
        d['thrust_est_local_N_'+k] = 100. if k == 'y' else 0.
    for field, value in [('UT_s', 0.), ('UT_s', np.nan), ('mass_kg', 0.),
                         ('v_local_m_s_y', np.inf), ('thrust_N', np.nan),
                         ('UT_span_s', .2), ('body_end', 'Sun'), ('stage', 3),
                         ('packed', True), ('sample', 9), ('thrust_est_local_N_y', np.nan)]:
        bad = d.copy()
        bad.loc[1, field] = value
        with np.testing.assert_raises(ValueError):
            replay(select(bad, 0, 2, 'Duna', True), 'Duna', True)
    with np.testing.assert_raises(ValueError):
        replay(d.iloc[:0], 'Duna', True)
    print('Проверка входных данных пройдена. Все 12 некорректных участков отклонены.')


if __name__ == '__main__':
    test_circle()
    test_inputs()
