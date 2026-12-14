import numpy as np
import pandas as pd
from model import C, MU, replay, select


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


def thrust_data():
    d = pd.DataFrame({'UT_s': [0., .25, .5], 'sample': [0, 1, 2],
                      'body': 'Duna', 'body_end': 'Duna', 'stage': 2, 'stage_end': 2,
                      'UT_span_s': 0., 'altitude_m': 400000., 'mass_kg': 3000.,
                      'packed': False, 'thrust_quality': 'single_nozzle_per_engine'})
    for k in 'xyz':
        d['r_local_m_'+k] = 720000. if k == 'x' else 0.
        d['v_local_m_s_'+k] = 647. if k == 'y' else 0.
        d['thrust_est_local_N_'+k] = 0.
    d['thrust_N'] = d['thrust_est_local_N_y'] = [100., 200., 300.]
    return d


def test_thrust():
    d = thrust_data()
    # За полсекунды тяга линейно возрастает от 100 до 300 Н.
    # Средняя тяга 200 Н даёт импульс 100 Н·с. Сравним с расходом по RK45.
    _, y, _, _ = replay(select(d, 0, 2, 'Duna', True), 'Duna', True)
    np.testing.assert_allclose(y[6, 0]-y[6, -1], 100/C, rtol=0, atol=1e-8)
    assert y[4, -1] > y[4, 0], 'При такой тяге скорость вдоль оси y должна возрасти.'
    print('Проверка с линейно растущей тягой пройдена. Расход совпал с расчётом по импульсу.')


def test_inputs():
    # Ошибки вносим только в копии тестовой таблицы.
    d = thrust_data()
    errors = [('UT_s', 0.), ('UT_s', np.nan), ('mass_kg', 0.),
              ('v_local_m_s_y', np.inf), ('thrust_N', np.nan),
              ('UT_span_s', .2), ('body_end', 'Sun'), ('stage', 3),
              ('packed', True), ('sample', 9), ('thrust_est_local_N_y', np.nan),
              ('altitude_m', np.inf), ('altitude_m', 1000.), ('UT_span_s', -0.02),
              ('thrust_N', -1.), ('UT_s', 0.6)]
    for field, value in errors:
        bad = d.copy()
        bad.loc[1, field] = value
        with np.testing.assert_raises(ValueError):
            replay(select(bad, 0, 2, 'Duna', True), 'Duna', True)
    with np.testing.assert_raises(ValueError):
        replay(d.iloc[:0], 'Duna', True)
    print(f'Проверка входных данных пройдена. Отклонено некорректных участков: {len(errors)+1}.')


if __name__ == '__main__':
    test_circle()
    test_thrust()
    test_inputs()
