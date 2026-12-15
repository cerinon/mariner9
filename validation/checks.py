"""Дополнительные проверки расчёта. Запуск: python validation/checks.py (из корня проекта).
Читает телеметрию, параметры Дюны из JSON и таблицу reference/summary.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


sys.dont_write_bytecode = True
root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import model as M

data = root / 'data' / '02_Final_telemetry'
logs = {}
for stamp in ('094422', '095403', '095639', '100317'):
    files = list(data.glob(f'flight_20261202_{stamp}_*.csv'))
    if len(files) != 1:
        sys.exit(f'В папке {data} нужен один CSV с меткой {stamp}. Найдено: {len(files)}.')
    path = files[0]
    logs[stamp] = pd.read_csv(path)
    if stamp == '100317':
        # Границы атмосферы и сферы влияния берём из записи манёвров у Дюны.
        meta = path.with_suffix('.json')
        if not meta.is_file():
            sys.exit(f'Для проверки орбиты не найден файл {meta}')
        duna = json.loads(meta.read_text(encoding='utf-8'))['bodies']['Duna']
    rows, cols = logs[stamp].shape
    print(f"{path.name} — строк: {rows}, столбцов: {cols}")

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
    return energy, sma, ecc, sma*(1-ecc)-duna['radius_m'], sma*(1+ecc)-duna['radius_m']


ref = pd.read_csv(root / 'reference' / 'summary.csv').set_index('arc')
for name, raw, first, last, body, powered in arcs:
    w = M.select(raw, first, last, body, powered)
    t, y, dr, dv = M.replay(w, body, powered)
    x, v = state(w)
    dm = y[6, -1] - w.mass_kg.iloc[-1]
    print(f'\n{M.TITLES[name]} (отсчёты {first}–{last})')
    print(f'Точек: {len(t)}, из них в режиме packed: {w.packed.sum()}')
    print(f'Время: {t[-1]:.2f} с. Наибольший интервал между точками: {max(np.diff(t)):.2f} с')
    row = [len(t), t[-1], np.sqrt(np.mean(dr**2)), dr[-1], dv[-1], dm]
    print(f'СКО положения: {row[2]:.7g} м')
    print(f'В конце участка: δr = {dr[-1]:.7g} м, δv = {dv[-1]:.7g} м/с, Δm = {dm:.6f} кг')
    np.testing.assert_allclose(row, ref.loc[name].values, rtol=1e-5, atol=1e-7,
                               err_msg=f'{M.TITLES[name]}: расхождение с эталонной таблицей')
    print(f'Максимальные отклонения: {max(dr):.7g} м и {max(dv):.7g} м/с')
    _, z, dr2, dv2 = M.replay(w, body, powered, rtol=1e-12, atol=1e-9, step=.05)
    print(f'При строгих допусках: δr = {dr2[-1]:.7g} м, δv = {dv2[-1]:.7g} м/с, '
          f'СКО = {np.sqrt(np.mean(dr2**2)):.7g} м')
    print(f'Расстояние между конечными точками двух расчётов: {norm(z[:3, -1]-y[:3, -1]):.7g} м')
    if powered:
        used = y[6, 0] - y[6, -1]
        integral = np.trapezoid(w.thrust_N, t)/M.C
        np.testing.assert_allclose(used, integral, rtol=0, atol=0.0001,
                                   err_msg='Расход по RK45 и по формуле трапеций отличается больше чем на 0,0001 кг')
        print(f'Расход, кг: RK45 {used:.6f}, метод трапеций {integral:.6f}, '
              f'KSP {w.mass_kg.iloc[0]-w.mass_kg.iloc[-1]:.6f}')
    if name == 'departure':
        offset = (y[:3, 1]-x[1])@v[1]/(v[1]@v[1])
        print(f'Через {t[1]:.2f} с отклонение положения уже {dr[1]:.3f} м.')
        print(f'Путь за время первого опроса: около {norm(v[0])*w.UT_span_s.iloc[0]:.3f} м')
        print(f'Оценка сдвига времени по проекции ошибки: {offset:.6f} с')
    if body == 'Duna':
        print('Параметры орбиты в конце участка')
        for source, r, u in [('Модель', y[:3].T, y[3:6].T), ('KSP', x, v)]:
            elements = orbit(r, u)
            eps, sma, ecc, hp, ha = (arr[-1] for arr in elements)
            print(f'{source}: энергия {eps:.3f} Дж/кг, большая полуось {sma:.2f} м, e = {ecc:.8f}')
            print(f'  Высоты перицентра и апоцентра: {hp:.2f} м и {ha:.2f} м')
            if name == 'duna_burn1':
                energy = elements[0]
                negative = np.flatnonzero(energy < 0)
                if not len(negative) or energy[0] <= 0 or eps >= 0:
                    sys.exit(f'{source}: на участке нет ожидаемого перехода от положительной энергии к отрицательной.')
                if not (duna['atmosphere_m'] < hp <= ha and ha + duna['radius_m'] < duna['soi_m']):
                    sys.exit(f'{source}: проверьте границы орбиты в конце первого торможения.')
                k = negative[0]
                pair = w['sample'].values[k-1:k+1]
                np.testing.assert_array_equal(pair, [785, 786], err_msg='Знак энергии изменился в другом интервале')
                print(f'  Смена знака между отсчётами {pair[0]} и {pair[1]} ({t[k-1]:.2f}–{t[k]:.2f} с).')
                print(f'  Энергия: {energy[k-1]:+.3f} и {energy[k]:+.3f} Дж/кг')

print('\nМанёвры у Дюны по данным KSP')
print('Отсчёт   Тяга, Н   Энергия, Дж/кг   Перицентр, м   Апоцентр, м')
for i in [611, 612, 827, 828, 1552, 2002, 2426]:
    w = e.loc[e['sample'] == i]
    eps = orbit(*state(w))[0][0]
    hp, ha = w.periapsis_alt_m.iloc[0], w.apoapsis_alt_m.iloc[0]
    # У пролётной гиперболы нет апоцентра.
    apo = f'{ha:.2f}' if eps < 0 else '—'
    print(f'{i:6} {w.thrust_N.iloc[0]:9.2f} {eps:16.3f} {hp:14.2f} {apo:>13}')
    if i == 828:
        ra = ha + duna['radius_m']
        if not (w.thrust_N.iloc[0] == 0 and eps < 0 and duna['atmosphere_m'] < hp <= ha
                and ra < duna['soi_m']):
            sys.exit('В отсчёте 828 захват после выключения двигателя не подтверждён.')

print('В отсчёте 828 тяги нет. Перицентр выше атмосферы, апоцентр внутри сферы влияния Дюны.')
print(f"Радиус апоцентра {ra/1000:.1f} км, радиус сферы влияния {duna['soi_m']/1000:.1f} км.")

print(f'\nРасход между орбитами: {a.mass_kg.iloc[-1]-e.mass_kg.iloc[-1]:.3f} кг')
print(f'Δv по изменению массы при уходе от Кербина: {M.C*np.log(a.mass_kg.iloc[-1]/c.mass_kg.iloc[-1]):.3f} м/с')
print(f'Δv по изменению массы у Дюны: {M.C*np.log(c.mass_kg.iloc[-1]/e.mass_kg.iloc[-1]):.3f} м/с')
print(f'От начала разгона до первого торможения: {(e.UT_s.iloc[612]-c.UT_s.iloc[188])/21600:.3f} игровых суток')
x, v, d = (M.vectors(c, key)[188] for key in ('kerbin_r_sun_m', 'kerbin_v_sun_m_s', 'duna_r_sun_m'))
print(f'Фазовый угол в проекции на плоскость орбиты Кербина: {np.degrees(np.arctan2(d@v/norm(v), d@x/norm(x))):.3f}°')
print('Все шесть участков проверены.')
