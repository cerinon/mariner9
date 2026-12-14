import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Считаем в СИ. Для каждого тела в KSP берём своё значение μ = GM.
MU = {'Kerbin': 3.5316e12, 'Sun': 1.1723327948324905e18, 'Duna': 3.013632119750977e11}
C = 345 * 9.80665  # Эффективная скорость истечения у Terrier в вакууме, м/с
ATM = {'Kerbin': 70000, 'Sun': 600000, 'Duna': 50000}
R1, R2 = 13599840256, 20726155264


def hohmann(r1, r2, m):
    # R1 и R2 отсчитываем от Солнца, r1 и r2 — от центров планет.
    mu = MU['Sun']
    a = (R1 + R2) / 2
    t = np.pi * np.sqrt(a**3 / mu)
    # Из 180° вычитаем угол, который Дюна пройдёт за время перелёта.
    phase = np.degrees(np.pi - t * np.sqrt(mu / R2**3))
    # В точках касания скорости параллельны. Их разность даёт скорость относительно планеты.
    v1 = np.sqrt(mu * (2/R1 - 1/a)) - np.sqrt(mu/R1)
    v2 = np.sqrt(mu/R2) - np.sqrt(mu * (2/R2 - 1/a))
    dv1 = np.sqrt(v1**2 + 2*MU['Kerbin']/r1) - np.sqrt(MU['Kerbin']/r1)
    dv2 = np.sqrt(v2**2 + 2*MU['Duna']/r2) - np.sqrt(MU['Duna']/r2)
    fuel = m * (1 - np.exp(-(dv1 + dv2)/C))
    print(f'Ideal transfer: {t/21600:.3f} days, phase {phase:.3f} deg')
    print(f'Delta-v: {dv1:.3f} + {dv2:.3f} m/s; ideal fuel {fuel:.3f} kg')


def vectors(d, name):
    return d[[name + '_' + k for k in 'xyz']].to_numpy()


def replay(d, body, powered, rtol=1e-10, atol=1e-7, step=.25):
    if len(d) < 2:
        raise ValueError('Need at least two samples')
    t = d.UT_s.to_numpy() - d.UT_s.iloc[0]
    r, v = vectors(d, 'r_local_m'), vectors(d, 'v_local_m_s')
    m = d.mass_kg.to_numpy()
    # Для ускорения нужна тяга с направлением, для расхода q (кг/с) берём отдельное показание thrust_N.
    f = vectors(d, 'thrust_est_local_N') if powered else np.zeros_like(r)
    q = d.thrust_N.to_numpy()/C if powered else np.zeros(len(t))

    if not np.isfinite(np.column_stack((t, r, v, m, f, q))).all():
        raise ValueError('Non-finite telemetry')
    if np.any(np.diff(t) <= 0) or np.any(m <= 0) or np.any(np.linalg.norm(r, axis=1) == 0):
        raise ValueError('Invalid telemetry interval')
    # Интеграл расхода даёт массу топлива, которую сожгли бы за весь участок.
    if np.any(q < 0) or np.trapezoid(q, t) >= m[0]:
        raise ValueError('Invalid mass flow')
    if powered and np.max(np.diff(t)) > 1:
        raise ValueError('Gap in powered telemetry')

    def rhs(s, y):
        # В y идут три координаты, три компоненты скорости и масса.
        x = y[:3]
        # RK45 может запросить тягу между отсчётами. Интерполируем каждую компоненту отдельно.
        thrust = np.array([np.interp(s, t, f[:, i]) for i in range(3)])
        # Модуль ускорения убывает как 1/r². Ещё на r делим, чтобы получить единичный вектор.
        g = -MU[body] * x / np.linalg.norm(x)**3
        return np.r_[y[3:6], g + thrust/y[6], -np.interp(s, t, q)]

    # Каждый участок начинаем с первой строки KSP.
    # t_eval задаёт моменты сравнения с игрой, а шаг внутри интервала RK45 выбирает сам.
    sol = solve_ivp(rhs, (0, t[-1]), np.r_[r[0], v[0], m[0]], t_eval=t,
                    method='RK45', rtol=rtol, atol=atol, max_step=step if powered else np.inf)
    if not sol.success:
        raise RuntimeError(sol.message)
    # Берём длину разности векторов, чтобы учесть и отклонение по направлению.
    dr = np.linalg.norm(sol.y[:3].T - r, axis=1)
    dv = np.linalg.norm(sol.y[3:6].T - v, axis=1)
    return t, sol.y, dr, dv


def select(d, first, last, body, powered):
    w = d[d['sample'].between(first, last)]
    if not np.array_equal(w['sample'], np.arange(first, last+1)):
        raise ValueError('Missing or unordered samples')
    ok = ((w.body == body) & (w.body_end == body) & (w.stage == 2)
          & (w.stage_end == 2) & (w.altitude_m >= ATM[body]))
    if powered:
        ok &= (~w.packed & (w.thrust_N > .1) & (w.thrust_quality == 'single_nozzle_per_engine'))
    else:
        ok &= w.thrust_N.between(0, .1)
    if not ok.all() or not np.isfinite(w[['UT_s', 'UT_span_s', 'thrust_N']]).all().all():
        raise ValueError('Flight regime changed or data are missing')
    # При работающем двигателе не пропускаем отдельные строки, чтобы не терять данные о тяге.
    good = w.UT_span_s.between(0, .1)
    if powered and not good.all():
        raise ValueError('Slow poll in powered interval')
    w = w[good]
    if w.UT_s.duplicated().any():
        raise ValueError('Repeated UT in selected samples')
    return w


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit('Usage: python model.py DATA_DIR [OUTPUT_DIR]')
    data = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path('simple_results')
    out.mkdir(parents=True, exist_ok=True)
    # В файле 095403 ждали окна перелёта. Этот участок не рассчитываем.
    launch = pd.read_csv(data/'flight_20261202_094422_104567Z.csv')
    transfer = pd.read_csv(data/'flight_20261202_095639_640891Z.csv')
    capture = pd.read_csv(data/'flight_20261202_100317_478465Z.csv')
    p, e = launch.iloc[-1], capture.iloc[-1]
    # KSP даёт высоты над поверхностью. Для расчёта прибавляем радиус планеты.
    hohmann(600000 + (p.apoapsis_alt_m+p.periapsis_alt_m)/2,
            320000 + (e.apoapsis_alt_m+e.periapsis_alt_m)/2, p.mass_kg)
    # Границы участков выбрали по телеметрии до расчёта ошибок.
    # Разгон начинаем с отсчёта 331, потому что опрос 330 занял 0,18 с.
    cases = [('parking', launch, 1024, 1171, 'Kerbin', False),
             ('departure', transfer, 331, 569, 'Kerbin', True),
             ('solar_coast', transfer, 1132, 1404, 'Sun', False),
             ('duna_burn1', capture, 612, 827, 'Duna', True),
             ('duna_burn2', capture, 1501, 1551, 'Duna', True),
             ('duna_burn3', capture, 1916, 2001, 'Duna', True)]
    titles = ['Опорная орбита', 'Часть разгона у Кербина', 'Солнечная дуга',
              'Захват у Дюны', 'Снижение перицентра', 'Скругление орбиты']
    rows = []
    for name, raw, first, last, body, powered in cases:
        d = select(raw, first, last, body, powered)
        t, y, dr, dv = replay(d, body, powered)
        rows.append([name, len(d), t[-1], np.sqrt(np.mean(dr**2)), dr[-1], dv[-1],
                     y[6, -1] - d.mass_kg.iloc[-1]])
        if name == 'duna_burn1':
            def energy(r, v):
                return np.dot(v, v)/2 - MU[body]/np.linalg.norm(r)
            print('Model energy at samples 612 and 827 (J/kg):',
                  energy(y[:3, 0], y[3:6, 0]), energy(y[:3, -1], y[3:6, -1]))
            print('KSP energy at sample 827 (J/kg):', energy(vectors(d, 'r_local_m')[-1],
                                             vectors(d, 'v_local_m_s')[-1]))
            # В точке 827 двигатель ещё работал. По записи 828 проверяем знак энергии уже без тяги.
            coast = capture[capture['sample'] == 828]
            if len(coast) != 1 or coast.thrust_N.iloc[0] != 0 or coast.body.iloc[0] != body:
                raise ValueError('Expected coast at Duna sample 828')
            print('KSP energy at sample 828, engine off (J/kg):',
                  energy(vectors(coast, 'r_local_m')[0], vectors(coast, 'v_local_m_s')[0]))
        solar = body == 'Sun'
        x = t/21600 if solar else t
        fig, ax = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
        ax[0].plot(x, dr, 'o-' if solar else '-', ms=3, label='Расхождение с KSP')
        ax[1].plot(x, np.linalg.norm(vectors(d, 'v_local_m_s'), axis=1), label='KSP')
        ax[1].plot(x, np.linalg.norm(y[3:6], axis=0), '--', label='Модель')
        ax[1].set_ylabel('Скорость, м/с')
        ax[1].set_xlabel('Время, игровые сутки (6 ч)' if solar else 'Время, с')
        ax[0].set_ylabel('Ошибка положения, м')
        for a in ax:
            a.grid()
            a.legend()
        fig.suptitle(titles[len(rows)-1])
        fig.tight_layout()
        fig.savefig(out / (name+'.png'), dpi=180)
        plt.close(fig)
    table = pd.DataFrame(rows, columns=['arc', 'rows', 'duration_s', 'rms_m',
                                       'final_m', 'final_v_m_s', 'mass_error_kg'])
    table.to_csv(out/'summary.csv', index=False)
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
