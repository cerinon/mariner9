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

TITLES = {
    'parking': 'Опорная орбита',
    'departure': 'Часть разгона у Кербина',
    'solar_coast': 'Солнечная дуга',
    'duna_burn1': 'Захват у Дюны',
    'duna_burn2': 'Снижение перицентра',
    'duna_burn3': 'Скругление орбиты',
}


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
    print('Переход Гомана')
    print(f'Время перелёта: {t/21600:.3f} игровых суток. Фазовый угол: {phase:.3f}°')
    print(f'Δv на разгон и торможение: {dv1:.3f} + {dv2:.3f} = {dv1 + dv2:.3f} м/с')
    print(f'Расчётный расход топлива и окислителя: {fuel:.3f} кг')


def vectors(d, name):
    return d[[name + '_' + k for k in 'xyz']].to_numpy()


def replay(d, body, powered, rtol=1e-10, atol=1e-7, step=.25):
    if len(d) < 2:
        raise ValueError('Для расчёта нужны хотя бы два отсчёта.')
    t = d.UT_s.to_numpy() - d.UT_s.iloc[0]
    r, v = vectors(d, 'r_local_m'), vectors(d, 'v_local_m_s')
    m = d.mass_kg.to_numpy()
    # Для ускорения нужна тяга с направлением, для расхода q (кг/с) берём отдельное показание thrust_N.
    f = vectors(d, 'thrust_est_local_N') if powered else np.zeros_like(r)
    q = d.thrust_N.to_numpy()/C if powered else np.zeros(len(t))

    if not np.isfinite(np.column_stack((t, r, v, m, f, q))).all():
        raise ValueError('В телеметрии есть пропуски или бесконечные значения.')
    if np.any(np.diff(t) <= 0):
        raise ValueError('Время каждого отсчёта должно быть больше предыдущего.')
    if np.any(m <= 0):
        raise ValueError('Масса аппарата должна быть положительной.')
    if np.any(np.linalg.norm(r, axis=1) == 0):
        raise ValueError('Расстояние до центра тела равно нулю.')
    if np.any(q < 0):
        raise ValueError('Расход топлива не может быть отрицательным.')
    if np.trapezoid(q, t) >= m[0]:
        raise ValueError('По данным о тяге к концу участка масса стала бы нулевой или отрицательной.')
    if powered and np.max(np.diff(t)) > 1:
        raise ValueError('При работающем двигателе между отсчётами прошло больше секунды.')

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
        raise RuntimeError(f'Не удалось закончить расчёт орбиты. Сообщение SciPy: {sol.message}')
    # Берём длину разности векторов, чтобы учесть и отклонение по направлению.
    dr = np.linalg.norm(sol.y[:3].T - r, axis=1)
    dv = np.linalg.norm(sol.y[3:6].T - v, axis=1)
    return t, sol.y, dr, dv


def select(d, first, last, body, powered):
    w = d[d['sample'].between(first, last)]
    if not np.array_equal(w['sample'], np.arange(first, last+1)):
        raise ValueError(f'В диапазоне {first}–{last} пропущены отсчёты или нарушен их порядок.')
    ok = ((w.body == body) & (w.body_end == body) & (w.stage == 2)
          & (w.stage_end == 2) & (w.altitude_m >= ATM[body]))
    if (w.UT_span_s < 0).any() or not np.isfinite(w.altitude_m).all():
        raise ValueError('Проверьте высоту и длительность опроса.')
    if powered:
        ok &= (w.packed.eq(False) & (w.thrust_N > .1) & (w.thrust_quality == 'single_nozzle_per_engine'))
    else:
        ok &= w.thrust_N.between(0, .1)
    if ok.isna().any() or not ok.all() or not np.isfinite(w[['UT_s', 'UT_span_s', 'thrust_N']]).all().all():
        raise ValueError(f'Проверьте отсчёты {first}–{last}: режим полёта изменился или данные неполные.')
    # При работающем двигателе не пропускаем отдельные строки, чтобы не терять данные о тяге.
    good = w.UT_span_s.between(0, .1)
    if powered and not good.all():
        sample = w.loc[~good, 'sample'].iloc[0]
        raise ValueError(f'Отсчёт {sample}: время опроса должно быть от 0 до 0,1 с при работающем двигателе.')
    w = w[good]
    if w.UT_s.duplicated().any():
        raise ValueError('У нескольких измерений совпадает игровое время.')
    return w


def duna_energy(r, v):
    # Для каждой строки берём расстояние до центра Дюны и скорость относительно неё.
    return np.sum(v*v, axis=1)/2 - MU['Duna']/np.linalg.norm(r, axis=1)


def capture_result(d, t, y, after, out):
    calc = duna_energy(y[:3].T, y[3:6].T)
    game = duna_energy(vectors(d, 'r_local_m'), vectors(d, 'v_local_m_s'))
    if (len(after) != 1 or after.body.iloc[0] != 'Duna' or after.body_end.iloc[0] != 'Duna'
            or after.thrust_N.iloc[0] != 0 or after.UT_s.iloc[0] <= d.UT_s.iloc[-1]):
        raise ValueError('Ожидался отсчёт 828 у Дюны с выключенным двигателем.')
    # После последней точки расчёта проверяем только запись KSP.
    coast = duna_energy(vectors(after, 'r_local_m'), vectors(after, 'v_local_m_s'))[0]
    if not np.isfinite(coast):
        raise ValueError('Проверьте координаты и скорость в отсчёте 828.')
    print('\nПервое торможение у Дюны. Удельная энергия, Дж/кг')
    print(f'Начало участка (612): {calc[0]:+.2f}')
    for name, energy in [('Модель', calc), ('KSP', game)]:
        crossings = np.flatnonzero((energy[:-1] >= 0) & (energy[1:] < 0))
        if not len(crossings):
            print(f'{name}: перехода к отрицательной энергии нет.')
            continue
        i = crossings[0]
        first, last = d['sample'].iloc[i:i+2]
        print(f'{name}: отсчёты {first}–{last} ({t[i]:.2f}–{t[i+1]:.2f} с), '
              f'энергия {energy[i]:+.2f} и {energy[i+1]:+.2f} Дж/кг')
    print(f'Конец участка (827): модель {calc[-1]:+.2f}, KSP {game[-1]:+.2f}')
    print(f'После выключения двигателя (828): KSP {coast:+.2f}')

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    # Показываем только измеренные моменты. Точный момент пересечения нуля неизвестен.
    for ax, mask, title in zip(axes, [t >= 0, np.abs(game) < 3000],
                               ['Первое торможение у Дюны', 'Вблизи смены знака']):
        ax.axhline(0, color='0.25', lw=1)
        ax.plot(t[mask], game[mask]/1000, 'o', ms=6, mfc='none', label='KSP')
        ax.plot(t[mask], calc[mask]/1000, '+', ms=6, label='Модель')
        ax.set_title(title)
        ax.set_xlabel('Время от начала участка, с')
        ax.grid(alpha=.3)
        ax.legend()
    axes[0].set_ylabel('Удельная энергия, кДж/кг')
    axes[1].locator_params(axis='x', nbins=5)
    fig.tight_layout()
    fig.savefig(out/'capture_energy.png', dpi=180)
    plt.close(fig)


def main():
    help_requested = sys.argv[1:] in (['-h'], ['--help'])
    if help_requested or len(sys.argv) not in (2, 3):
        print('Запуск: python model.py папка_телеметрии [папка_результатов]')
        print('Пример: python model.py data/02_Final_telemetry simple_results')
        sys.exit(0 if help_requested else 2)
    data = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path('simple_results')
    if not data.is_dir():
        raise SystemExit(f'Не найдена папка с телеметрией: {data}')
    out.mkdir(parents=True, exist_ok=True)
    # В файле 095403 ждали окна перелёта. Этот участок не рассчитываем.
    launch = pd.read_csv(data/'flight_20261202_094422_104567Z.csv')
    transfer = pd.read_csv(data/'flight_20261202_095639_640891Z.csv')
    capture = pd.read_csv(data/'flight_20261202_100317_478465Z.csv')
    p, e = launch.iloc[-1], capture.iloc[-1]
    # KSP даёт высоты над поверхностью. Для расчёта прибавляем радиус планеты.
    hohmann(600000 + (p.apoapsis_alt_m+p.periapsis_alt_m)/2,
            320000 + (e.apoapsis_alt_m+e.periapsis_alt_m)/2, p.mass_kg)
    # В каждом интервале сохраняются центральное тело, ступень и режим двигателя.
    # Разгон начинаем с отсчёта 331, потому что опрос 330 занял 0,18 с.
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
            capture_result(d, t, y, capture[capture['sample'] == 828], out)
        solar = body == 'Sun'
        x = t/21600 if solar else t
        fig, ax = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
        # На опорной орбите ошибки меньше миллиметра. Выводим скорость без смещения шкалы.
        parking = name == 'parking'
        style = '-' if powered else 'o-'
        ax[0].plot(x, dr*1000 if parking else dr, 'o' if parking else style,
                   ms=3, label='Расхождение с KSP')
        if parking:
            ax[1].ticklabel_format(axis='y', style='plain', useOffset=False)
        ax[1].plot(x, np.linalg.norm(vectors(d, 'v_local_m_s'), axis=1),
                   'o' if parking else '-', ms=3, label='KSP')
        ax[1].plot(x, np.linalg.norm(y[3:6], axis=0), '--', label='Модель')
        ax[1].set_ylabel('Скорость, м/с')
        ax[1].set_xlabel('Время, игровые сутки (6 ч)' if solar else 'Время, с')
        ax[0].set_ylabel('Ошибка положения, мм' if parking else 'Ошибка положения, м')
        for a in ax:
            a.grid()
            a.legend()
        fig.suptitle(TITLES[name])
        fig.tight_layout()
        fig.savefig(out / (name+'.png'), dpi=180)
        plt.close(fig)
    table = pd.DataFrame(rows, columns=['arc', 'rows', 'duration_s', 'rms_m',
                                       'final_m', 'final_v_m_s', 'mass_error_kg'])
    table.to_csv(out/'summary.csv', index=False)
    print('\nСравнение с KSP по участкам полёта')
    print(f'{"Участок":24} {"Точек":>5} {"Время, с":>10} {"СКО, м":>9} '
          f'{"δr, м":>9} {"δv, м/с":>9} {"Δm, кг":>7}')
    for name, n, duration, rms, dr_end, dv_end, dm in rows:
        print(f'{TITLES[name]:<24} {n:5} {duration:10.2f} {rms:9.4g} {dr_end:9.5g} {dv_end:9.4g} {dm:7.3f}')
    print('СКО — среднеквадратическое отклонение положения по всем точкам участка.')
    print('δr и δv — ошибки положения и скорости в конце участка. Δm = m модели − m KSP.')
    print(f'Графики и summary.csv сохранены в папке {out}')


if __name__ == '__main__':
    try:
        main()
    except pd.errors.EmptyDataError:
        sys.exit('В файле телеметрии нет данных.')
    except KeyError as err:
        sys.exit(f'Проверьте названия столбцов в CSV. Не найдено: {err}')
    except FileNotFoundError as err:
        sys.exit(f'Не найден файл: {err.filename}')
    except PermissionError as err:
        sys.exit(f'Нет доступа к файлу или папке: {err.filename}')
    except FileExistsError as err:
        sys.exit(f'По этому пути уже есть файл: {err.filename}. Укажите папку для результатов.')
    except (ValueError, RuntimeError) as err:
        sys.exit(f'Ошибка расчёта: {err}')
