"""Запись телеметрии KSP через kRPC. Скрипт только читает данные полёта."""
import argparse
import csv
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path


VECTOR_NAMES = ('r_local_m', 'v_local_m_s', 'r_sun_m', 'v_sun_m_s',
                'kerbin_r_sun_m', 'kerbin_v_sun_m_s', 'duna_r_sun_m',
                'duna_v_sun_m_s', 'heading_local', 'thrust_est_local_N')
FIELDS = ['sample', 'UT_s', 'UT_end_s', 'UT_span_s', 'MET_s', 'body',
          'body_end', 'vessel', 'stage', 'stage_end', 'packed', 'mass_kg',
          'dry_mass_kg', 'thrust_N', 'available_thrust_N', 'throttle',
          'altitude_m', 'apoapsis_alt_m', 'periapsis_alt_m', 'inclination_rad',
          'eccentricity', 'thrust_quality', 'resources_json', 'engines_json', 'events']
FIELDS += [f'{name}_{axis}' for name in VECTOR_NAMES for axis in 'xyz']


def vector(row, name, values):
    row.update({f'{name}_{axis}': value for axis, value in zip('xyz', values)})


def thrust_vector(engines, total_thrust):
    """Складываем векторы тяги. Если сопел несколько, делим тягу двигателя поровну."""
    if total_thrust == 0:
        return (0., 0., 0.), 'zero'
    active = [e for e in engines if e['thrust_N'] > 0]
    if not active or not math.isclose(sum(e['thrust_N'] for e in active), total_thrust,
                                      rel_tol=0.02, abs_tol=0.1):
        return ('', '', ''), 'missing_or_inconsistent'
    result = [0., 0., 0.]
    multi = False
    for e in active:
        dirs = e['directions']
        if not dirs or any(len(d) != 3 or not all(math.isfinite(x) for x in d)
                           or not math.isclose(math.hypot(*d), 1., rel_tol=1e-3) for d in dirs):
            return ('', '', ''), 'missing_or_inconsistent'
        multi |= len(dirs) > 1
        for d in dirs:
            for i in range(3):
                result[i] += e['thrust_N'] * d[i] / len(dirs)
    return result, 'equal_nozzle_share_estimate' if multi else 'single_nozzle_per_engine'


def event_flags(previous, row):
    flags = []
    if previous is None:
        flags.append('START')
    else:
        if previous['body_end'] != row['body']:
            flags.append('SOI_CHANGE')
        if previous['stage_end'] != row['stage']:
            flags.append('STAGE_CHANGE')
        if (previous['thrust_N'] > 0.1) != (row['thrust_N'] > 0.1):
            flags.append('BURN_START' if row['thrust_N'] > 0.1 else 'BURN_END')
        if row['UT_s'] < previous['UT_s']:
            flags.append('UT_REVERSED')
    if row['body'] != row['body_end'] or row['stage'] != row['stage_end']:
        flags.append('TRANSITION_DURING_SAMPLE')
    return '|'.join(flags)


def sample(sc, vessel, bodies, index, previous):
    ut = sc.ut
    orbit = vessel.orbit
    body = orbit.body
    local = body.non_rotating_reference_frame
    sun = bodies['Sun'].non_rotating_reference_frame
    row = dict(sample=index, UT_s=ut, MET_s=vessel.met, body=body.name,
               vessel=vessel.name, stage=vessel.control.current_stage,
               packed=vessel.packed, mass_kg=vessel.mass, dry_mass_kg=vessel.dry_mass,
               thrust_N=vessel.thrust, available_thrust_N=vessel.available_thrust,
               throttle=vessel.control.throttle, altitude_m=vessel.flight(body.reference_frame).mean_altitude,
               apoapsis_alt_m=orbit.apoapsis_altitude, periapsis_alt_m=orbit.periapsis_altitude,
               inclination_rad=orbit.inclination, eccentricity=orbit.eccentricity)
    for name, obj, frame, method in [
        ('r_local_m', vessel, local, 'position'), ('v_local_m_s', vessel, local, 'velocity'),
        ('r_sun_m', vessel, sun, 'position'), ('v_sun_m_s', vessel, sun, 'velocity'),
        ('kerbin_r_sun_m', bodies['Kerbin'], sun, 'position'),
        ('kerbin_v_sun_m_s', bodies['Kerbin'], sun, 'velocity'),
        ('duna_r_sun_m', bodies['Duna'], sun, 'position'),
        ('duna_v_sun_m_s', bodies['Duna'], sun, 'velocity'),
        ('heading_local', vessel, local, 'direction')]:
        vector(row, name, getattr(obj, method)(frame))
    resources = vessel.resources
    row['resources_json'] = json.dumps({n: resources.amount(n) for n in resources.names})
    engines = []
    for engine in vessel.parts.engines:
        thrust = engine.thrust
        item = dict(name=engine.part.name, thrust_N=thrust, active=engine.active,
                    isp_s=engine.specific_impulse, vacuum_isp_s=engine.vacuum_specific_impulse,
                    directions=[])
        if thrust > 0:
            try:
                item['directions'] = [list(t.thrust_direction(local)) for t in engine.thrusters]
            except Exception as exc:
                item['direction_error'] = str(exc)
        engines.append(item)
    row['engines_json'] = json.dumps(engines)
    values, row['thrust_quality'] = thrust_vector(engines, row['thrust_N'])
    vector(row, 'thrust_est_local_N', values)
    row['stage_end'] = vessel.control.current_stage
    row['body_end'] = vessel.orbit.body.name
    row['UT_end_s'] = sc.ut
    row['UT_span_s'] = row['UT_end_s'] - ut
    row['events'] = event_flags(previous, row)
    return row


# В CSV сохраняем исходные коды событий, в консоли показываем их по-русски.
EVENTS = {
    'START': 'начало записи',
    'SOI_CHANGE': 'смена сферы влияния',
    'STAGE_CHANGE': 'смена ступени',
    'BURN_START': 'появилась тяга',
    'BURN_END': 'тяга прекратилась',
    'UT_REVERSED': 'игровое время пошло назад',
    'TRANSITION_DURING_SAMPLE': 'во время опроса сменилось тело или ступень',
}


def main():
    p = argparse.ArgumentParser(description=__doc__, add_help=False)
    p.add_argument('-h', '--help', action='help', help='Показать справку')
    p.add_argument('--address', default='127.0.0.1', help='Адрес сервера kRPC (по умолчанию 127.0.0.1)')
    p.add_argument('--interval', default='0.25', help='Интервал между опросами в реальных секундах (по умолчанию 0,25)')
    p.add_argument('--output', type=Path, default=Path('logs'), help='Папка для записи (по умолчанию logs)')
    a = p.parse_args()
    try:
        a.interval = float(a.interval.replace(',', '.'))
    except ValueError:
        p.exit(2, 'Интервал задаётся числом секунд, например 0.25.\n')
    if not math.isfinite(a.interval) or a.interval <= 0:
        p.exit(2, 'Укажите положительный интервал в секундах, например 0.25.\n')
    try:
        import krpc
    except ModuleNotFoundError as exc:
        if exc.name != 'krpc':
            raise
        p.exit(1, 'Для записи телеметрии установите kRPC: python -m pip install krpc\n')
    try:
        conn = krpc.connect(name='Mariner 9 recorder', address=a.address)
    except OSError:
        p.exit(1, f'Нет связи с kRPC по адресу {a.address}. Проверьте адрес и запустите сервер в KSP.\n')
    try:
        sc = conn.space_center
        bodies = sc.bodies
        vessel = sc.active_vessel
        a.output.mkdir(parents=True, exist_ok=True)
        stem = datetime.now(timezone.utc).strftime('flight_%Y%m%d_%H%M%S_%fZ')
        metadata = {'schema_version': 1, 'vessel': vessel.name, 'initial_UT_s': sc.ut,
                    'interval_wall_s': a.interval, 'bodies': {}}
        for name in ('Sun', 'Kerbin', 'Duna'):
            b = bodies[name]
            metadata['bodies'][name] = dict(mu_m3_s2=b.gravitational_parameter,
                radius_m=b.equatorial_radius, atmosphere_m=b.atmosphere_depth if b.has_atmosphere else 0.,
                soi_m=b.sphere_of_influence if name != 'Sun' else None)
        (a.output / (stem + '.json')).write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
        path = a.output / (stem + '.csv')
        print(f'Записываем телеметрию в {path}', flush=True)
        print('Не переключайте аппарат во время записи. Для остановки нажмите Ctrl+C.', flush=True)
        with path.open('x', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            f.flush()
            previous = None
            index = 0
            while True:
                start = time.monotonic()
                if sc.active_vessel != vessel:
                    p.exit(1, 'Активный аппарат сменился. Выберите нужный аппарат и запустите запись заново.\n')
                row = sample(sc, vessel, bodies, index, previous)
                writer.writerow(row)
                f.flush()
                if row['events'] or index % 20 == 0:
                    events = ', '.join(EVENTS.get(code, code) for code in row['events'].split('|'))
                    print(f"Отсчёт {index}, время {row['UT_s']:.2f} с, {row['body']}, опрос {row['UT_span_s']:.3f} с",
                          events, flush=True)
                if previous is not None and row['UT_s'] < previous['UT_s']:
                    p.exit(1, 'Игровое время пошло назад. После загрузки сохранения начните новую запись.\n')
                previous = row
                index += 1
                time.sleep(max(0., a.interval - (time.monotonic() - start)))
    except KeyboardInterrupt:
        print('Запись остановлена. Полученные данные сохранены.')
    finally:
        conn.close()


if __name__ == '__main__':
    main()
