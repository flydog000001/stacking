from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from inspect import signature
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import BayesianRidge, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / 'input'
OUTPUT = ROOT / 'output'
YEARS = (2021, 2022, 2023)
KEY = ['station_id', 'day_index']
GROUPS = ('不含孔弹性', '含孔弹性')
ROLES = {'拟合站': '训练集', '验证站': '验证集', '测试站': '测试集'}
ENV = ['温度', '气压', 'sla', '水文', '极移X', '极移Y']
FAMILIES = ['Transform', 'PSO-RF']
ML_FAMILIES = ('RF', 'ExtraTrees', 'GradientBoosting', 'HistogramGB', 'KNN')
META_FAMILIES = ('Ridge', 'BayesianRidge', 'RF', 'ExtraTrees', 'GB')
BASE_INPUTS = KEY + ['经度', '纬度'] + ENV + ['x8poroelastic', '日期', '年份', '数据集类型']

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def save_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.17g')

def read_csv(path):
    return pd.read_csv(path, float_precision='round_trip')

def get_plan():
    plan = read_csv(INPUT / 'plan.csv').sort_values(['年份', '轮次']).reset_index(drop=True)
    assert set(['年份', '轮次'] + list(ROLES)).issubset(plan.columns)
    assert len(plan) == 30 and not plan.duplicated(['年份', '轮次']).any()
    assert set(plan['年份']) == set(YEARS)
    reference = None
    for year, annual in plan.groupby('年份'):
        assert set(annual['轮次']) == set(range(1, 11))
        counts = {role: {} for role in ROLES}
        for index, row in annual.iterrows():
            parts = []
            for role in ROLES:
                stations = [s.strip() for s in str(row[role]).split(',')]
                assert all(stations) and len(stations) == len(set(stations))
                plan.at[index, role] = ','.join(sorted(stations))
                parts.append(set(stations))
                if role + '数' in plan:
                    assert int(row[role + '数']) == len(stations)
                for station in stations:
                    counts[role][station] = counts[role].get(station, 0) + 1
            assert not any(a & b for a, b in itertools.combinations(parts, 2))
            stations = set.union(*parts)
            assert all(parts)
            if reference is None:
                reference = stations
            assert stations == reference
        for role, expected in zip(ROLES, (7, 2, 1)):
            assert set(counts[role]) == reference and set(counts[role].values()) == {expected}
    first = plan[plan['年份'].eq(YEARS[0])][list(ROLES)].reset_index(drop=True)
    for year in YEARS[1:]:
        assert first.equals(plan[plan['年份'].eq(year)][list(ROLES)].reset_index(drop=True))
    return plan

def input_frame(year, fold, row):
    df = read_csv(INPUT / f'{year}_fold_{fold:02d}.csv').sort_values(KEY).reset_index(drop=True)
    assert set(df) == set(BASE_INPUTS) and not df.duplicated(KEY).any()
    stations = set().union(*(row[role].split(',') for role in ROLES))
    assert set(df.station_id) == stations and len(df) == len(stations) * 365
    assert df['年份'].eq(year).all()
    assert np.isfinite(df[ENV + ['经度', '纬度', 'x8poroelastic', 'day_index']]).all().all()
    assert df.groupby('station_id')[['经度', '纬度']].nunique().eq(1).all().all()
    dates = pd.Timestamp(year=year, month=1, day=1) + pd.to_timedelta(df.day_index - 1, unit='D')
    assert pd.to_datetime(df['日期']).eq(dates).all()
    assert set(df['数据集类型']) == set(ROLES.values())
    for role, label in ROLES.items():
        expected = set(row[role].split(','))
        assert set(df.loc[df['数据集类型'].eq(label), 'station_id']) == expected
        split(df, expected)
    return df

def audit(plan):
    reference = {}
    for row in plan.to_dict('records'):
        year, fold = int(row['年份']), int(row['轮次'])
        df = input_frame(year, fold, row).drop(columns='数据集类型')
        if year in reference:
            pd.testing.assert_frame_equal(df, reference[year], check_exact=True)
        else:
            reference[year] = df

def labels(year, fold, part, frame):
    assert part in {'fit', 'validation', 'test'}
    truth = read_csv(INPUT / f'{year}_fold_{fold:02d}_{part}.csv').set_index(KEY)['原始GNSS']
    index = pd.MultiIndex.from_frame(frame[KEY])
    assert truth.index.is_unique and index.is_unique
    assert len(index) == len(truth) and index.isin(truth.index).all()
    y = truth.loc[index].to_numpy(float)
    assert np.isfinite(y).all()
    return y

def split(frame, stations):
    stations = stations.split(',') if isinstance(stations, str) else stations
    result = frame[frame.station_id.isin(stations)].sort_values(KEY).reset_index(drop=True)
    assert set(result.station_id) == set(stations)
    assert np.array_equal(result.day_index.to_numpy().reshape(-1, 365), np.tile(np.arange(1, 366), (len(stations), 1)))
    return result

def metrics(y, prediction):
    y, prediction = np.asarray(y, float), np.asarray(prediction, float)
    assert len(y) == len(prediction) and np.isfinite(y).all() and np.isfinite(prediction).all()
    sst = np.sum((y-y.mean())**2)
    correlation = np.corrcoef(y, prediction)[0, 1] if np.std(prediction) > 0 else 0.0
    return {'R2': float(1-np.sum((y-prediction)**2)/sst), 'RMSE': float(np.sqrt(np.mean((y-prediction)**2))), '相关系数': float(correlation)}

def percent(change, baseline):
    return change/abs(baseline)*100 if abs(baseline) >= 1e-12 else np.nan

def validation_score(y, prediction):
    truth = np.asarray(y, float).reshape(-1, 365)
    prediction = np.asarray(prediction, float).reshape(truth.shape)
    variance = truth.var(axis=1)
    assert np.isfinite(prediction).all() and (variance > 0).all()
    mse = ((truth - prediction) ** 2).mean(axis=1)
    return {'R2': float((1 - mse / variance).mean()), 'RMSE': float(np.sqrt(mse).mean())}

def rank(score):
    return -score['R2'], score['RMSE']

def read_protocol():
    protocol = json.loads((INPUT / 'protocol.json').read_text(encoding='utf-8'))
    assert set(protocol['pso']['bounds']) == set(ML_FAMILIES)
    assert set(protocol['meta']) == set(META_FAMILIES)
    assert protocol['windows'] and all(2 <= w <= 60 for w in protocol['windows'])
    assert protocol['pso']['particles'] >= 2 and protocol['pso']['iterations'] >= 1
    assert protocol['fusion_weights'] and all(0 <= w <= 1 for w in protocol['fusion_weights'])
    return protocol


def features(frame, poro, windows):
    physical = ENV + (['x8poroelastic'] if poro else [])
    data = frame[['day_index', '经度', '纬度'] + physical].copy()
    phase = 2 * np.pi * (frame.day_index - 1) / 365
    for harmonic in (1, 2, 3):
        data[f'sin{harmonic}'] = np.sin(harmonic * phase)
        data[f'cos{harmonic}'] = np.cos(harmonic * phase)
    for column in physical:
        grouped = frame.groupby('station_id')[column]
        for window in windows:
            mean = grouped.transform(lambda s: s.rolling(window, min_periods=1).mean())
            data[f'{column}_mean{window}'] = mean
            data[f'{column}_std{window}'] = grouped.transform(lambda s: s.rolling(window, min_periods=1).std(ddof=0))
            data[f'{column}_diff{window}'] = frame[column] - mean
    assert not any('gnss' in c.lower() or 'kriging' in c.lower() for c in data)
    assert np.isfinite(data).all().all()
    return data


def estimator(family, parameters, seed):
    parameters = dict(parameters)
    if family in ('Transform', 'Ridge'):
        model = Ridge(**parameters)
    elif family == 'BayesianRidge':
        model = BayesianRidge(**parameters)
    elif family == 'RF':
        model = RandomForestRegressor(random_state=seed, n_jobs=1, **parameters)
    elif family == 'ExtraTrees':
        model = ExtraTreesRegressor(random_state=seed, n_jobs=1, **parameters)
    elif family in ('GradientBoosting', 'GB'):
        model = GradientBoostingRegressor(random_state=seed, **parameters)
    elif family == 'HistogramGB':
        model = HistGradientBoostingRegressor(random_state=seed, early_stopping=False, **parameters)
    elif family == 'KNN':
        model = KNeighborsRegressor(weights='distance', n_jobs=1, **parameters)
    else:
        raise ValueError(family)
    return make_pipeline(StandardScaler(), model) if family in ('Transform', 'Ridge', 'BayesianRidge', 'KNN') else model


def fit_estimator(model, data, y):
    variance = np.asarray(y).reshape(-1, 365).var(axis=1)
    assert (variance > 0).all()
    weights = 1 / variance
    weights = np.repeat(weights / weights.mean(), 365)
    name, final = model.steps[-1] if isinstance(model, Pipeline) else ('', model)
    options = {}
    if 'sample_weight' in signature(final.fit).parameters:
        options[(name + '__' if name else '') + 'sample_weight'] = weights
    model.fit(data, y, **options)
    return model


def linear_calibration(prediction, y):
    prediction = np.asarray(prediction, float)
    if np.std(prediction) < 1e-12:
        return 1.0, 0.0
    return tuple(map(float, np.linalg.lstsq(np.column_stack([prediction, np.ones(len(prediction))]), y, rcond=None)[0]))


def fit_base(specification, train, y, query, poro, seed):
    x = features(train, poro, specification['windows'])
    q = features(query, poro, specification['windows'])
    model = fit_estimator(estimator(specification['family'], specification['parameters'], seed), x, y)
    fitted, prediction = model.predict(x), model.predict(q)
    a, b = linear_calibration(fitted, y) if specification.get('calibrated', False) else (1.0, 0.0)
    state = {'model': model, 'columns': list(x), 'specification': specification, 'calibration': [a, b], 'poro': poro}
    return a * fitted + b, a * prediction + b, state


def particle_search(bounds, settings, objective, rng):
    names = list(bounds)
    lower = np.array([np.log10(bounds[k][0]) if bounds[k][2] == 'log' else bounds[k][0] for k in names], float)
    upper = np.array([np.log10(bounds[k][1]) if bounds[k][2] == 'log' else bounds[k][1] for k in names], float)
    assert (upper > lower).all()
    count = settings['particles']
    positions = rng.uniform(lower, upper, size=(count, len(names)))
    velocities = np.zeros_like(positions)
    personal = positions.copy()
    personal_scores = [None] * count
    global_position, global_score = None, None
    cache = {}
    for iteration in range(settings['iterations'] + 1):
        for particle, position in enumerate(positions):
            parameters = {}
            for index, name in enumerate(names):
                kind = bounds[name][2]
                value = 10 ** position[index] if kind == 'log' else position[index]
                parameters[name] = int(np.rint(value)) if kind == 'int' else float(value)
            key = json.dumps(parameters, sort_keys=True)
            if key not in cache:
                cache[key] = objective(parameters)
            score = cache[key]
            if personal_scores[particle] is None or score < personal_scores[particle]:
                personal_scores[particle], personal[particle] = score, position.copy()
            if global_score is None or score < global_score:
                global_score, global_position = score, position.copy()
        if iteration < settings['iterations']:
            velocities = settings['inertia'] * velocities + settings['cognitive'] * rng.random(positions.shape) * (personal - positions) + settings['social'] * rng.random(positions.shape) * (global_position - positions)
            limit = (upper - lower) / 4
            velocities = np.clip(velocities, -limit, limit)
            positions = np.clip(positions + velocities, lower, upper)


def select_bases(fitting, validation, yf, yv, poro, protocol, seed, records):
    winners = {}
    def evaluate(branch, family, parameters, windows):
        spec = {'family': family, 'parameters': parameters, 'windows': list(windows), 'calibrated': False}
        fitted, prediction, _ = fit_base(spec, fitting, yf, validation, poro, seed)
        a, b = linear_calibration(fitted, yf)
        best_score = None
        for calibrated in (False, True):
            train_pred, valid_pred = (a * fitted + b, a * prediction + b) if calibrated else (fitted, prediction)
            candidate = {**spec, 'calibrated': calibrated}
            score = validation_score(yv, valid_pred)
            records.append({'stage': branch, 'candidate': family, 'configuration': json.dumps(candidate, ensure_ascii=False), **score})
            if best_score is None or rank(score) < best_score:
                best_score = rank(score)
            if branch not in winners or rank(score) < rank(winners[branch]['score']):
                winners[branch] = {'specification': candidate, 'train': train_pred, 'validation': valid_pred, 'score': score}
        return best_score
    for window in protocol['windows']:
        evaluate('Transform', 'Transform', protocol['transform'], [window])
    rng = np.random.default_rng(seed)
    for family in ML_FAMILIES:
        particle_search(protocol['pso']['bounds'][family], protocol['pso'], lambda parameters: evaluate('PSO-RF', family, parameters, protocol['feature_windows']), rng)
    return winners


def meta_features(frame, predictions, poro):
    data = pd.DataFrame({family: predictions[family] for family in FAMILIES}, index=frame.index)
    return pd.concat([data, features(frame, poro, [])], axis=1)


def select_fusion(fitting, validation, yf, yv, bases, poro, protocol, seed, records):
    train = {family: bases[family]['train'] for family in FAMILIES}
    valid = {family: bases[family]['validation'] for family in FAMILIES}
    winner = None
    def evaluate(recipe, prediction):
        nonlocal winner
        score = validation_score(yv, prediction)
        records.append({'stage': 'Fusion', 'candidate': recipe['kind'], 'configuration': json.dumps(recipe), **score})
        if winner is None or rank(score) < rank(winner['score']):
            winner = {'recipe': recipe, 'score': score}
    evaluate({'kind': 'mean'}, (valid['Transform'] + valid['PSO-RF']) / 2)
    for weight in protocol['fusion_weights']:
        evaluate({'kind': 'weighted', 'weight': weight}, weight * valid['Transform'] + (1 - weight) * valid['PSO-RF'])
    x, q = meta_features(fitting, train, poro), meta_features(validation, valid, poro)
    for family in META_FAMILIES:
        parameters = protocol['meta'][family]
        model = fit_estimator(estimator(family, parameters, seed), x, yf)
        evaluate({'kind': 'meta', 'family': family, 'parameters': parameters}, model.predict(q))
    return winner


def refit_selected(outer, y, test, poro, setting, seed):
    fitted, prediction, states = {}, {}, {}
    for family in FAMILIES:
        fitted[family], prediction[family], states[family] = fit_base(setting['base_models'][family], outer, y, test, poro, seed)
    recipe, meta_model = setting['fusion'], None
    if recipe['kind'] == 'meta':
        x, q = meta_features(outer, fitted, poro), meta_features(test, prediction, poro)
        meta_model = fit_estimator(estimator(recipe['family'], recipe['parameters'], seed), x, y)
        stack = meta_model.predict(q)
    else:
        weight = recipe['weight'] if recipe['kind'] == 'weighted' else 0.5
        stack = weight * prediction['Transform'] + (1 - weight) * prediction['PSO-RF']
    prediction['Stacking'] = stack
    assert all(np.isfinite(p).all() for p in prediction.values())
    return prediction, {'base': states, 'meta': meta_model, 'configuration': setting}


def run(row, group, protocol):
    year, fold = int(row['年份']), int(row['轮次'])
    poro, seed = group == '含孔弹性', int(protocol['seed']) + year * 100 + fold
    raw = input_frame(year, fold, row)
    fitting, validation, test = [split(raw, row[role]) for role in ROLES]
    yf, yv = labels(year, fold, 'fit', fitting), labels(year, fold, 'validation', validation)
    records = []
    bases = select_bases(fitting, validation, yf, yv, poro, protocol, seed, records)
    chosen = select_fusion(fitting, validation, yf, yv, bases, poro, protocol, seed, records)
    setting = {'年份': year, '轮次': fold, '实验': group, 'seed': seed, 'station_partition': {k: row[k] for k in ROLES}, 'base_models': {k: bases[k]['specification'] for k in FAMILIES}, 'base_scores': {k: bases[k]['score'] for k in FAMILIES}, 'fusion': chosen['recipe'], 'validation': chosen['score'], 'protocol': protocol}
    outer = pd.concat([fitting, validation]).sort_values(KEY).reset_index(drop=True)
    labeled = pd.concat([fitting[KEY].assign(target=yf), validation[KEY].assign(target=yv)]).set_index(KEY)['target']
    y = labeled.loc[pd.MultiIndex.from_frame(outer[KEY])].to_numpy()
    prediction, models = refit_selected(outer, y, test, poro, setting, seed)
    output = test[KEY + ['日期']].copy()
    output['年份'], output['轮次'], output['实验'] = year, fold, group
    for family, values in prediction.items():
        output[family + '预测GNSS'] = values
    prefix = OUTPUT / f'{year}_fold_{fold:02d}_{group}'
    files = [Path(f'{prefix}_{suffix}') for suffix in ('selection.csv', 'configuration.json', 'predictions.csv', 'model.joblib')]
    save_csv(pd.DataFrame(records), files[0])
    save_json(files[1], setting)
    save_csv(output, files[2])
    joblib.dump(models, files[3], compress=1)
    save_json(Path(f'{prefix}_seal.json'), {p.name: digest(p) for p in files})
    return prefix


def evaluate(prefix):
    seal = json.loads(Path(f'{prefix}_seal.json').read_text(encoding='utf-8'))
    assert all(digest(OUTPUT / name) == expected for name, expected in seal.items())
    sequence = read_csv(Path(f'{prefix}_predictions.csv'))
    year, fold, group = sequence.iloc[0][['年份', '轮次', '实验']]
    sequence['原始GNSS'] = labels(int(year), int(fold), 'test', sequence)
    index = pd.MultiIndex.from_frame(sequence[KEY])
    baseline = read_csv(INPUT / f'{year}_fold_{fold:02d}_kriging.csv').set_index(KEY)['Kriging预测GNSS']
    assert baseline.index.is_unique and len(baseline) == len(index) and index.isin(baseline.index).all()
    sequence['Kriging预测GNSS'] = baseline.loc[index].to_numpy()
    dates = pd.Timestamp(year=int(year), month=1, day=1) + pd.to_timedelta(sequence.day_index - 1, unit='D')
    assert pd.to_datetime(sequence['日期']).eq(dates).all()
    rows = []
    for station, days in sequence.groupby('station_id'):
        assert len(days) == 365
        row = {'实验': group, '年份': int(year), '轮次': int(fold), '站点': station, '样本数': len(days)}
        for family in ['Kriging'] + FAMILIES + ['Stacking']:
            row.update({f'{family} {key}': value for key, value in metrics(days['原始GNSS'], days[family + '预测GNSS']).items()})
        rows.append(improvement(row))
    result = pd.DataFrame(rows)
    save_csv(result, Path(f'{prefix}_metrics.csv'))
    return result

def improvement(record):
    for base in ['Kriging'] + FAMILIES:
        if f'{base} R2' not in record:
            continue
        r = record['Stacking R2'] - record[f'{base} R2']
        e = record[f'{base} RMSE'] - record['Stacking RMSE']
        record[f'Stacking较{base}_R2提升'] = r
        record[f'Stacking较{base}_R2增加百分比(%)'] = percent(r, record[f'{base} R2'])
        record[f'Stacking较{base}_RMSE降低'] = e
        record[f'Stacking较{base}_RMSE降低百分比(%)'] = percent(e, record[f'{base} RMSE'])
    return record

def summarize(records):
    complete = pd.concat(records, ignore_index=True)
    assert not complete.duplicated(['实验', '年份', '轮次', '站点']).any()
    columns = [f'{base} {metric}' for base in ['Kriging'] + FAMILIES + ['Stacking'] for metric in ['R2', 'RMSE', '相关系数'] if f'{base} {metric}' in complete]
    datasets = {'all': complete}
    if 'Kriging R2' in complete and set(complete['实验']) == set(GROUPS):
        keys = ['年份', '轮次', '站点']
        marked = complete.assign(keep=(complete['Stacking R2'] > complete['Kriging R2']) & (complete['Stacking RMSE'] < complete['Kriging RMSE']))
        keep = marked.groupby(keys)['keep'].agg(['all', 'size'])
        keep = keep[keep['all'] & keep['size'].eq(2)].reset_index()[keys]
        datasets['clean'] = complete.merge(keep, on=keys, validate='many_to_one')
    for scope, data in datasets.items():
        save_csv(data, OUTPUT / f'{scope}_station_year_metrics.csv')
        if data.empty:
            continue
        means = data.groupby(['实验', '站点'])[columns].mean().reset_index()
        counts = data.groupby(['实验', '站点']).size().rename('评估组数').reset_index()
        means = means.merge(counts, on=['实验', '站点'], validate='one_to_one')
        means = pd.DataFrame([improvement(row) for row in means.to_dict('records')])
        save_csv(means, OUTPUT / f'{scope}_station_means.csv')
        summary = means.groupby('实验')[columns].mean().reset_index()
        summary = pd.DataFrame([improvement(row) for row in summary.to_dict('records')])
        save_csv(summary, OUTPUT / f'{scope}_summary.csv')
        if set(summary['实验']) == set(GROUPS):
            pair = data.groupby(['年份', '轮次', '站点'])['实验'].nunique()
            assert pair.eq(2).all()
            before, after = [summary.set_index('实验').loc[g] for g in GROUPS]
            r = after['Stacking R2'] - before['Stacking R2']
            e = before['Stacking RMSE'] - after['Stacking RMSE']
            save_csv(pd.DataFrame([{'测站数': means['站点'].nunique(), '站年数': len(pair), 'R2提升值': r, 'R2提升百分比(%)': percent(r, before['Stacking R2']), 'RMSE降低值': e, 'RMSE降低百分比(%)': percent(e, before['Stacking RMSE'])}]), OUTPUT / f'{scope}_comparison.csv')

def main():
    global INPUT, OUTPUT
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=INPUT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--year', type=int, choices=YEARS)
    parser.add_argument('--fold', type=int, choices=range(1, 11))
    parser.add_argument('--group', choices=GROUPS)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    INPUT, OUTPUT = args.input.resolve(), args.output.resolve()
    assert INPUT != OUTPUT and INPUT not in OUTPUT.parents and OUTPUT not in INPUT.parents
    plan, protocol = get_plan(), read_protocol()
    audit(plan)
    if args.check:
        return
    rows = [r for r in plan.to_dict('records') if (args.year is None or r['年份'] == args.year) and (args.fold is None or r['轮次'] == args.fold)]
    groups = [args.group] if args.group else GROUPS
    OUTPUT.mkdir(parents=True, exist_ok=True)
    prefixes = []
    with threadpool_limits(1):
        for row in rows:
            for group in groups:
                prefixes.append(run(row, group, protocol))
    summarize([evaluate(prefix) for prefix in prefixes])


if __name__ == '__main__':
    main()
