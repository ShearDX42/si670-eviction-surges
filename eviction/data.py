import concurrent.futures
import hashlib
import io
import json
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import shapefile
from scipy.sparse import csr_matrix
from shapely.geometry import shape, mapping
from shapely.strtree import STRtree

from .config import ROOT, REGIONS


def retrieve(url, path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                request = urllib.request.Request(url, headers={'User-Agent': 'SI670AcademicResearch/1.0'})
                with urllib.request.urlopen(request, timeout=60) as response:
                    payload = response.read()
                path.write_bytes(payload)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)
    payload = path.read_bytes()
    return {'path': path.relative_to(ROOT).as_posix(), 'url': url, 'bytes': len(payload),
            'sha256': hashlib.sha256(payload).hexdigest(),
            'snapshot_recorded_utc': datetime.now(timezone.utc).isoformat()}


def download():
    jobs = []
    for region, meta in REGIONS.items():
        jobs.append((f'https://dev.evictionlab.org/uploads/{region}_monthly_2020_2021.csv',
                     ROOT / 'data/raw' / f'{region}.csv'))
        state = meta['state']
        jobs.append((f'https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_{state}_tract_500k.zip',
                     ROOT / 'data/raw' / f'tracts_{state}.zip'))
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(retrieve, url, path): path for url, path in jobs}
        for f in concurrent.futures.as_completed(futures):
            record = f.result()
            records.append(record)
            print('Downloaded', record['path'], record['bytes'], flush=True)
    manifest = ROOT / 'data/source_manifest.json'
    snapshot = {r['path'].replace(chr(92), '/'): r['sha256']
                for r in json.loads(manifest.read_text())}
    changed = [r['path'] for r in records if snapshot.get(r['path']) != r['sha256']]
    if changed:
        print('WARNING: source hashes differ from the recorded study:', sorted(changed))
    else:
        print('All source hashes match the study snapshot.')
    current = ROOT / 'data/raw/download_manifest.json'
    current.write_text(json.dumps(sorted(records, key=lambda r: r['path']), indent=2))


def validate_panel(frame):
    if frame.duplicated(['region', 'GEOID', 'date']).any():
        raise ValueError('Duplicate tract-month observations')
    if frame.filings.isna().any() or (frame.filings < 0).any():
        raise ValueError('Missing or negative filing counts; do not silently replace with zero')
    if not np.equal(frame.filings, np.floor(frame.filings)).all():
        raise ValueError('Non-integer filing counts')
    for region, sub in frame.groupby('region'):
        x = sub.pivot(index='date', columns='GEOID', values='filings').sort_index()
        expected = pd.date_range(x.index.min(), x.index.max(), freq='MS')
        if not x.index.equals(expected) or x.isna().any().any():
            raise ValueError(f'{region}: incomplete panel; investigate missing months')


def load_panel():
    panels, audits, excluded = [], [], []
    for region, meta in REGIONS.items():
        d = pd.read_csv(ROOT / 'data/raw' / f'{region}.csv', dtype={'GEOID': str})
        d['date'] = pd.to_datetime(d['month'], format='%m/%Y')
        d = d.rename(columns={'filings_2020': 'filings'})
        d['region'] = region
        spatial = d.GEOID.str.fullmatch(r'\d{11}').fillna(False)
        county_ok = d.GEOID.str[:5].isin(meta['counties'])
        source_tracts = d.loc[spatial & county_ok, 'GEOID'].nunique()
        # Census 9900-9998 tracts are water-only and omitted from cartographic boundaries.
        water = spatial & d.GEOID.str[5:9].isin([str(v) for v in range(9900, 9999)])
        valid = spatial & county_ok & ~water
        bad = d.loc[~valid, ['region', 'GEOID', 'date', 'filings']].copy()
        bad['reason'] = np.select([water[~valid], spatial[~valid]], ['water-only tract', 'outside study counties'], default='unmapped or sealed')
        excluded.append(bad)
        good = d.loc[valid, ['region', 'GEOID', 'date', 'filings']].copy()
        # Current snapshot baseline/race fields are deliberately excluded.
        good = good[good.date.between('2021-01-01', '2025-12-01')]
        panels.append(good)
        core = good[good.date.dt.year >= 2022]
        audits.append({'region': region, 'tracts': good.GEOID.nunique(), 'source_tracts': source_tracts,
                       'rows_2022_2025': len(core), 'missing_counts': int(core.filings.isna().sum()),
                       'first_month': str(good.date.min().date()), 'last_month': str(good.date.max().date()),
                       'unmapped_filings_2022_2025': int(bad.loc[bad.date.dt.year.between(2022, 2025) & bad.reason.eq('unmapped or sealed'), 'filings'].sum()),
                       'water_tract_filings_2022_2025': int(bad.loc[bad.date.dt.year.between(2022, 2025) & bad.reason.eq('water-only tract'), 'filings'].sum())})
        if source_tracts != meta['expected']:
            raise ValueError(f'{region}: tract count changed; review geographic coverage before proceeding')
    panel = pd.concat(panels, ignore_index=True).sort_values(['region', 'GEOID', 'date'])
    validate_panel(panel)
    return panel, pd.DataFrame(audits), pd.concat(excluded, ignore_index=True)


def load_geometry(panel):
    geometries = {}
    for region, meta in REGIONS.items():
        with zipfile.ZipFile(ROOT / 'data/raw' / f"tracts_{meta['state']}.zip") as z:
            get = lambda ext: io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith(ext))))
            reader = shapefile.Reader(shp=get('.shp'), shx=get('.shx'), dbf=get('.dbf'))
            for rec in reader.iterShapeRecords():
                attr = rec.record.as_dict()
                if attr['GEOID'][:5] in meta['counties']:
                    geom = shape(rec.shape.__geo_interface__)
                    if geom.is_empty or not geom.is_valid:
                        raise ValueError(f"Invalid geometry: {attr['GEOID']}")
                    geometries[attr['GEOID']] = geom
    ids = sorted(panel.GEOID.unique())
    if set(ids) != set(geometries):
        raise ValueError('Census boundaries do not match the filing panel exactly')
    return geometries


def neighbor_matrix(ids, geometries):
    geoms = [geometries[i] for i in ids]
    pairs = STRtree(geoms).query(geoms, predicate='touches')
    keep = pairs[0] != pairs[1]
    r, c = pairs[:, keep]
    graph = csr_matrix((np.ones(len(r)), (r, c)), shape=(len(ids), len(ids)))
    degree = np.asarray(graph.sum(axis=1)).ravel()
    weights = graph.multiply((1 / np.maximum(degree, 1))[:, None]).tocsr()
    return weights, degree


def prepare():
    panel, audit, excluded = load_panel()
    geometry = load_geometry(panel)
    out = ROOT / 'data/processed'
    out.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out / 'panel.csv.gz', index=False)
    excluded.to_csv(out / 'unmapped.csv.gz', index=False)
    features = [{'type': 'Feature', 'properties': {'GEOID': k}, 'geometry': mapping(v)} for k, v in geometry.items()]
    (out / 'tracts.geojson').write_text(json.dumps({'type': 'FeatureCollection', 'features': features}))
    (ROOT / 'results').mkdir(exist_ok=True)
    audit.to_csv(ROOT / 'results/data_audit.csv', index=False)
    print(audit.to_string(index=False), flush=True)
    return panel, geometry
