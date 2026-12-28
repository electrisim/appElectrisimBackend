# -*- coding: utf-8 -*-
"""Hourly weather and electricity prices of Poland for the microgrid design: writes microgrid_climate.npz.

    python tools/update_microgrid_climate.py 2025

Sources
  NASA POWER (AWS open data, public domain): solar irradiance (CERES SYN1deg), temperature and wind at 50 m (MERRA-2)
  Ember, European wholesale electricity prices (CC BY 4.0): day-ahead price of the Polish zone

  BDEW standard load profiles H25 (households), G25 (business) and G3 (continuous business), from the package demandlib (MIT):
      Poland publishes its profiles per operator only; these stand in for them

Weather and prices are of the same calendar year, so that low prices at noon fall on the same sunny days. Take a year
whose sunshine is close to the mean: the script prints the comparison with the ten years before.
Needs numpy, pandas, xarray, zarr, s3fs and demandlib, which the server itself does not need.
"""
import csv
import io
import os
import sys
import urllib.request
import zipfile

import demandlib
import numpy as np
import s3fs
import xarray as xr
from demandlib import bdew

YEAR = int(sys.argv[1]) if len(sys.argv) > 1 else 2025
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'microgrid_climate.npz')
PRICES = 'https://storage.googleapis.com/emb-prod-bkt-publicdata/public-downloads/price/outputs/european_wholesale_electricity_price_data_hourly.zip'
BOX = dict(lat=slice(48.9, 55.1), lon=slice(13.9, 24.6))


def archive(name):
    store = s3fs.S3FileSystem(anon=True, client_kwargs={'region_name': 'us-west-2'})
    return xr.open_zarr(s3fs.S3Map('nasa-power/' + name, s3=store), consolidated=True)


def profile(kind):
    """Mean load by month, kind of day (working day, Saturday, Sunday) and hour; the mean over a year is about 1."""
    folder = os.path.join(os.path.dirname(demandlib.__file__), 'bdew', 'bdew_data')
    if kind in ('h25', 'g25'):
        with open(os.path.join(folder, kind + '.csv'), encoding='utf-8') as f:
            rows = list(csv.reader(f))
        days = {'WT': 0, 'SA': 1, 'FT': 2}
        out = np.zeros((12, 3, 24))
        for c in range(1, 37):
            quarters = np.array([float(r[c]) for r in rows[2:98]])
            out[(c - 1) // 3, days[rows[1][c]]] = quarters.reshape(24, 4).sum(1)
    else:
        frame = bdew.ElecSlp(YEAR).slp_frame[kind]
        day = np.select([frame.index.dayofweek == 6, frame.index.dayofweek == 5], [2, 1], 0)
        out = frame.groupby([frame.index.month - 1, day, frame.index.hour]).mean().to_numpy().reshape(12, 3, 24)
    return (out / out.mean()).astype('f4')


def main():
    span = slice(f'{YEAR}-01-01', f'{YEAR}-12-31T23:59')
    sun = archive('syn1deg/temporal/power_syn1deg_hourly_temporal_utc.zarr')['ALLSKY_SFC_SW_DWN'].sel(**BOX).sel(time=span).load()
    air = archive('merra2/temporal/power_merra2_hourly_temporal_utc.zarr')[['T2M', 'WS50M']].sel(**BOX).sel(time=span).load()
    air = air.interp(lat=sun.lat, lon=sun.lon, kwargs={'fill_value': 'extrapolate'})
    years = archive('syn1deg/temporal/power_syn1deg_monthly_temporal_utc.zarr')['ALLSKY_SFC_SW_DWN'].sel(**BOX).sel(time=slice(f'{YEAR - 10}-01', f'{YEAR - 1}-12')).mean().values
    print(f'Sunshine of {YEAR}: {float(sun.mean()):.1f} W/m2, mean of the ten years before {float(years):.1f} W/m2')

    with urllib.request.urlopen(PRICES) as answer:
        table = zipfile.ZipFile(io.BytesIO(answer.read()))
    name = next(n for n in table.namelist() if n.endswith('Poland.csv'))
    rows = csv.DictReader(io.TextIOWrapper(table.open(name), 'utf-8'))
    price = np.array([float(r['Price (EUR/MWhe)']) for r in rows if r['Datetime (UTC)'].startswith(str(YEAR))])
    hours = sun.sizes['time']
    assert len(price) == hours and hours in (8760, 8784), (len(price), hours)
    assert not np.isnan(sun.values).any() and not np.isnan(air['T2M'].values).any()
    # the study works with 8760 hours: a leap day at the end of December is left out
    np.savez_compressed(OUT, year=YEAR, lat=sun.lat.values.astype('f4'), lon=sun.lon.values.astype('f4'),
                        ghi=np.round(sun.values[:8760].clip(0)).astype('u2'), t2m=np.round(10 * air['T2M'].values[:8760]).astype('i2'),
                        wind50=np.round(10 * air['WS50M'].values[:8760].clip(0)).astype('u2'), price=price[:8760].astype('f4'),
                        **{f'load_{name}': profile(key) for name, key in (('home', 'h25'), ('business', 'g25'), ('industry', 'g3'))})
    print(f'{OUT}: {os.path.getsize(OUT) / 1e6:.1f} MB, mean price {price.mean():.1f} EUR/MWh, {int((price < 0).sum())} hours below zero')


if __name__ == '__main__':
    main()
