# Data

Hourly surface observations from ten automatic weather stations operated by
**INMET** (Instituto Nacional de Meteorologia, Brazil). The submitted paper uses
**Mossoró, Rio Grande do Norte** (A318; −4.90°, −37.37°; Köppen–Geiger BSh,
Brazilian semi-arid).

`stations/<code>.csv` holds one station, from 16 Aug 2023 00 UTC to 16 Aug 2025
23 UTC, with 17,568 hourly records. The codes are in `STATIONS`, in
`src/extract/_load_article_data.py`.

- **A318** joins the two INMET exports used in the paper (Aug 2023 – Aug 2024 and
  Aug 2024 – Aug 2025). The rows are unchanged; the 24 hours of 16 Aug 2024, equal
  in both files, appear once. The two original files are in commit `8489202`.
- **The other nine** come from the annual files of the INMET portal, downloaded on
  25 Dec 2026, with no value corrected.

Suspect wind records stay in the files. The loader turns them into missing values
before lags and targets are built, with one rule for every station
(`mask_suspect_wind` in `src/extract/_load_article_data.py`).

## Source

Downloaded from the INMET open data portal:
**https://portal.inmet.gov.br/dadoshistoricos**

Select the automatic station and the date range above. INMET
distributes these records as open public data; they are redistributed here
under INMET's terms of use, for the sole purpose of reproducing the results in
the paper.

## File format

The files keep the INMET export format — do not re-encode them, the
loader depends on these conventions:

- `;` field delimiter, `,` decimal separator, every value double-quoted
- UTF-8 with BOM
- `Data` as `DD/MM/YYYY`, `Hora (UTC)` as a four-digit UTC string (`HHMM`)
- 19 columns; empty strings mark missing observations

## Variables

| Column | Description | Unit |
|---|---|---|
| `Data`, `Hora (UTC)` | Timestamp | — |
| `Temp. Ins. / Max. / Min. (C)` | Air temperature — instantaneous, hourly max, hourly min | °C |
| `Umi. Ins. / Max. / Min. (%)` | Relative humidity — instantaneous, hourly max, hourly min | % |
| `Pto Orvalho Ins. / Max. / Min. (C)` | Dew point — instantaneous, hourly max, hourly min | °C |
| `Pressao Ins. / Max. / Min. (hPa)` | Atmospheric pressure — instantaneous, hourly max, hourly min | hPa |
| `Vel. Vento (m/s)` | Wind speed at 10 m — **target 1** | m s⁻¹ |
| `Raj. Vento (m/s)` | Wind gust — **target 2** | m s⁻¹ |
| `Dir. Vento (m/s)` | Wind direction (despite the unit in the header, values are **degrees**) | ° |
| `Radiacao (KJ/m²)` | Global solar radiation — **dropped**, excessive missingness | kJ m⁻² |
| `Chuva (mm)` | Precipitation — **dropped**, excessive missingness | mm |

Missing values are removed by the pipeline's `dropna()` after feature construction.
In Mossoró, gaps in the retained variables amount to ≤0.4% of the series.

Loading is handled by `src/extract/_load_article_data.py::load_station_data`,
which collapses `Data` + `Hora (UTC)` into a single `Datetime` column.
