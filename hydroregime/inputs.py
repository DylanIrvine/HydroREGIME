# reading a spreadsheet or text file of flows

import io

import pandas as pd

EXCEL = ('.xlsx', '.xlsm', '.xls', '.ods')


def is_excel(name):
    return str(name).lower().endswith(EXCEL)


def sheet_names(data, name):
    if not is_excel(name):
        return []
    with pd.ExcelFile(io.BytesIO(data)) as book:
        return list(book.sheet_names)


def read_table(data, name, sheet=None, skip_rows=0, header=True):
    # data: the file's bytes. text files: the delimiter is sniffed, and lines starting with # are
    # skipped (Water Data Online and some agency exports put notes there)
    head = 0 if header else None
    if is_excel(name):
        table = pd.read_excel(io.BytesIO(data), sheet_name=sheet if sheet is not None else 0,
                              skiprows=int(skip_rows), header=head)
    else:
        text = data.decode('utf-8-sig', errors='replace')
        table = pd.read_csv(io.StringIO(text), sep=None, engine='python', skiprows=int(skip_rows),
                            header=head, comment='#', skip_blank_lines=True)
    if not header:
        table.columns = [f'Column {i + 1}' for i in range(table.shape[1])]
    table.columns = [str(c).strip() for c in table.columns]
    table = table.dropna(how='all').reset_index(drop=True)
    # drop wholly empty columns (trailing commas give these)
    table = table.loc[:, ~table.isna().all()]
    return table


def guess_columns(table):
    # (date column, time column or None, flow column) from the names, falling back on position
    cols = list(table.columns)
    low = [c.lower() for c in cols]

    def first(words, exclude=()):
        for c, l in zip(cols, low):
            if any(w in l for w in words) and c not in exclude:
                return c
        return None

    date = first(['date', 'timestamp', 'datetime']) or (cols[0] if cols else None)
    time = first(['time'], exclude=(date,))
    if time is not None and 'date' in time.lower():
        time = None
    flow = first(['flow', 'discharge', 'value', 'q (', 'q_', 'ml/d', 'cumec', 'm3/s'], exclude=(date, time))
    if flow is None:
        numeric = [c for c in cols if c not in (date, time) and pd.to_numeric(table[c], errors='coerce').notna().mean() > 0.5]
        flow = numeric[0] if numeric else (cols[1] if len(cols) > 1 else None)
    return date, time, flow


def to_number(values):
    # flow values to float. text such as '-', 'NA' or quality letters becomes NaN; thousands
    # separators are removed
    s = pd.Series(values)
    if not pd.api.types.is_numeric_dtype(s):
        s = s.astype(str).str.replace(',', '', regex=False).str.strip()
    return pd.to_numeric(s, errors='coerce').to_numpy(dtype=float)


def guess_unit(column_name, default='ML/d'):
    # the flow unit from a column name such as 'Discharge (m3/s)' or 'Flow L/s'. None found: default
    n = str(column_name).lower().replace(' ', '').replace('³', '3').replace('^3', '3')
    for pattern, unit in (('ml/d', 'ML/d'), ('ml/day', 'ML/d'), ('megalitres', 'ML/d'), ('gl/d', 'GL/d'),
                          ('m3/s', 'm³/s'), ('cumec', 'm³/s'), ('m3s', 'm³/s'), ('m3/d', 'm³/d'), ('m3/h', 'm³/h'),
                          ('ml/h', 'ML/h'), ('l/s', 'L/s'), ('l/min', 'L/min'), ('l/h', 'L/h'),
                          ('cfs', 'ft³/s (cfs)'), ('ft3/s', 'ft³/s (cfs)'), ('mgd', 'US Mgal/d')):
        if pattern in n:
            return unit
    return default
