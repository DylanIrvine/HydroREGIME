# the xlsx workbook

import io

import pandas as pd


def _write(writer, frame, sheet):
    frame = frame.copy()
    for c in frame.columns:
        if pd.api.types.is_datetime64_any_dtype(frame[c]):
            frame[c] = frame[c].dt.tz_localize(None) if getattr(frame[c].dt, 'tz', None) else frame[c]
    numeric = frame.select_dtypes('number').columns
    frame[numeric] = frame[numeric].round(6)
    frame.to_excel(writer, sheet_name=sheet[:31], index=False)
    ws = writer.sheets[sheet[:31]]
    ws.freeze_panes(1, 1)
    for i, column in enumerate(frame.columns):
        ws.set_column(i, i, min(max(len(str(column)) + 2, 11), 45))


def workbook(settings, sheets):
    # settings: table of Setting, Value. sheets: {name: DataFrame}, written in order after the settings
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine='xlsxwriter', datetime_format='yyyy-mm-dd hh:mm',
                        date_format='yyyy-mm-dd') as writer:
        settings.astype({'Value': str}).to_excel(writer, sheet_name='Settings', index=False)
        ws = writer.sheets['Settings']
        ws.set_column(0, 0, 46)
        ws.set_column(1, 1, 90)
        for name, frame in sheets.items():
            if frame is not None and len(frame):
                _write(writer, frame, name)
    return buffer.getvalue()
