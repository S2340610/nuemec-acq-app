"""Render a report_*.md written by compare_with_notebook.py to a landscape A4 PDF (needs PySide6).
Usage: python tests/report_to_pdf.py tests/report_YYYYMMDD.md"""
import html
import re
import sys

from PySide6 import QtCore, QtGui

app = QtGui.QGuiApplication([])
src = sys.argv[1]
out = src[:-3] + '.pdf'


def inline(t):
    t = html.escape(t)
    t = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', t)
    return re.sub(r'`(.+?)`', r'<tt>\1</tt>', t)


parts, rows = [], []


def flush():
    global rows
    if rows:
        body = ''.join(
            '<tr>' + ''.join(f'<td bgcolor="{ {"PASS": "#e8f5e9", "NOTE": "#fff8e1", "FAIL": "#ffebee"}.get(r[1], "#ffffff") }">'
                             f'{inline(c)}</td>' for c in r) + '</tr>' for r in rows)
        parts.append('<table width="100%" border="1" cellspacing="0" cellpadding="2">'
                     '<tr bgcolor="#dddddd"><th width="30%">Comparison</th><th width="6%">Result</th>'
                     '<th width="8%">Largest difference</th><th>Note</th></tr>' + body + '</table>')
        rows = []


for line in open(src).read().splitlines():
    if line.startswith('|'):
        cells = [c.strip() for c in line.strip('|').split('|')]
        if cells[0] in ('Comparison',) or set(cells[0]) <= set('-'):
            continue
        rows.append(cells)
        continue
    flush()
    if line.startswith('# '):
        parts.append(f'<h2>{inline(line[2:])}</h2>')
    elif line.startswith('## '):
        parts.append(f'<h3>{inline(line[3:])}</h3>')
    elif line.strip():
        parts.append(f'<p>{inline(line.strip())}</p>')
flush()
doc = QtGui.QTextDocument()
doc.setDefaultFont(QtGui.QFont('Helvetica', 7))
doc.setHtml('<html><body style="font-size:7pt">' + ''.join(parts) + '</body></html>')
w = QtGui.QPdfWriter(out)
w.setResolution(96)
w.setPageSize(QtGui.QPageSize(QtGui.QPageSize.A4))
w.setPageOrientation(QtGui.QPageLayout.Landscape)
w.setPageMargins(QtCore.QMarginsF(10, 10, 10, 10), QtGui.QPageLayout.Millimeter)
r = w.pageLayout().paintRectPixels(96)
doc.setPageSize(QtCore.QSizeF(r.width(), r.height()))
doc.print_(w)
print(out)
