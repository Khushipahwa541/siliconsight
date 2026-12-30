from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
template=(ROOT/'dashboard.template.html').read_text()
model=(ROOT/'artifacts'/'model.json').read_text()
(ROOT/'SiliconSight.html').write_text(template.replace('__MODEL_JSON__',model))
print('Dashboard built')
