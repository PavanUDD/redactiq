import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'web'/'dist'/'demo'
data=json.loads((path/'analysis.json').read_text(encoding='utf-8'))
(path/'data.js').write_text('window.REDACTIQ_DEMO = '+json.dumps(data)+';\n',encoding='utf-8')
print('Bundled analysis: direct file opening and static hosting supported.')
