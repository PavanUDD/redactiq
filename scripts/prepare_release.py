"""Build a reviewable publication checkout from explicit project-only paths."""
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'publish'; OUT=ROOT/'deliverables'
DEST.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
paths=['README.md','THIRD_PARTY.md','LICENSE','requirements.txt','pipeline.py','app.py',
 '.github/workflows/pages.yml','models/yunet.onnx','models/LICENSE-YUNET',
 'assets/astronaut.png','assets/office-meeting-pexels-4630106.mp4',
 'scripts/make_demo.py','scripts/make_real_demo.py','scripts/evaluate.py','scripts/bundle_demo.py',
 'scripts/fetch_assets.py','scripts/prepare_release.py',
 'tests/test_pipeline.py','tests/test_real_demo.py','tests/frontend.test.cjs',
 'reports/evaluation.json','reports/ground_truth.json','reports/real_ground_truth.json',
 'reports/real_evaluation.json','reports/REAL_FOOTAGE.md','reports/FAILURE_ANALYSIS.md','reports/INTERVIEW.md']
paths += [p.relative_to(ROOT).as_posix() for p in (ROOT/'web/dist').rglob('*') if p.is_file() and p.suffix!='.zip']
for name in paths:
    src=ROOT/name; dst=DEST/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
# The app permits local API discovery only on loopback hostnames. On GitHub Pages
# it makes no health/API request and never enables the hidden upload controls.
(DEST/'.gitignore').write_text('.venv/\n__pycache__/\n*.pyc\nruntime/\npublish/\ndeliverables/\n*.avi\n',encoding='utf-8')
(DEST/'web/dist/.nojekyll').write_text('',encoding='utf-8')
paths += ['.gitignore','web/dist/.nojekyll']
secret_patterns=[r'gh[pousr]_[A-Za-z0-9]{25,}',r'github_pat_[A-Za-z0-9_]{30,}',r'AKIA[A-Z0-9]{16}',r'-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----']
for name in paths:
    p=DEST/name
    if p.suffix in ['.py','.js','.json','.md','.html','.yml','.txt']:
        content=p.read_text(encoding='utf-8')
        for pattern in secret_patterns:
            if re.search(pattern,content): raise RuntimeError('Potential secret in '+name)
inventory=[dict(path=name,bytes=(DEST/name).stat().st_size,sha256=hashlib.sha256((DEST/name).read_bytes()).hexdigest()) for name in sorted(set(paths))]
(DEST/'PUBLICATION_MANIFEST.json').write_text(json.dumps(inventory,indent=2),encoding='utf-8')
paths.append('PUBLICATION_MANIFEST.json')
with zipfile.ZipFile(OUT/'redactiq-source.zip','w',zipfile.ZIP_DEFLATED) as z:
    for name in sorted(set(paths)):z.write(DEST/name,'redactiq/'+name)
shutil.copyfile(OUT/'redactiq-source.zip',DEST/'web/dist/redactiq-source.zip')
with zipfile.ZipFile(OUT/'redactiq-static.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted((DEST/'web/dist').rglob('*')):
        if p.is_file():z.write(p,p.relative_to(DEST/'web/dist').as_posix())
print(json.dumps(dict(files=len(paths)+1,source_mib=round((OUT/'redactiq-source.zip').stat().st_size/2**20,2),static_mib=round((OUT/'redactiq-static.zip').stat().st_size/2**20,2),repository=str(DEST)),indent=2))
