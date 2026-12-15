"""Local FastAPI service. Bound to loopback; raw uploads never go to the public demo."""
import json
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pipeline import ROOT, analyze

RUNTIME=ROOT/'runtime'; RUNTIME.mkdir(exist_ok=True)
app=FastAPI(title='RedactIQ local analysis',version='1.0.0')
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost','testserver'])
pool=ThreadPoolExecutor(max_workers=1)
jobs={}; guard=threading.Lock(); LIMIT=40*1024*1024


def prune():
    now=time.time()
    with guard:
        expired=[k for k,j in jobs.items() if now-j['created']>3600 and j['status'] not in ['queued','running']]
        for k in expired:
            shutil.rmtree(RUNTIME/k,ignore_errors=True); jobs.pop(k,None)


def origin_check(request):
    origin=request.headers.get('origin')
    if origin and origin!=str(request.base_url).rstrip('/'):
        raise HTTPException(403,'Cross-origin writes are disabled.')


@app.get('/api/health')
def health():
    prune()
    return {'status':'ok','mode':'local','max_frames':1800,'max_file_mb':40,'retention':'Delete explicitly; expired jobs removed on the next API request after one hour. Restart removes old jobs.'}


def process(job_id):
    job=jobs[job_id]; job['status']='running'; folder=RUNTIME/job_id
    try:
        def progress(v): job['progress']=round(v,3)
        result=analyze(folder/'original.mp4',folder/'redacted.mp4',progress=progress)
        result['media']={n:f'/api/jobs/{job_id}/media/{n}' for n in ['original','redacted']}
        result['provenance']='User-supplied local pair. No ground truth: recall and accuracy cannot be estimated.'
        (folder/'analysis.json').write_text(json.dumps(result),encoding='utf-8')
        job.update(status='complete',progress=1)
    except Exception as exc:
        job.update(status='failed',error=str(exc)[:400])
        for name in ['original.mp4','redacted.mp4']:
            (folder/name).unlink(missing_ok=True)


@app.post('/api/analyze',status_code=202)
async def submit(request:Request, original:UploadFile=File(...),redacted:UploadFile=File(...)):
    origin_check(request); prune()
    with guard:
        if any(j['status'] in ['queued','running'] for j in jobs.values()):
            raise HTTPException(409,'An analysis is already running. Wait for it to complete.')
        if len(jobs)>=8: raise HTTPException(429,'Delete a previous local analysis before adding another.')
        job_id=uuid.uuid4().hex
        jobs[job_id]=dict(id=job_id,status='queued',progress=0,created=time.time())
    folder=RUNTIME/job_id; folder.mkdir()
    try:
        for name,upload in [('original',original),('redacted',redacted)]:
            if Path(upload.filename or '').suffix.lower()!='.mp4':
                raise HTTPException(400,'Please provide two MP4 files.')
            size=0
            with open(folder/f'{name}.mp4','wb') as f:
                while chunk:=await upload.read(1024*1024):
                    size+=len(chunk)
                    if size>LIMIT: raise HTTPException(413,'Each video must be under 40 MB.')
                    f.write(chunk)
        pool.submit(process,job_id)
        return {'id':job_id}
    except Exception:
        shutil.rmtree(folder,ignore_errors=True)
        with guard: jobs.pop(job_id,None)
        raise
    finally:
        await original.close(); await redacted.close()


def get_job(job_id):
    prune()
    if job_id not in jobs: raise HTTPException(404,'Analysis not found or expired.')
    return jobs[job_id]


@app.get('/api/jobs/{job_id}')
def job_status(job_id:str): return get_job(job_id)


@app.get('/api/jobs/{job_id}/report')
def report(job_id:str):
    if get_job(job_id)['status']!='complete': raise HTTPException(409,'Analysis is not complete.')
    return FileResponse(RUNTIME/job_id/'analysis.json',media_type='application/json')


@app.get('/api/jobs/{job_id}/media/{name}')
def media(job_id:str,name:str):
    if get_job(job_id)['status']!='complete' or name not in ['original','redacted']: raise HTTPException(404)
    return FileResponse(RUNTIME/job_id/f'{name}.mp4',media_type='video/mp4')


@app.delete('/api/jobs/{job_id}')
def delete(job_id:str,request:Request):
    origin_check(request)
    job=get_job(job_id)
    if job['status'] in ['queued','running']: raise HTTPException(409,'Wait until processing finishes before deleting.')
    shutil.rmtree(RUNTIME/job_id,ignore_errors=True)
    with guard: jobs.pop(job_id,None)
    return {'deleted':True}


# Old jobs have no in-memory ownership after restart; remove only UUID directories.
for old in RUNTIME.iterdir():
    if old.is_dir() and len(old.name)==32 and all(c in '0123456789abcdef' for c in old.name):
        shutil.rmtree(old,ignore_errors=True)

app.mount('/',StaticFiles(directory=ROOT/'web'/'dist',html=True),name='web')
