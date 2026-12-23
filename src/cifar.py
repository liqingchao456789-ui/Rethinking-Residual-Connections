# Retrieve the official binary archive with HTTP ranges, then verify and train locally on the runtime.
from pathlib import Path
import hashlib, sys, os, time, concurrent.futures, urllib.request, subprocess
def md5(p):
    with p.open("rb") as fp: return hashlib.file_digest(fp,'md5').hexdigest()
def fetch_and_check(work):
    total=170052171
    archive=work/'cifar-10-binary.tar.gz'
    url='https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz'
    expected='c32a1d4ab5d03f1284b67883e8d87530'
    if archive.exists() and md5(archive)==expected:return archive
    start=archive.stat().st_size if archive.exists() and archive.stat().st_size<total else 0
    step=4*1024*1024
    offsets=list(range(start,total,step))
    def get(lo):
        hi=min(lo+step,total)-1
        dst=work/f'cifar10.{lo}.part'
        if dst.exists() and dst.stat().st_size==hi-lo+1:return dst
        for attempt in range(3):
            try:
                rq=urllib.request.Request(url,headers={'Range':f'bytes={lo}-{hi}'})
                with urllib.request.urlopen(rq,timeout=40) as rr:
                    assert rr.status==206 and rr.headers['Content-Range']==f'bytes {lo}-{hi}/{total}'
                    blob=rr.read()
                assert len(blob)==hi+1-lo
                dst.write_bytes(blob)
                return dst
            except Exception:
                if attempt==2:raise
                time.sleep(2+attempt*3)
    print('Official CIFAR-10 binary, continuing at byte',start,'of',total,flush=True)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for i,dst in enumerate(pool.map(get,offsets)):
            print('Range',i+1,'of',len(offsets),'verified length',dst.stat().st_size,flush=True)
    complete=work/'official_merged.tar.gz'
    with complete.open('wb') as fd:
        if start:fd.write(archive.read_bytes())
        for lo in offsets:fd.write((work/f'cifar10.{lo}.part').read_bytes())
    assert md5(complete)==expected
    os.replace(complete,archive)
    return archive
