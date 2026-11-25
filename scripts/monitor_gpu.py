"""Record whole-run GPU usage independently of per-process PyTorch peaks."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import subprocess
import time


def monitor(output,interval=5):
    stopped=False
    def stop(*_):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    count=peak=0;started=time.monotonic()
    with output.open('a',buffering=1) as log:
        while not stopped:
            result=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu',
                '--format=csv,noheader,nounits'],text=True,capture_output=True,timeout=15)
            record={'utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-started}
            if result.returncode:
                record['error']=result.stderr.strip()
            else:
                record['gpus']=[dict(zip(['index','used_mib','total_mib','utilization_percent'],map(int,row)))
                    for row in csv.reader(result.stdout.splitlines())]
                peak=max(peak,*(gpu['used_mib'] for gpu in record['gpus']))
            log.write(json.dumps(record)+'\n');count+=1
            if count%12==1:print(json.dumps({'samples':count,'peak_used_mib':peak}),flush=True)
            deadline=time.monotonic()+interval
            while not stopped and time.monotonic()<deadline:
                time.sleep(min(.25,max(0,deadline-time.monotonic())))
        log.write(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),'stopped_cleanly':True,
            'samples':count,'peak_used_mib':peak,'elapsed_seconds':time.monotonic()-started})+'\n')
    print(json.dumps({'stopped_cleanly':True,'samples':count,'peak_used_mib':peak}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--interval',type=float,default=5)
    args=p.parse_args()
    if not .1<=args.interval<=60:p.error('interval must be in [.1,60]')
    monitor(args.output,args.interval)
