"""Presentation-order-independent digests for the exact DOT CSV exports.
GNU gzip and GNU sort. Includes header and repeated rows. Never edits inputs.
"""
from argparse import ArgumentParser
import csv
import hashlib
import os
from pathlib import Path
from subprocess import Popen, PIPE
from tempfile import TemporaryDirectory
import pandas as pd
from extract import NG, D, SOURCES

def canonical(path):
    # All these tables are numerical, except for simple labels and missingness codes.
    # We hash every physical record byte, even unused columns. The line sorting
    # removes only differences due to record order.
    env=dict(os.environ,LC_ALL="C")
    with TemporaryDirectory(prefix='record_sort_',dir='checks') as scratch:
        h=hashlib.sha256()
        lines=0
        with Popen(['gzip','-d','-c',str(path)],stdout=PIPE,env=env) as reader:
            with Popen(['sort','-T',scratch,'-S','700M','--parallel=2'],stdin=reader.stdout,stdout=PIPE,env=env) as sorter:
                reader.stdout.close()
                for block in iter(lambda:sorter.stdout.read(2**20),b''):
                    h.update(block)
                    lines+=block.count(b'\n')
                if sorter.wait():raise RuntimeError('sort failed')
            if reader.wait():raise RuntimeError('file decompression failed')
    return h.hexdigest(),lines-1

def used_digest(path):
    keep=['vehicle_id','frame_id','global_time','local_y','v_length','lane_id','v_vel','preceding']
    df=pd.read_csv(path,usecols=keep,low_memory=False,float_precision='round_trip')
    df=df.sort_values(keep,ignore_index=True)
    assert df[keep].notna().all().all()
    # normalized to binary64 for version-independent representation of integer columns
    h=hashlib.sha256()
    for k in keep:
        h.update(df[k].to_numpy(dtype='<f8').tobytes())
    return h.hexdigest()

def main():
    p=ArgumentParser()
    p.add_argument('--out',type=Path,default=Path("checks/record_digests.csv"))
    p.add_argument('sites',nargs='*',default=list(SOURCES))
    args=p.parse_args()
    with args.out.open('w',encoding='ascii',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['series','rows','sha256_sorted_lines','sha256_selected_ngsim'])
        for tag in args.sites:
            ng=tag in ['I80','US101']
            fn=(NG if ng else D)/(SOURCES[tag]+'.csv.gz')
            h,rows=canonical(fn)
            h8=used_digest(fn) if ng else ''
            w.writerow([tag,rows,h,h8])
            f.flush()
            print(tag,rows,h,h8,flush=True)
if __name__=='__main__': main()
