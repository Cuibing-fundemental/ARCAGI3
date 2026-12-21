import json
import re
import subprocess
import time
from datetime import datetime,timezone,timedelta

def snapshot():
    result=subprocess.run(['ss','-tinp','( sport = :48040 or sport = :36121 or sport = :60980 )'],capture_output=True,text=True,check=True)
    print('TIME',datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),flush=True)
    print(result.stdout,flush=True)
    return result.stdout
first=snapshot()
time.sleep(20)
second=snapshot()
print('IDENTICAL_TCP_DETAILS',first==second,flush=True)
