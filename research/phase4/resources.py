"""Sample actual remaining training resources without claiming a full-run peak."""
from datetime import datetime,timezone
import time
import psutil
from research.phase4.common import ROOT,write


def run():
    rows=[]
    while True:
        active=[]
        for p in psutil.process_iter(['cmdline']):
            try:
                cmd=p.info['cmdline'] or []
                if 'research.phase4.adapt' not in cmd:continue
                active.append(p);cpu=p.cpu_times();rows.append(dict(created_utc=datetime.now(timezone.utc).isoformat(),pid=p.pid,rss_mb=p.memory_info().rss/(1024**2),cpu_user_seconds=cpu.user,cpu_system_seconds=cpu.system,threads=p.num_threads()))
            except (psutil.NoSuchProcess,psutil.AccessDenied):continue
        write(ROOT/'resource_samples.json',dict(samples=rows,scope='Sampled during the remaining Phase4 adaptation work, not a continuously observed whole-study peak; concurrent workloads vary.',peak_observed_rss_mb=max((r['rss_mb'] for r in rows),default=None)))
        if not active:break
        time.sleep(10)


if __name__=='__main__':run()
