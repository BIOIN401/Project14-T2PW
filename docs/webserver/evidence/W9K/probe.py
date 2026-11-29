"""Run inside the worker container: probe.py pids | alive PID... | jobs"""
import os, sqlite3, sys

def alive(p):
    try:
        os.kill(int(p), 0)
        return "alive" if "Z" not in open(f"/proc/{p}/stat").read().split(")")[-1][:3] else "zombie"
    except (OSError, FileNotFoundError):
        return "gone"

if sys.argv[1] == "pids":
    print(open("/data/sleeper.pids").read().strip())
elif sys.argv[1] == "alive":
    print({p: alive(p) for p in sys.argv[2:]})
elif sys.argv[1] == "ppid":
    print(open(f"/proc/{sys.argv[2]}/stat").read().split(")")[-1].split()[1])
elif sys.argv[1] == "kill":
    import signal; os.kill(int(sys.argv[3]), getattr(signal, "SIG" + sys.argv[2]))
elif sys.argv[1] == "sleepers":
    print(sum(1 for d in os.listdir("/proc") if d.isdigit() and b"time.sleep(3600)" in open(f"/proc/{d}/cmdline", "rb").read()), "sleeper processes")
else:
    c = sqlite3.connect("/data/jobs.sqlite")
    print(c.execute("select id,state,attempt,status,failure_kind from items").fetchall())
    print(c.execute("select item_id,attempt,status,failure_kind,message from attempts").fetchall())
