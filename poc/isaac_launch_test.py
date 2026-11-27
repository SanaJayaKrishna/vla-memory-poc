import time
t0 = time.time()
def mark(msg):
    print(f">>> [{time.time() - t0:6.1f} s] {msg}", flush=True)

mark("1 start")
import omnigibson as og
mark("2 import omnigibson OK")
og.launch()
mark("3 og.launch() OK: Isaac Sim 5.1 is up")
try:
    for _ in range(20):
        og.sim.render()
    mark("4 rendered 20 frames OK")
except Exception as e:
    mark(f"4 render raised {type(e).__name__}: {e}")
mark("5 calling og.shutdown()")
og.shutdown()
mark("6 og.shutdown() returned")
