import time

from voice_llm.vehicle import VehicleClient


v = VehicleClient("ws://127.0.0.1:8080", timeout=3)
v.connect()
try:
    for _ in range(30):
        v.poll()
        state = v.latest_state()
        if state:
            nav = state.get("navigation") or state.get("nav") or {}
            print(nav)
            break
        time.sleep(0.2)
finally:
    v.close()
