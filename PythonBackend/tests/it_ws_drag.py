import os
import asyncio
import json
import time

import websockets


async def main():
    errors = []
    closed = None
    async with websockets.connect(f"ws://127.0.0.1:{os.environ.get(\'EAI_PORT\', \'8765\')}/ws", max_size=8_000_000) as ws:
        q = None
        states = 0
        t0 = time.time()
        # 先拿一帧 state 里的关节角
        while time.time() - t0 < 2:
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=2))
            if msg.get("type") == "state":
                q = [j["pos"] for j in msg["data"]["joints"]]
                states += 1
                break
        print("initial q:", q)
        last_send = 0.0
        i = 0
        while time.time() - t0 < 12:
            try:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.05))
                if msg.get("type") == "state":
                    states += 1
                    q = [j["pos"] for j in msg["data"]["joints"]]
                elif msg.get("type") == "response":
                    if not msg.get("ok"):
                        errors.append(msg.get("error"))
            except asyncio.TimeoutError:
                pass
            now = time.time()
            if now - last_send > 0.15:
                last_send = now
                i += 1
                # 模拟拖拽：目标角在当前位置上偏 0.3 rad（夹到限位内）
                target = [float(v) + (0.3 if k == 0 else 0.0) for k, v in enumerate(q)]
                await ws.send(json.dumps({"type": "cmd", "id": f"t{i}",
                                               "cmd": "robot.move_j",
                                               "args": {"q": target, "speed": 2.5}}))
        print("sent", i, "cmds, states", states, "errors", len(errors))
        print("sample errors:", errors[:3])
        await asyncio.sleep(1.0)
        try:
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=2))
            print("after traffic, got", msg.get("type"))
        except Exception as exc:  # noqa: BLE001
            print("after traffic, connection problem:", type(exc).__name__, exc)
            closed = str(exc)
    print("closed:", closed)


asyncio.run(main())
