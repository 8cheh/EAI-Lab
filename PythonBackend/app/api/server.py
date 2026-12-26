"""本机 HTTP/WebSocket 服务：Unity/Godot 前端与用户脚本的唯一入口。

- 只监听 127.0.0.1（回环地址），不对外网开放；
- REST 用于配置、查询、单次命令；
- WebSocket 用于高频状态推送、日志、IDE 输出、训练进度、节点执行状态。
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..config import SETTINGS
from ..lab import LabError, Laboratory
from ..simulation.scene import COLOR_RGB, PRESETS, PRESET_DESCRIPTIONS
from .script_runner import ScriptRunner

logger = logging.getLogger("eai.api")


# ------------------------------------------------------------------ 错误
def _err(exc: Exception) -> JSONResponse:
    if isinstance(exc, LabError):
        code = exc.code or "lab_error"
        status = 404 if code == "not_found" else (409 if code == "conflict" else 400)
        return JSONResponse(status_code=status, content={
            "ok": False, "error": {"message": str(exc), "code": code, "detail": exc.detail}})
    if isinstance(exc, (ValueError, KeyError, TypeError)):
        # 参数/类型错误：给用户看得懂的中文，同时保留原始信息便于排查
        return JSONResponse(status_code=400, content={
            "ok": False, "error": {"message": f"参数不合法：{exc}", "code": "bad_request",
                                   "detail": {"raw": str(exc)}}})
    logger.exception("未处理的服务器异常")
    return JSONResponse(status_code=500, content={
        "ok": False, "error": {"message": "服务器内部错误（详情见后端日志）",
                               "code": "internal_error",
                               "detail": {"type": type(exc).__name__}}})


def _ok(result: Any = None) -> dict[str, Any]:
    return {"ok": True, "result": result}


# --------------------------------------------------------------- WebSocket
class WSHub:
    """向所有已连接前端广播消息（线程安全）。

    - 事件消息（log/medal/flow/ide_output）进入有界队列，不会被状态帧挤掉；
    - 状态帧只保留最新一帧（合并），高频推送时旧帧直接被覆盖；
    - 每个客户端并发发送并带超时，慢客户端会被断开而不拖住其他客户端。
    """

    EVENT_QUEUE_SIZE = 1024
    SEND_TIMEOUT = 2.0

    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue[dict[str, Any]] | None = None
        self._latest_state: dict[str, Any] | None = None
        self._wake: asyncio.Event | None = None
        self._task: asyncio.Task | None = None
        self._lock = threading.Lock()
        self._static_bodies_fn: Any = None

    def set_static_bodies_provider(self, fn: Any) -> None:
        self._static_bodies_fn = fn

    def attach(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        self._queue = asyncio.Queue(maxsize=self.EVENT_QUEUE_SIZE)
        self._latest_state = None
        self._wake = asyncio.Event()
        self._task = loop.create_task(self._drain())

    async def _send_one(self, ws: WebSocket, text: str) -> bool:
        async def _do() -> None:
            send_lock = getattr(ws, "_eai_send_lock", None)
            if send_lock is not None:
                async with send_lock:
                    await ws.send_text(text)
            else:
                await ws.send_text(text)
        try:
            await asyncio.wait_for(_do(), timeout=self.SEND_TIMEOUT)
            return True
        except Exception:
            return False

    def any_debug_contacts_subscribed(self) -> bool:
        for ws in list(self.clients):
            sub = getattr(ws, "_eai_sub", None)
            if isinstance(sub, dict) and bool((sub.get("debug") or {}).get("contacts", False)):
                return True
        return False

    def _serialize_for_client(
        self,
        ws: WebSocket,
        msg: dict[str, Any],
        default_text: str,
        static_names: set[str] | None,
    ) -> str:
        if msg.get("type") != "state" or not isinstance(msg.get("data"), dict):
            return default_text
        sub = getattr(ws, "_eai_sub", None)
        if not isinstance(sub, dict):
            # 旧版客户端默认不接收 debug 字段以保持完全向后兼容
            if "debug" in msg["data"]:
                trimmed = dict(msg)
                d = dict(msg["data"])
                d.pop("debug", None)
                trimmed["data"] = d
                return json.dumps(trimmed, ensure_ascii=False, default=str)
            return default_text

        dyn_only = bool(sub.get("dynamic_bodies_only", False))
        want_contacts = bool((sub.get("debug") or {}).get("contacts", False))
        has_debug = "debug" in msg["data"]
        if not dyn_only and (want_contacts or not has_debug):
            return default_text

        d = dict(msg["data"])
        if dyn_only and static_names:
            d["bodies"] = [b for b in d.get("bodies", []) if b.get("name") not in static_names]
        if not want_contacts and "debug" in d:
            d.pop("debug", None)
        out = dict(msg)
        out["data"] = d
        return json.dumps(out, ensure_ascii=False, default=str)

    async def _deliver(self, msg: dict[str, Any]) -> None:
        clients = list(self.clients)
        if not clients:
            return
        default_text = json.dumps(msg, ensure_ascii=False, default=str)
        static_names: set[str] | None = None
        if msg.get("type") == "state" and self._static_bodies_fn is not None:
            if any(
                isinstance(getattr(ws, "_eai_sub", None), dict)
                and bool(getattr(ws, "_eai_sub").get("dynamic_bodies_only", False))
                for ws in clients
            ):
                try:
                    static_names = self._static_bodies_fn()
                except Exception:
                    static_names = None

        results = await asyncio.gather(*(
            self._send_one(
                ws,
                self._serialize_for_client(ws, msg, default_text, static_names),
            )
            for ws in clients
        ))
        for ws, ok in zip(clients, results):
            if not ok:
                self.clients.discard(ws)
                try:
                    await ws.close()
                except Exception:
                    pass

    async def _drain(self) -> None:
        assert self._queue is not None and self._wake is not None
        while True:
            await self._wake.wait()
            self._wake.clear()
            while self._queue is not None and not self._queue.empty():
                await self._deliver(self._queue.get_nowait())
            state, self._latest_state = self._latest_state, None
            if state is not None:
                await self._deliver(state)

    def _enqueue(self, msg: dict[str, Any], droppable: bool) -> None:
        if self._queue is None or self._wake is None:
            return
        if droppable:
            self._latest_state = msg
        else:
            try:
                self._queue.put_nowait(msg)
            except asyncio.QueueFull:
                # 事件队列满说明客户端长期卡死；丢最旧事件并记录，保证新事件可达
                try:
                    self._queue.get_nowait()
                    self._queue.put_nowait(msg)
                except Exception:
                    pass
                logger.warning("WebSocket 事件队列已满，丢弃最旧事件")
        self._wake.set()

    def broadcast(self, msg: dict[str, Any], *, droppable: bool = False) -> None:
        """从任意线程安全地投递消息；droppable=True 时队列满则丢弃（状态帧）。"""
        loop = self.loop
        if self._queue is None or loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._enqueue, msg, droppable)
        except RuntimeError:
            pass

    async def close_all(self) -> None:
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._queue = None
        self._wake = None
        self._latest_state = None
        self.loop = None
        for ws in list(self.clients):
            try:
                await ws.close()
            except Exception:
                pass
        self.clients.clear()


# ------------------------------------------------------------------ 应用
def create_app(lab: Laboratory | None = None) -> FastAPI:
    lab = lab or Laboratory(scene_name=SETTINGS.default_scene, realtime=True)

    hub = WSHub()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        loop = asyncio.get_running_loop()
        hub.attach(loop)
        hub.set_static_bodies_provider(lab.engine.sim.static_body_names)
        app.state.lab = lab
        app.state.hub = hub

        # 引擎状态 → WebSocket（附加实时 task_eval，保持与 REST /api/state 结构一致）
        def on_state(snap: dict[str, Any]) -> None:
            try:
                snap["task_eval"] = lab.evaluate_task(snap)
            except Exception:
                pass
            hub.broadcast({"type": "state", "v": SETTINGS.protocol_version,
                           "ts": time.time(), "data": snap}, droppable=True)

        def on_event(evt: dict[str, Any]) -> None:
            etype = evt.get("type")
            if etype == "log":
                hub.broadcast({"type": "log", "v": SETTINGS.protocol_version, "data": evt})
            elif etype == "debug":
                hub.broadcast({"type": "debug", "v": "2.0", "data": evt})

        def on_scene_changed(rev: int) -> None:
            try:
                model_payload = lab.robot_model()
            except Exception:
                return
            hub.broadcast({
                "type": "scene_model",
                "v": "2.0",
                "revision": int(rev),
                "data": model_payload,
            })

        lab.engine.add_state_listener(on_state)
        lab.engine.add_event_listener(on_event)
        lab.engine.add_scene_listener(on_scene_changed)

        def on_medal(payload: dict[str, Any]) -> None:
            hub.broadcast({"type": "medal", "v": SETTINGS.protocol_version, "data": payload})

        lab.medals.add_listener(on_medal)

        def on_flow(evt: dict[str, Any]) -> None:
            hub.broadcast({"type": "flow", "v": SETTINGS.protocol_version, "data": evt})

        lab.flows.add_listener(on_flow)

        def on_script_output(payload: dict[str, Any]) -> None:
            hub.broadcast({"type": "ide_output", "v": SETTINGS.protocol_version, "data": payload})

        lab.script_runner = ScriptRunner(on_output=on_script_output)
        if not lab.engine.running:
            lab.engine.start()
        if not lab.low_end_mode:
            lab.engine.log("info", "server", "后端已就绪（高性能模式）")
        try:
            yield
        finally:
            lab.engine.remove_state_listener(on_state)
            lab.engine.remove_event_listener(on_event)
            lab.engine.remove_scene_listener(on_scene_changed)
            lab.medals.remove_listener(on_medal)
            lab.flows.remove_listener(on_flow)
            await hub.close_all()
            lab.shutdown()

    app = FastAPI(title="Embodied AI Laboratory Backend", version=SETTINGS.server_version,
                  lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=SETTINGS.cors_origins,
        allow_origin_regex=r"^https?://(?:localhost|127\.0\.0\.1)(?::\d+)?$",
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(LabError)
    async def _lab_error_handler(_request: Request, exc: LabError):
        return _err(exc)

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(_request: Request, exc: RequestValidationError):
        errors = exc.errors()
        first = errors[0] if errors else {}
        loc = ".".join(str(x) for x in first.get("loc", [])) or "body"
        return JSONResponse(status_code=400, content={
            "ok": False,
            "error": {"message": f"请求参数不合法：{loc}（{first.get('type', 'invalid')}）",
                      "code": "bad_request",
                      "detail": {"errors": errors[:3]}}})

    @app.exception_handler(StarletteHTTPException)
    async def _http_exception_handler(_request: Request, exc: StarletteHTTPException):
        mapping = {
            403: ("没有权限访问该接口", "forbidden"),
            404: ("接口不存在", "not_found"),
            405: ("该接口不支持此请求方法", "method_not_allowed"),
        }
        message, code = mapping.get(exc.status_code, (f"请求失败（HTTP {exc.status_code}）", "http_error"))
        return JSONResponse(status_code=exc.status_code, content={
            "ok": False, "error": {"message": message, "code": code}})

    @app.exception_handler(Exception)
    async def _generic_exception_handler(_request: Request, exc: Exception):
        logger.exception("未处理的请求异常")
        return JSONResponse(status_code=500, content={
            "ok": False, "error": {"message": "服务器内部错误（详情见后端日志）",
                                   "code": "internal_error",
                                   "detail": {"type": type(exc).__name__}}})

    def L(request: Request) -> Laboratory:
        return request.app.state.lab

    # -------------------------------------------------------------- 基础
    @app.get("/api/health")
    def health(request: Request):
        return L(request).health()

    @app.get("/api/state")
    def state(request: Request):
        return L(request).state()

    @app.get("/api/robot/model")
    def robot_model(request: Request):
        return L(request).robot_model()

    @app.get("/api/robots")
    def list_robots(request: Request):
        lab_ = L(request)
        return {
            "robots": lab_.list_robots(),
            "current": lab_.engine.sim.profile.profile_id,
        }

    @app.post("/api/robot/load")
    def load_robot(request: Request, payload: dict = Body(...)):
        try:
            key = payload.get("profile_id") or payload.get("path") or ""
            if not str(key).strip():
                raise LabError("需要提供 profile_id 或 path 参数", code="bad_argument")
            return _ok(L(request).load_robot(str(key)))
        except Exception as exc:
            return _err(exc)

    @app.get("/api/assets/mesh/{mesh_hash}")
    def asset_mesh(request: Request, mesh_hash: str):
        sim = L(request).engine.sim
        blob = sim.asset_registry.get_mesh(mesh_hash)
        if blob is None:
            # 兜底触发一次导出以填充缓存（例如服务端冷启动后直接按哈希访问）
            sim.display_model(scene_revision=L(request).engine.scene_revision)
            blob = sim.asset_registry.get_mesh(mesh_hash)
        if blob is None:
            raise HTTPException(status_code=404, detail=f"mesh asset not found: {mesh_hash}")
        return Response(
            content=blob,
            media_type="application/octet-stream",
            headers={"Cache-Control": "public, max-age=31536000, immutable"},
        )

    @app.get("/api/assets/texture/{tex_hash}")
    def asset_texture(request: Request, tex_hash: str):
        sim = L(request).engine.sim
        blob = sim.asset_registry.get_texture(tex_hash)
        if blob is None:
            sim.display_model(scene_revision=L(request).engine.scene_revision)
            blob = sim.asset_registry.get_texture(tex_hash)
        if blob is None:
            raise HTTPException(status_code=404, detail=f"texture asset not found: {tex_hash}")
        return Response(
            content=blob,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=31536000, immutable"},
        )

    @app.get("/api/perf")
    def perf(request: Request):
        return L(request).perf()

    @app.get("/api/progress")
    def progress(request: Request):
        return L(request).progress()

    @app.get("/api/logs")
    def logs(request: Request, limit: int = 200):
        clamped_limit = max(1, min(int(limit), 2000))
        return L(request).db.recent_logs(limit=clamped_limit)

    @app.get("/api/events")
    def events(request: Request):
        return list(L(request).engine.events)[-100:]

    # -------------------------------------------------------------- 运动
    @app.post("/api/robot/joints")
    def robot_joints(request: Request, payload: dict = Body(...)):
        try:
            return _ok(L(request).move_j(payload.get("q"), speed=float(payload.get("speed", 1.0))))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/robot/joint")
    def robot_joint(request: Request, payload: dict = Body(...)):
        try:
            lab_ = L(request)
            dof = lab_.engine.sim.binding.dof
            idx = int(payload.get("index", 0))
            if not 0 <= idx < dof:
                raise LabError(f"关节索引必须在 0..{dof - 1}，收到 {idx}", code="bad_argument")
            if "value" in payload:
                q = lab_.engine.sim.joint_positions()
                q[idx] = float(payload["value"])
                return _ok(lab_.move_j(q, speed=float(payload.get("speed", 0.5)),
                                       label="单关节运动"))
            return _ok(lab_.jog_joint(idx, float(payload.get("delta", 0.05))))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/robot/cartesian")
    def robot_cartesian(request: Request, payload: dict = Body(...)):
        try:
            lab_ = L(request)
            return _ok(lab_.move_l(payload.get("position"), euler=payload.get("euler"),
                                   quat=payload.get("quat"),
                                   speed=float(payload.get("speed", 0.1))))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/robot/velocity")
    def robot_velocity(request: Request, payload: dict = Body(...)):
        try:
            return _ok(L(request).move_velocity(payload.get("velocities")))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/robot/gripper")
    def robot_gripper(request: Request, payload: dict = Body(...)):
        try:
            lab_ = L(request)
            action = payload.get("action")
            if action == "open":
                return _ok(lab_.gripper_open())
            if action == "close":
                return _ok(lab_.gripper_close())
            if "opening_m" in payload:
                return _ok(lab_.gripper(float(payload["opening_m"])))
            if "opening_mm" in payload:
                return _ok(lab_.gripper(float(payload["opening_mm"]) / 1000.0))
            raise LabError("需要 action 或 opening_m 参数", code="bad_argument")
        except Exception as exc:
            return _err(exc)

    @app.post("/api/robot/stop")
    def robot_stop(request: Request):
        try:
            return _ok(L(request).stop())
        except Exception as exc:
            return _err(exc)

    @app.post("/api/robot/home")
    def robot_home(request: Request):
        try:
            return _ok(L(request).home())
        except Exception as exc:
            return _err(exc)

    # ------------------------------------------------------------ 仿真控制
    @app.post("/api/sim/pause")
    def sim_pause(request: Request, payload: dict = Body(default={})):
        try:
            paused = payload.get("paused")
            if paused is None:
                paused = not L(request).engine.sim.paused
            return _ok(L(request).pause(bool(paused)))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/sim/reset")
    def sim_reset(request: Request):
        try:
            return _ok(L(request).reset())
        except Exception as exc:
            return _err(exc)

    @app.post("/api/sim/step")
    def sim_step(request: Request, payload: dict = Body(default={})):
        try:
            return _ok(L(request).step(int(payload.get("n", 1))))
        except Exception as exc:
            return _err(exc)

    # ------------------------------------------------------------- 运动学
    @app.post("/api/kinematics/fk")
    def kinematics_fk(request: Request, payload: dict = Body(default={})):
        try:
            return _ok(L(request).fk(payload.get("q")))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/kinematics/ik")
    def kinematics_ik(request: Request, payload: dict = Body(...)):
        try:
            return _ok(L(request).ik(payload.get("position"), euler=payload.get("euler"),
                                     quat=payload.get("quat"), seed=payload.get("seed")))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/plan/joint")
    def plan_joint(request: Request, payload: dict = Body(...)):
        try:
            return _ok(L(request).plan_joint(payload.get("q"), float(payload.get("speed", 1.0))))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/plan/cartesian")
    def plan_cartesian(request: Request, payload: dict = Body(...)):
        try:
            return _ok(L(request).plan_cartesian(
                payload.get("position"),
                payload.get("euler"),
                float(payload.get("speed", 0.1)),
                check_obstacles=bool(payload.get("check_obstacles", True)),
            ))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/plan/collision_free")
    def plan_collision_free(request: Request, payload: dict = Body(...)):
        try:
            return _ok(L(request).plan_collision_free(
                q_goal=payload.get("q") or payload.get("q_goal"),
                position=payload.get("position"),
                euler=payload.get("euler"),
                quat=payload.get("quat"),
                speed=float(payload.get("speed", 1.0)),
                seed=int(payload.get("seed", 0) or 0),
                max_iters=int(payload.get("max_iters", 800) or 800),
                include_objects=bool(payload.get("include_objects", False)),
            ))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/plan/execute")
    def plan_execute(request: Request):
        """执行最近一次规划的完整轨迹（笛卡尔规划会保留逐点 IK 检查）。"""
        try:
            return _ok(L(request).execute_last_plan())
        except Exception as exc:
            return _err(exc)

    # --------------------------------------------------------------- 场景
    @app.get("/api/scene")
    def scene(request: Request):
        return L(request).get_scene()

    @app.post("/api/scene/preset")
    def scene_preset(request: Request, payload: dict = Body(...)):
        try:
            return _ok(L(request).load_preset(str(payload.get("name", "basic"))))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/scene")
    def scene_set(request: Request, payload: dict = Body(...)):
        try:
            return _ok(L(request).set_scene(payload))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/scene/object")
    def scene_object(request: Request, payload: dict = Body(...)):
        try:
            lab_ = L(request)
            op = payload.get("op", "add")
            if op == "add":
                if "kind" not in payload or "color" not in payload:
                    raise LabError("新增物体需要指定 kind 和 color", code="bad_argument")
                return _ok(lab_.add_object(str(payload["kind"]), str(payload["color"]),
                                           float(payload.get("x", 0.4)),
                                           float(payload.get("y", 0.0)),
                                           payload.get("size")))
            if op == "remove":
                return _ok(lab_.remove_object(str(payload.get("object_id"))))
            if op == "move":
                return _ok(lab_.move_object(str(payload.get("object_id")), payload.get("pos")))
            raise LabError(f"未知操作 {op}", code="bad_argument")
        except Exception as exc:
            return _err(exc)

    @app.get("/api/scene/presets")
    def scene_presets(details: bool = False):
        names = list(PRESETS.keys()) + ["random_7"]
        if details:
            return [
                {
                    "name": n,
                    "title": PRESET_DESCRIPTIONS.get(n, {}).get("title", n),
                    "challenge": PRESET_DESCRIPTIONS.get(n, {}).get("challenge", "随机固定种子场景"),
                }
                for n in names
            ]
        return names

    # --------------------------------------------------------------- 任务引擎
    @app.get("/api/task/status")
    def task_status(request: Request):
        return L(request).task_status()

    @app.post("/api/task/spec")
    def task_spec_set(request: Request, payload: dict = Body(...)):
        try:
            spec = payload.get("task", payload)
            return _ok(L(request).set_task_spec(spec))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/task/reset")
    def task_reset(request: Request, payload: dict = Body(default={})):
        try:
            seed = payload.get("seed")
            return _ok(L(request).reset_task(
                seed=int(seed) if seed is not None else None,
                randomize=bool(payload.get("randomize", False)),
                object_jitter_xy=(
                    float(payload["object_jitter_xy"])
                    if payload.get("object_jitter_xy") is not None
                    else None
                ),
                zone_jitter_xy=(
                    float(payload["zone_jitter_xy"])
                    if payload.get("zone_jitter_xy") is not None
                    else None
                ),
            ))
        except Exception as exc:
            return _err(exc)

    # --------------------------------------------------------------- 视觉
    @app.get("/api/vision/capture")
    def vision_capture(request: Request, camera: str = "top_cam", width: int | None = None,
                       height: int | None = None, detect: bool = True,
                       include_image: bool = True, include_depth_image: bool = True,
                       image_format: str = "jpeg"):
        try:
            return _ok(L(request).vision_capture(
                camera, width, height, detect=detect, include_image=include_image,
                include_depth_image=include_depth_image, image_format=image_format))
        except Exception as exc:
            return _err(exc)

    @app.get("/api/vision/detect")
    def vision_detect(request: Request, camera: str = "top_cam", color: str | None = None,
                      shape: str | None = None, width: int | None = None,
                      height: int | None = None):
        try:
            return _ok({"detections": L(request).detect(color=color, shape=shape, camera=camera,
                                                       width=width, height=height)})
        except Exception as exc:
            return _err(exc)

    @app.get("/api/vision/detect_multiview")
    def vision_detect_multiview(
        request: Request,
        color: str | None = None,
        shape: str | None = None,
        cameras: str | None = None,
        width: int | None = None,
        height: int | None = None,
        allow_active_scan: bool = False,
    ):
        try:
            cam_list = [c.strip() for c in cameras.split(",") if c.strip()] if cameras else None
            return _ok(L(request).detect_multiview(
                color=color,
                shape=shape,
                cameras=cam_list,
                width=width,
                height=height,
                allow_active_scan=allow_active_scan,
            ))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/vision/pick")
    def vision_pick(request: Request, payload: dict = Body(default={})):
        try:
            return _ok(L(request).vision_pick(
                color=payload.get("color"), shape=payload.get("shape"),
                approach_h=float(payload.get("approach_h", 0.12)),
                grasp_depth=float(payload.get("grasp_depth", 0.012)),
                camera=payload.get("camera", "top_cam"),
                multiview=bool(payload.get("multiview", False)),
                avoid_obstacles=bool(payload.get("avoid_obstacles", False)),
            ))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/vision/servo")
    def vision_servo(request: Request, payload: dict = Body(...)):
        try:
            return _ok(L(request).vision_servo(
                color=str(payload.get("color", "red")), shape=payload.get("shape"),
                iterations=int(payload.get("iterations", 4)),
                tolerance=float(payload.get("tolerance", 0.01)),
                camera=str(payload.get("camera", "top_cam"))))
        except Exception as exc:
            return _err(exc)

    @app.get("/api/vision/stream")
    async def vision_stream(
        request: Request,
        camera: str = "wrist_cam",
        fps: float = 15.0,
        width: int = 320,
        height: int = 240,
        mode: str = "jpeg",
        channel: str = "rgb",
        quality: int = 80,
    ):
        lab_ = L(request)
        if mode == "mjpeg":
            clamped_fps = max(1.0, min(float(fps), 30.0))
            interval = 1.0 / clamped_fps

            async def _gen():
                while True:
                    if await request.is_disconnected():
                        break
                    t0 = time.monotonic()
                    jpg, _ts = await asyncio.to_thread(
                        lab_.vision_stream_frame,
                        camera,
                        width,
                        height,
                        quality=quality,
                        channel=channel,
                    )
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n"
                        + jpg + b"\r\n"
                    )
                    sleep_s = interval - (time.monotonic() - t0)
                    if sleep_s > 0:
                        await asyncio.sleep(sleep_s)

            return StreamingResponse(
                _gen(),
                media_type="multipart/x-mixed-replace; boundary=frame",
                headers={"Cache-Control": "no-store"},
            )
        try:
            jpg, sim_ts = await asyncio.to_thread(
                lab_.vision_stream_frame,
                camera,
                width,
                height,
                quality=quality,
                channel=channel,
            )
            return Response(
                content=jpg,
                media_type="image/jpeg",
                headers={
                    "Cache-Control": "no-store",
                    "X-Camera": camera,
                    "X-Sim-Time": f"{sim_ts:.4f}",
                },
            )
        except Exception as exc:
            return _err(exc)

    @app.get("/api/vision/segmentation")
    def vision_segmentation(
        request: Request,
        camera: str = "top_cam",
        width: int | None = None,
        height: int | None = None,
        include_image: bool = True,
    ):
        try:
            return _ok(
                L(request).vision_segmentation(
                    camera=camera,
                    width=width,
                    height=height,
                    include_image=include_image,
                )
            )
        except Exception as exc:
            return _err(exc)

    @app.get("/api/vision/pointcloud")
    def vision_pointcloud(
        request: Request,
        camera: str = "top_cam",
        width: int | None = None,
        height: int | None = None,
        stride: int = 4,
        max_depth: float = 3.0,
    ):
        try:
            return _ok(
                L(request).vision_pointcloud(
                    camera=camera,
                    width=width,
                    height=height,
                    stride=stride,
                    max_depth=max_depth,
                )
            )
        except Exception as exc:
            return _err(exc)

    # --------------------------------------------------------------- 示教
    @app.post("/api/demos/start")
    def demo_start(request: Request, payload: dict = Body(default={})):
        try:
            return _ok(L(request).demo_start(task=str(payload.get("task", "free")),
                                             meta=payload.get("meta")))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/demos/pause")
    def demo_pause(request: Request):
        try:
            return _ok(L(request).demo_pause())
        except Exception as exc:
            return _err(exc)

    @app.post("/api/demos/resume")
    def demo_resume(request: Request):
        try:
            return _ok(L(request).demo_resume())
        except Exception as exc:
            return _err(exc)

    @app.post("/api/demos/stop")
    def demo_stop(request: Request, payload: dict = Body(default={})):
        try:
            return _ok(L(request).demo_stop(bool(payload.get("success", False))))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/demos/cancel")
    def demo_cancel(request: Request):
        try:
            L(request).demo_cancel()
            return _ok({"cancelled": True})
        except Exception as exc:
            return _err(exc)

    @app.get("/api/demos/status")
    def demo_status(request: Request):
        return L(request).demo_status()

    @app.get("/api/demos")
    def demos(request: Request):
        return L(request).demos()

    @app.delete("/api/demos/{demo_id}")
    def demo_delete(request: Request, demo_id: int):
        try:
            return _ok(L(request).demo_delete(demo_id))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/demos/collect_batch")
    def demos_collect_batch(request: Request, payload: dict = Body(default={})):
        try:
            return _ok(L(request).collect_demos(
                task=str(payload.get("task", "pick_place")),
                n_episodes=int(payload.get("n_episodes", 20) or 20),
                base_seed=int(payload.get("base_seed", 0) or 0),
                randomize=bool(payload.get("randomize", True)),
                object_jitter_xy=(
                    float(payload["object_jitter_xy"])
                    if payload.get("object_jitter_xy") is not None
                    else None
                ),
                zone_jitter_xy=(
                    float(payload["zone_jitter_xy"])
                    if payload.get("zone_jitter_xy") is not None
                    else None
                ),
            ))
        except Exception as exc:
            return _err(exc)

    # --------------------------------------------------------------- 训练
    @app.post("/api/training/start")
    def training_start(request: Request, payload: dict = Body(...)):
        try:
            return _ok(L(request).training_start([int(v) for v in payload.get("demo_ids", [])],
                                                 payload.get("config")))
        except Exception as exc:
            return _err(exc)

    @app.get("/api/training/status")
    def training_status(request: Request):
        return L(request).training_status()

    @app.post("/api/training/stop")
    def training_stop(request: Request):
        try:
            return _ok(L(request).training_stop())
        except Exception as exc:
            return _err(exc)

    @app.post("/api/training/commit")
    def training_commit(request: Request):
        try:
            return _ok(L(request).training_commit())
        except Exception as exc:
            return _err(exc)

    @app.get("/api/training/runs")
    def training_runs(request: Request):
        return L(request).training_runs()

    # --------------------------------------------------------------- 模型
    @app.get("/api/models")
    def models(request: Request):
        return L(request).models()

    @app.post("/api/models/{model_id}/load")
    def model_load(request: Request, model_id: int):
        try:
            return _ok(L(request).model_load(model_id))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/models/{model_id}/infer")
    def model_infer(request: Request, model_id: int, payload: dict = Body(default={})):
        try:
            raw_hz = payload.get("hz")
            raw_reset = payload.get("reset_before")
            raw_seed = payload.get("seed")
            return _ok(L(request).model_infer(
                steps=int(payload.get("steps", 200)),
                hz=float(raw_hz) if raw_hz is not None else None,
                model_id=model_id,
                record=bool(payload.get("record", True)),
                reset_before=bool(raw_reset) if raw_reset is not None else None,
                seed=int(raw_seed) if raw_seed is not None else None,
            ))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/models/{model_id}/eval")
    def model_eval(request: Request, model_id: int, payload: dict = Body(default={})):
        try:
            return _ok(L(request).model_eval(
                model_id=model_id,
                episodes=int(payload.get("episodes", 10) or 10),
                eval_seed=int(payload.get("eval_seed", 1000) or 1000),
                randomize=bool(payload.get("randomize", True)),
                max_steps=int(payload.get("max_steps", 120) or 120),
                object_jitter_xy=(
                    float(payload["object_jitter_xy"])
                    if payload.get("object_jitter_xy") is not None
                    else None
                ),
                preset=payload.get("preset"),
            ))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/models/infer")
    def model_infer_current(request: Request, payload: dict = Body(default={})):
        try:
            raw_hz = payload.get("hz")
            raw_reset = payload.get("reset_before")
            raw_seed = payload.get("seed")
            return _ok(L(request).model_infer(
                steps=int(payload.get("steps", 200)),
                hz=float(raw_hz) if raw_hz is not None else None,
                record=bool(payload.get("record", True)),
                reset_before=bool(raw_reset) if raw_reset is not None else None,
                seed=int(raw_seed) if raw_seed is not None else None,
            ))
        except Exception as exc:
            return _err(exc)

    # --------------------------------------------------------------- 回放
    @app.get("/api/replays")
    def replays(request: Request):
        return L(request).replay_list()

    @app.get("/api/replays/{replay_id}/frames")
    def replay_frames(request: Request, replay_id: int, start: int = 0, count: int = 300):
        try:
            safe_start = max(0, int(start))
            safe_count = max(1, min(int(count), 5000))
            return _ok(L(request).replay_frames(replay_id, start=safe_start, count=safe_count))
        except Exception as exc:
            return _err(exc)

    # --------------------------------------------------------------- 节点
    @app.get("/api/flows")
    def flow_list(request: Request):
        return L(request).flow_list()

    @app.post("/api/flows")
    def flow_save(request: Request, payload: dict = Body(...)):
        try:
            return _ok(L(request).flow_save(str(payload.get("name", "未命名流程")),
                                            payload.get("graph") or {}))
        except Exception as exc:
            return _err(exc)

    @app.get("/api/flows/node_defs")
    def flow_node_defs():
        from ..flows.engine import NODE_DEFS
        return NODE_DEFS

    @app.get("/api/flows/status")
    def flow_status(request: Request):
        return L(request).flow_status()

    @app.get("/api/flows/{name}")
    def flow_get(request: Request, name: str):
        try:
            return L(request).flow_get(name)
        except Exception as exc:
            return _err(exc)

    @app.delete("/api/flows/{name}")
    def flow_delete(request: Request, name: str):
        try:
            return _ok(L(request).flow_delete(name))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/flows/run")
    def flow_run(request: Request, payload: dict = Body(default={})):
        try:
            return _ok(L(request).flow_run(graph=payload.get("graph"), name=payload.get("name")))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/flows/stop")
    def flow_stop(request: Request):
        try:
            return _ok(L(request).flow_stop())
        except Exception as exc:
            return _err(exc)

    @app.post("/api/flows/to_python")
    def flow_to_python(request: Request, payload: dict = Body(...)):
        try:
            return _ok(L(request).flow_to_python(payload.get("graph") or {}))
        except Exception as exc:
            return _err(exc)

    # ---------------------------------------------------------------- IDE
    @app.post("/api/ide/run")
    def ide_run(request: Request, payload: dict = Body(...)):
        try:
            lab_ = L(request)
            if lab_.script_runner is None:
                raise LabError("脚本执行器未初始化", code="not_ready")
            code = payload.get("code")
            if not code or not str(code).strip():
                raise LabError("脚本内容为空", code="bad_argument")
            url = f"http://{SETTINGS.host}:{SETTINGS.port}"
            return _ok(lab_.script_runner.run(str(code), server_url=url,
                                              timeout_s=payload.get("timeout_s")))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/ide/stop")
    def ide_stop(request: Request):
        try:
            lab_ = L(request)
            if lab_.script_runner is None:
                raise LabError("脚本执行器未初始化", code="not_ready")
            return _ok(lab_.script_runner.stop())
        except Exception as exc:
            return _err(exc)

    @app.get("/api/ide/status")
    def ide_status(request: Request):
        lab_ = L(request)
        return lab_.script_runner.status() if lab_.script_runner else {"state": "idle"}

    @app.get("/api/ide/example")
    def ide_example():
        return {"code": EXAMPLE_SCRIPT}

    # ------------------------------------------------------------ 科研数据
    @app.get("/api/experiments")
    def experiments(request: Request):
        return L(request).experiments()

    @app.post("/api/experiments")
    def experiment_create(request: Request, payload: dict = Body(...)):
        try:
            return _ok(L(request).create_experiment(str(payload.get("name", "未命名实验")),
                                                    str(payload.get("notes", "")),
                                                    payload.get("params")))
        except Exception as exc:
            return _err(exc)

    @app.get("/api/runs")
    def runs(request: Request):
        return L(request).runs()

    @app.get("/api/medals")
    def medals(request: Request):
        return L(request).medal_wall()

    # ------------------------------------------------------------ Benchmark
    @app.get("/api/benchmarks")
    def benchmarks(request: Request, task: str | None = None):
        lab_ = L(request)
        tasks = _benchmark_task_list()
        return {"tasks": tasks,
                "records": lab_.db.list_benchmarks(task=task, limit=200),
                "stats": {t["key"]: lab_.db.benchmark_success_rate(t["key"]) for t in tasks}}

    @app.post("/api/benchmarks/run")
    def benchmark_run(request: Request, payload: dict = Body(...)):
        try:
            from ..tasks.benchmark import run_benchmark
            task = str(payload.get("task", "single_grasp"))
            return _ok(run_benchmark(L(request), task))
        except Exception as exc:
            return _err(exc)

    # ------------------------------------------------------------ 强化学习
    @app.get("/api/rl/tasks")
    def rl_tasks(request: Request):
        return {"tasks": L(request).rl_tasks()}

    @app.post("/api/rl/start")
    def rl_start(request: Request, payload: dict = Body(...)):
        try:
            task = str(payload.get("task", "reach"))
            config = payload.get("config") or {}
            seed = int(payload.get("seed", 0) or 0)
            return _ok(L(request).rl_start(task, config, seed=seed))
        except Exception as exc:
            return _err(exc)

    @app.get("/api/rl/status")
    def rl_status(request: Request):
        return L(request).rl_status()

    @app.post("/api/rl/stop")
    def rl_stop(request: Request):
        return L(request).rl_stop()

    @app.post("/api/rl/commit")
    def rl_commit(request: Request):
        try:
            return _ok(L(request).rl_commit())
        except Exception as exc:
            return _err(exc)

    @app.post("/api/rl/infer")
    def rl_infer(request: Request, payload: dict = Body(...)):
        try:
            model_id = payload.get("model_id")
            episodes = int(payload.get("episodes", 10) or 10)
            raw_seed = payload.get("eval_seed")
            eval_seed = int(raw_seed) if raw_seed is not None else None
            raw_task = payload.get("task")
            task = str(raw_task) if raw_task else None
            return _ok(L(request).rl_infer(
                int(model_id) if model_id is not None else None,
                episodes,
                eval_seed=eval_seed,
                task=task,
            ))
        except Exception as exc:
            return _err(exc)

    @app.post("/api/rl/play")
    def rl_play(request: Request, payload: dict = Body(...)):
        try:
            model_id = payload.get("model_id")
            raw_steps = payload.get("steps")
            steps = int(raw_steps) if raw_steps is not None else None
            record = bool(payload.get("record", True))
            raw_seed = payload.get("seed")
            seed = int(raw_seed) if raw_seed is not None else None
            realtime = bool(payload.get("realtime", True))
            raw_task = payload.get("task")
            task = str(raw_task) if raw_task else None
            return _ok(L(request).rl_play(
                int(model_id) if model_id is not None else None,
                steps,
                record,
                seed=seed,
                realtime=realtime,
                task=task,
            ))
        except Exception as exc:
            return _err(exc)

    # ------------------------------------------------------------ 课程任务
    @app.get("/api/courses")
    def courses(request: Request):
        from ..tasks.curriculum import list_lessons
        return {"lessons": list_lessons(L(request))}

    @app.post("/api/courses/{lesson_id}/check")
    def course_check(request: Request, lesson_id: str):
        try:
            from ..tasks.curriculum import check_lesson
            return _ok(check_lesson(L(request), lesson_id))
        except Exception as exc:
            return _err(exc)

    # -------------------------------------------------------------- 设置
    @app.get("/api/settings")
    def get_settings():
        return {
            "low_end_mode": SETTINGS.low_end_mode,
            "vision_width": SETTINGS.default_vision_width,
            "vision_height": SETTINGS.default_vision_height,
            "control_hz": SETTINGS.sim_control_hz,
            "state_hz": SETTINGS.state_hz,
            "protocol_version": SETTINGS.protocol_version,
            "colors": list(COLOR_RGB.keys()),
        }

    @app.post("/api/settings")
    def set_settings(request: Request, payload: dict = Body(...)):
        """切换低配置模式：真实调整状态推送频率与默认视觉分辨率（不是只改标志位）。"""
        try:
            lab_ = L(request)
            if "low_end_mode" in payload:
                low = bool(payload["low_end_mode"])
                SETTINGS.apply_low_end_mode(low)
                lab_.engine.state_hz = SETTINGS.state_hz
                lab_.low_end_mode = low
                lab_.engine.log("info", "settings",
                                f"低配置模式{'开启' if low else '关闭'}：状态 {SETTINGS.state_hz:.0f} Hz、"
                                f"视觉默认 {SETTINGS.default_vision_width}×{SETTINGS.default_vision_height}")
            if "state_hz" in payload:
                hz = float(payload["state_hz"])
                if not 1.0 <= hz <= 60.0:
                    raise LabError("state_hz 必须在 1–60 之间", code="bad_argument")
                SETTINGS.state_hz = hz
                lab_.engine.state_hz = hz
            res = {
                "low_end_mode": SETTINGS.low_end_mode,
                "state_hz": SETTINGS.state_hz,
                "vision_width": SETTINGS.default_vision_width,
                "vision_height": SETTINGS.default_vision_height,
            }
            hub.broadcast({"type": "settings", "v": "2.0", "data": res})
            return res
        except Exception as exc:
            return _err(exc)

    # ---------------------------------------------------------- WebSocket
    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        hub.clients.add(ws)
        lab_: Laboratory = ws.app.state.lab
        # 状态广播（hub 的 _drain 任务）与命令响应（本协程）会并发写同一个 socket；
        # 两处共用一把锁，避免 WebSocket 帧交错导致客户端异常断线（拖滑块时高频命令会触发）。
        send_lock = asyncio.Lock()
        setattr(ws, "_eai_send_lock", send_lock)

        async def send(payload: Any) -> None:
            text = payload if isinstance(payload, str) else json.dumps(
                payload, ensure_ascii=False, default=str)
            async with send_lock:
                await ws.send_text(text)
        try:
            await send({
                "type": "hello",
                "v": SETTINGS.protocol_version,
                "protocol_v2": True,
                "scene_revision": lab_.engine.scene_revision,
                "server": SETTINGS.server_version,
                "robot": lab_.robot_model(),
                "settings": {
                    "control_hz": SETTINGS.sim_control_hz,
                    "state_hz": SETTINGS.state_hz,
                    "low_end_mode": SETTINGS.low_end_mode,
                },
            })
            await send({"type": "state", "v": SETTINGS.protocol_version, "data": lab_.state()})
            while True:
                # 兼容文本帧与二进制帧：客户端曾用 put_packet 发二进制，
                # 用 receive_text() 会抛 KeyError('text') 并断开连接。
                message = await ws.receive()
                if message.get("type") == "websocket.disconnect":
                    raise WebSocketDisconnect(message.get("code", 1000))
                raw = message.get("text")
                if raw is None:
                    raw_bytes = message.get("bytes")
                    raw = raw_bytes.decode("utf-8", "replace") if raw_bytes else ""
                if not raw:
                    continue
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    await send({"type": "error", "error": "invalid json"})
                    continue
                if not isinstance(msg, dict):
                    # 合法 JSON 但不是对象（如 [1,2,3]、"x"、123）不能让整条连接崩掉
                    await send({"type": "error", "error": "消息必须是 JSON 对象"})
                    continue
                mtype = msg.get("type")
                if mtype == "ping":
                    await send({"type": "pong", "ts": time.time(), "id": msg.get("id")})
                elif mtype == "cmd":
                    raw_args = msg.get("args")
                    cmd_args = {} if raw_args is None else raw_args
                    if not isinstance(cmd_args, dict):
                        await send({"type": "response", "id": msg.get("id"),
                                    "ok": False,
                                    "error": {"code": "bad_request", "message": "命令参数 args 必须是对象"}})
                        continue
                    try:
                        result, error = await asyncio.to_thread(
                            _dispatch, lab_, msg.get("cmd"), cmd_args)
                    except Exception as exc:  # noqa: BLE001
                        result, error = None, {"code": "internal_error",
                                               "message": f"{type(exc).__name__}: {exc}"}
                    if error is not None:
                        await send({"type": "response", "id": msg.get("id"),
                                    "ok": False, "error": error})
                    else:
                        await send({"type": "response", "id": msg.get("id"),
                                    "ok": True, "result": result})
                elif mtype == "subscribe":
                    raw_dbg = msg.get("debug")
                    dbg_cfg = raw_dbg if isinstance(raw_dbg, dict) else {}
                    sub = {
                        "dynamic_bodies_only": bool(msg.get("dynamic_bodies_only", False)),
                        "debug": {
                            "contacts": bool(dbg_cfg.get("contacts", False)),
                            "frames": bool(dbg_cfg.get("frames", False)),
                            "trajectory": bool(dbg_cfg.get("trajectory", False)),
                        },
                    }
                    setattr(ws, "_eai_sub", sub)
                    lab_.engine.set_debug_contacts_enabled(hub.any_debug_contacts_subscribed())
                    await send({"type": "subscribe_ack", "ok": True, "subscription": sub})
                elif mtype == "hello":
                    await send({"type": "hello_ack", "v": SETTINGS.protocol_version})
                else:
                    await send({"type": "error", "error": f"未知消息类型 {mtype}"})
        except WebSocketDisconnect:
            pass
        except Exception as exc:  # noqa: BLE001
            logger.warning("WebSocket 连接结束：%s: %s", type(exc).__name__, exc)
        finally:
            hub.clients.discard(ws)
            lab_.engine.set_debug_contacts_enabled(hub.any_debug_contacts_subscribed())

    return app


# ------------------------------------------------------------------ 命令分发
def _dispatch(lab: Laboratory, cmd: str | None, args: dict[str, Any]) -> tuple[Any, dict | None]:
    """WebSocket 上的通用命令（与 REST 等价，便于前端统一调用）。"""
    try:
        if not cmd:
            return None, {"code": "bad_command", "message": "缺少 cmd"}
        if cmd == "state":
            return lab.state(), None
        if cmd == "robot.move_j":
            return lab.move_j(args.get("q"), speed=float(args.get("speed", 1.0))), None
        if cmd == "robot.move_l":
            return lab.move_l(args.get("position"), euler=args.get("euler"),
                              quat=args.get("quat"), speed=float(args.get("speed", 0.1))), None
        if cmd == "robot.gripper":
            action = args.get("action")
            if action == "open":
                return lab.gripper_open(), None
            if action == "close":
                return lab.gripper_close(), None
            return lab.gripper(float(args.get("opening_m", 0.03))), None
        if cmd == "robot.stop":
            return lab.stop(), None
        if cmd == "robot.home":
            return lab.home(), None
        if cmd == "sim.pause":
            return lab.pause(bool(args.get("paused", True))), None
        if cmd == "sim.reset":
            return lab.reset(), None
        if cmd == "sim.step":
            return lab.step(int(args.get("n", 1))), None
        if cmd == "vision.detect":
            return {"detections": lab.detect(color=args.get("color"), shape=args.get("shape"),
                                             camera=args.get("camera", "top_cam"))}, None
        if cmd == "demo.start":
            return lab.demo_start(task=str(args.get("task", "free")), meta=args.get("meta")), None
        if cmd == "demo.stop":
            return lab.demo_stop(bool(args.get("success", False))), None
        if cmd == "flow.run":
            return lab.flow_run(graph=args.get("graph"), name=args.get("name")), None
        if cmd == "flow.stop":
            return lab.flow_stop(), None
        return None, {"code": "unknown_command", "message": f"未知命令 {cmd}"}
    except LabError as exc:
        return None, {"code": exc.code, "message": str(exc), "detail": exc.detail}
    except Exception as exc:  # pragma: no cover
        return None, {"code": "internal_error", "message": f"{type(exc).__name__}: {exc}"}


def _benchmark_task_list() -> list[dict[str, Any]]:
    from ..tasks.benchmark import TASKS
    return [{"key": k, "name": v["name"], "description": v["description"]} for k, v in TASKS.items()]


EXAMPLE_SCRIPT = '''# 具身智能实验室 · Python 实验脚本
# 运行方式：点击「运行」，脚本会在独立进程中执行，并真实驱动 MuJoCo 机械臂。
from robotics_api import robot

print("当前关节角:", [round(v, 3) for v in robot.positions()])

# 1) 关节空间运动到预备位姿
robot.move_j([0, 0.9, 2.0, 0, 0.24, 0], speed=1.0)

# 2) 用真实 RGB-D 图像识别红色立方体
dets = robot.detect(color="red", shape="cube")
print("识别结果:", [(d["color"], d["shape"], [round(v, 3) for v in d["pos_world"]]) for d in dets])

if dets:
    target = dets[0]["pos_world"]
    print("目标三维位置:", [round(v, 3) for v in target])

    # 3) 视觉引导抓取（识别 -> IK -> 接近 -> 夹取 -> 抬升）
    result = robot.vision_pick(color="red", shape="cube")
    print("抓取校验:", result["grasp_check"])

# 4) 末端直线运动
robot.move_l(position=[0.30, -0.18, 0.18], speed=0.1)
robot.gripper.open()
print("完成")
'''
