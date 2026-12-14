extends Node
## WebSocket + HTTP 客户端（Autoload 名：Api）。
##
## - WebSocket 连接本机后端 /ws，接收状态/日志/勋章/节点/IDE 输出；
## - HTTP 请求用于配置、查询与单次命令；
## - 断线后自动重连，并把连接状态通过信号通知界面。
## 所有数据都来自后端真实仿真，界面不自行编造。

signal connection_changed(connected: bool)
signal state_received(state: Dictionary)
signal log_received(entry: Dictionary)
signal medal_received(entry: Dictionary)
signal flow_event_received(entry: Dictionary)
signal ide_output_received(entry: Dictionary)
signal hello_received(payload: Dictionary)
signal scene_model_received(model: Dictionary, revision: int)
signal debug_received(payload: Dictionary)
signal settings_received(settings: Dictionary)
signal subscribe_acked(subscription: Dictionary)
signal request_finished(path: String, ok: bool, data: Dictionary)

const DEFAULT_HOST := "127.0.0.1"
const DEFAULT_PORT := 8765
const RECONNECT_DELAY := 2.0
const PROTOCOL_VERSION := "1.0"

var host: String = DEFAULT_HOST
var port: int = DEFAULT_PORT
var base_url: String:
	get:
		return "http://%s:%d" % [host, port]
var ws_url: String:
	get:
		return "ws://%s:%d/ws" % [host, port]

var connected: bool = false
var protocol_version: String = ""
var protocol_v2: bool = false
var server_version: String = ""
var last_error: String = ""
var state_count: int = 0
var last_state_time: float = 0.0
var dynamic_bodies_only: bool = true
var debug_subscription: Dictionary = {
	"contacts": false,
	"frames": false,
	"trajectory": true,
}

var _ws: WebSocketPeer = null
var _reconnect_wait: float = 0.0
var _hello_payload: Dictionary = {}
var _cmd_id: int = 0
var _pending_cmds: Dictionary = {}
var _pending_since: Dictionary = {}
var _http_inflight: int = 0

const CMD_TIMEOUT_S := 15.0

func _ready() -> void:
	process_priority = -100
	var env_host := OS.get_environment("EAI_HOST").strip_edges()
	if env_host != "":
		host = env_host
	var env_port := OS.get_environment("EAI_PORT").strip_edges()
	if env_port != "" and env_port.is_valid_int():
		var p := env_port.to_int()
		if p > 0 and p <= 65535:
			port = p
	_connect_ws()

func _process(delta: float) -> void:
	# 命令响应超时兜底：后端重启/丢帧时不至于让界面永远“等待中”
	if not _pending_since.is_empty():
		var now := Time.get_ticks_msec() / 1000.0
		for rid in _pending_since.keys():
			if now - float(_pending_since[rid]) > CMD_TIMEOUT_S:
				_pending_since.erase(rid)
				var cb: Callable = _pending_cmds.get(rid, Callable())
				_pending_cmds.erase(rid)
				if cb.is_valid():
					cb.call({"ok": false, "error": {
						"message": "命令超时：后端无响应，请检查后端进程", "code": "cmd_timeout"}})
	if _ws != null:
		_ws.poll()
		var st := _ws.get_ready_state()
		if st == WebSocketPeer.STATE_OPEN:
			while _ws.get_available_packet_count() > 0:
				var pkt := _ws.get_packet()
				_handle_packet(pkt.get_string_from_utf8())
		elif st == WebSocketPeer.STATE_CLOSED:
			if OS.get_environment("EAI_DRAG_TEST") != "":
				print("WS CLOSED code=", _ws.get_close_code(),
					" reason=", _ws.get_close_reason())
			_ws = null
			_set_connected(false)
			_fail_pending("后端连接已断开，命令未执行")
			if last_error == "":
				last_error = "后端连接已断开"
		if _ws != null and st != WebSocketPeer.STATE_OPEN and st != WebSocketPeer.STATE_CONNECTING:
			_ws = null
			_set_connected(false)
			_fail_pending("后端连接已断开，命令未执行")
	if not connected:
		_reconnect_wait -= delta
		if _reconnect_wait <= 0.0:
			_reconnect_wait = RECONNECT_DELAY
			_connect_ws()

func _fail_pending(message: String) -> void:
	for rid in _pending_cmds.keys():
		var cb: Callable = _pending_cmds[rid]
		if cb.is_valid():
			cb.call({"ok": false, "error": {"message": message, "code": "disconnected"}})
	_pending_cmds.clear()
	_pending_since.clear()

func _connect_ws() -> void:
	if _ws != null:
		return
	_ws = WebSocketPeer.new()
	_ws.inbound_buffer_size = 4 * 1024 * 1024
	var err := _ws.connect_to_url(ws_url)
	if err != OK:
		last_error = "无法连接后端 %s（错误码 %d）" % [ws_url, err]
		_ws = null
		_reconnect_wait = RECONNECT_DELAY

func _set_connected(value: bool) -> void:
	if connected == value:
		return
	connected = value
	connection_changed.emit(connected)

func _handle_packet(text: String) -> void:
	var data = JSON.parse_string(text)
	if typeof(data) != TYPE_DICTIONARY:
		push_warning("收到无法解析的 WebSocket 消息")
		return
	var mtype: String = str(data.get("type", ""))
	match mtype:
		"hello":
			protocol_version = str(data.get("v", ""))
			protocol_v2 = bool(data.get("protocol_v2", false))
			server_version = str(data.get("server", ""))
			_hello_payload = data
			last_error = ""
			_set_connected(true)
			hello_received.emit(data)
			if protocol_v2:
				send_subscribe()
		"scene_model":
			var mdata = data.get("data", {})
			if typeof(mdata) == TYPE_DICTIONARY:
				var rev := int(data.get("revision", (mdata as Dictionary).get("scene_revision", 0)))
				scene_model_received.emit(mdata, rev)
		"debug":
			var ddata = data.get("data", {})
			if typeof(ddata) == TYPE_DICTIONARY:
				debug_received.emit(ddata)
		"settings":
			var sdata = data.get("data", {})
			if typeof(sdata) == TYPE_DICTIONARY:
				settings_received.emit(sdata)
		"subscribe_ack":
			var sub = data.get("subscription", {})
			if typeof(sub) == TYPE_DICTIONARY:
				subscribe_acked.emit(sub)
		"state":
			state_count += 1
			last_state_time = Time.get_ticks_msec() / 1000.0
			_set_connected(true)
			var payload = data.get("data", {})
			if typeof(payload) == TYPE_DICTIONARY:
				state_received.emit(payload)
		"log":
			if typeof(data.get("data")) == TYPE_DICTIONARY:
				log_received.emit(data.get("data", {}))
		"medal":
			if typeof(data.get("data")) == TYPE_DICTIONARY:
				medal_received.emit(data.get("data", {}))
		"flow":
			if typeof(data.get("data")) == TYPE_DICTIONARY:
				flow_event_received.emit(data.get("data", {}))
		"ide_output":
			if typeof(data.get("data")) == TYPE_DICTIONARY:
				ide_output_received.emit(data.get("data", {}))
		"response":
			var rid: String = str(data.get("id", ""))
			if _pending_cmds.has(rid):
				var cb: Callable = _pending_cmds[rid]
				_pending_cmds.erase(rid)
				_pending_since.erase(rid)
				if cb.is_valid():
					cb.call(data)
		"pong":
			pass
		"error":
			last_error = str(data.get("error", "未知错误"))
		_:
			pass

## 通过 WebSocket 发送命令；回调收到完整 response 字典。
func cmd(name: String, args: Dictionary, callback: Callable = Callable()) -> void:
	if _ws == null or _ws.get_ready_state() != WebSocketPeer.STATE_OPEN:
		last_error = "后端未连接，无法执行命令"
		if callback.is_valid():
			callback.call({"ok": false, "error": {"message": last_error}})
		return
	_cmd_id += 1
	var rid := "c%d" % _cmd_id
	var payload := {"type": "cmd", "id": rid, "cmd": name, "args": args}
	# 必须用文本帧：后端 WebSocket 按文本 JSON 解析（二进制帧会被判为协议错误）。
	var send_err := _ws.send_text(JSON.stringify(payload))
	if send_err != OK:
		last_error = "命令发送失败（错误码 %d）" % send_err
		if callback.is_valid():
			callback.call({"ok": false, "error": {"message": last_error}})
		return
	if callback.is_valid():
		_pending_cmds[rid] = callback
		_pending_since[rid] = Time.get_ticks_msec() / 1000.0

## GET 请求，返回解析后的字典；失败返回 {"ok": false, "error": {...}}。
func get_json(path: String) -> Dictionary:
	return await _request("GET", path, {})

## POST 请求（JSON body）。
func post_json(path: String, body: Dictionary) -> Dictionary:
	return await _request("POST", path, body)

func _request(method: String, path: String, body: Dictionary) -> Dictionary:
	var http := HTTPRequest.new()
	http.timeout = 60.0
	add_child(http)
	_http_inflight += 1
	var headers := PackedStringArray(["Content-Type: application/json", "Accept: application/json"])
	var payload := "" if method == "GET" else JSON.stringify(body)
	var err := http.request(base_url + path, headers, HTTPClient.METHOD_GET if method == "GET" else HTTPClient.METHOD_POST, payload)
	if err != OK:
		http.queue_free()
		_http_inflight -= 1
		var msg := "HTTP 请求失败：%s（错误码 %d）" % [path, err]
		last_error = msg
		return {"ok": false, "error": {"message": msg, "code": "http_error"}}
	var result: Array = await http.request_completed
	http.queue_free()
	_http_inflight -= 1
	var req_result: int = int(result[0])
	if req_result != HTTPRequest.RESULT_SUCCESS:
		var net_msg := "请求未完成：%s（状态 %d）" % [path, req_result]
		last_error = net_msg
		var net_err := {"ok": false, "error": {"message": net_msg, "code": "network_error"}}
		request_finished.emit(path, false, net_err)
		return net_err
	var res_code: int = int(result[1])
	var raw: PackedByteArray = result[3]
	var text := raw.get_string_from_utf8()
	var parsed = JSON.parse_string(text)
	if typeof(parsed) != TYPE_DICTIONARY:
		var msg2 := "后端返回非 JSON（HTTP %d）：%s" % [res_code, text.substr(0, 200)]
		last_error = msg2
		request_finished.emit(path, false, {"ok": false})
		return {"ok": false, "error": {"message": msg2, "code": "bad_response"}}
	var ok := res_code >= 200 and res_code < 300
	if not ok:
		var err_val = parsed.get("error")
		if typeof(err_val) == TYPE_DICTIONARY:
			last_error = str((err_val as Dictionary).get("message", "HTTP %d" % res_code))
		elif err_val != null and str(err_val) != "":
			last_error = str(err_val)
		else:
			last_error = "HTTP %d" % res_code
	request_finished.emit(path, ok, parsed)
	return parsed

func ping() -> void:
	if _ws != null and _ws.get_ready_state() == WebSocketPeer.STATE_OPEN:
		_ws.send_text(JSON.stringify({"type": "ping", "id": 0}))

## 向后端 v2 WebSocket 下发订阅选项（dynamic_bodies_only 与按需物理调试流）。
func send_subscribe(debug_cfg: Dictionary = {}, dyn_only = null) -> void:
	if not debug_cfg.is_empty():
		for k in debug_cfg.keys():
			debug_subscription[k] = bool(debug_cfg[k])
	if dyn_only != null:
		dynamic_bodies_only = bool(dyn_only)
	if _ws == null or _ws.get_ready_state() != WebSocketPeer.STATE_OPEN:
		return
	var payload := {
		"type": "subscribe",
		"dynamic_bodies_only": dynamic_bodies_only,
		"debug": debug_subscription.duplicate(),
	}
	_ws.send_text(JSON.stringify(payload))

func reconnect_now() -> void:
	last_error = ""
	_reconnect_wait = 0.0
	if _ws != null:
		_ws.close()
		_ws = null
	_connect_ws()
