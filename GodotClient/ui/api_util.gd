extends RefCounted
## HTTP 与格式化工具（给各标签页复用）。
##
## 为什么需要它：Api（autoload）的 get_json 只接受 JSON 对象，而
## /api/demos、/api/models、/api/replays、/api/flows、/api/experiments、
## /api/runs、/api/training/runs 这些接口直接返回 JSON 数组；
## 另外 Api 没有 DELETE，也不能自定义超时（长任务如 Benchmark 会超过 60 s）。
## 这里复用 Api 的 host/port 与后端 {"ok":false,"error":{"message":...}} 约定，
## 只补齐上面三种情况；能用 Api 的地方各标签页仍然直接用它。

const DEFAULT_TIMEOUT := 60.0
const LONG_TIMEOUT := 900.0


static func _failure(message: String, code: String) -> Dictionary:
	return {"ok": false, "data": null, "error": {"message": message, "code": code}}


## 发送任意方法（GET/POST/PUT/DELETE）的 JSON 请求。
## 返回 {"ok": bool, "data": Variant, "error": {"message", "code"}}。
static func request(method: String, path: String, body = null,
		timeout_s: float = DEFAULT_TIMEOUT) -> Dictionary:
	# HTTPRequest 挂在 Api（autoload）下：主界面 _ready 期间场景树根节点仍在
	# 初始化子节点，向根节点 add_child 会失败，而 Api 此时已经就绪。
	if not Api.is_inside_tree():
		return _failure("后端客户端 Api 尚未就绪，无法发送 HTTP 请求", "not_ready")
	var http := HTTPRequest.new()
	http.timeout = timeout_s
	Api.add_child(http)
	var headers := PackedStringArray([
		"Content-Type: application/json", "Accept: application/json"])
	var payload := "" if body == null else JSON.stringify(body)
	var verb := HTTPClient.METHOD_GET
	match method.to_upper():
		"POST":
			verb = HTTPClient.METHOD_POST
		"PUT":
			verb = HTTPClient.METHOD_PUT
		"DELETE":
			verb = HTTPClient.METHOD_DELETE
	var err := http.request(Api.base_url + path, headers, verb, payload)
	if err != OK:
		http.queue_free()
		return _failure("HTTP 请求无法发送：%s（错误码 %d）" % [path, err], "http_error")
	var result: Array = await http.request_completed
	http.queue_free()
	var result_code := int(result[0])
	var http_code := int(result[1])
	var raw: PackedByteArray = result[3]
	var text := raw.get_string_from_utf8()
	if result_code != HTTPRequest.RESULT_SUCCESS:
		return _failure("无法连接后端 %s（请求 %s 失败，错误码 %d）；请确认后端已启动" %
			[Api.base_url, path, result_code], "connection_failed")
	# 用 JSON 实例解析：JSON.parse_string 会把解析失败直接打到控制台，
	# 而 500 时后端返回的是纯文本（例如 "Internal Server Error"）。
	var parsed = null
	if text.strip_edges() != "":
		var json := JSON.new()
		if json.parse(text) == OK:
			parsed = json.data
	if typeof(parsed) != TYPE_DICTIONARY and typeof(parsed) != TYPE_ARRAY:
		return _failure("后端返回无法解析的数据（HTTP %d）：%s" %
			[http_code, text.substr(0, 200)], "bad_response")
	if typeof(parsed) == TYPE_DICTIONARY:
		var dict: Dictionary = parsed
		var e = dict.get("error", null)
		if e is Dictionary:
			var emsg := str((e as Dictionary).get("message", ""))
			if emsg != "":
				return {"ok": false, "data": dict, "error": {
					"message": emsg, "code": str((e as Dictionary).get("code", ""))}}
		if dict.has("ok") and not bool(dict["ok"]):
			return _failure(str(dict.get("message", "后端返回失败（HTTP %d）" % http_code)),
				"bad_request")
	if http_code < 200 or http_code >= 300:
		return _failure("请求 %s 返回 HTTP %d" % [path, http_code], "http_error")
	return {"ok": true, "data": parsed, "error": {}}


static func get_dict(path: String, timeout_s: float = DEFAULT_TIMEOUT) -> Dictionary:
	return await request("GET", path, null, timeout_s)


## 用于直接返回 JSON 数组的接口，返回 {"ok","error","items":Array}。
static func fetch_array(path: String, timeout_s: float = DEFAULT_TIMEOUT) -> Dictionary:
	var r := await request("GET", path, null, timeout_s)
	if not bool(r.get("ok", false)):
		return {"ok": false, "error": r.get("error", {}), "items": []}
	var data = r.get("data", null)
	if typeof(data) == TYPE_ARRAY:
		return {"ok": true, "error": {}, "items": data}
	if typeof(data) == TYPE_DICTIONARY:
		var dict: Dictionary = data
		var res = dict.get("result", null)
		if typeof(res) == TYPE_ARRAY:
			return {"ok": true, "error": {}, "items": res}
	return {"ok": false, "items": [],
		"error": {"message": "后端返回的列表格式不正确", "code": "bad_response"}}


## 用于 {"ok":true,"result":{...}} 包裹的接口，返回 {"ok","error","data":Dictionary}。
static func fetch_dict(path: String, timeout_s: float = DEFAULT_TIMEOUT) -> Dictionary:
	var r := await request("GET", path, null, timeout_s)
	if not bool(r.get("ok", false)):
		return {"ok": false, "error": r.get("error", {}), "data": {}}
	var data = r.get("data", null)
	if typeof(data) != TYPE_DICTIONARY:
		return {"ok": false, "data": {},
			"error": {"message": "后端返回的数据格式不正确", "code": "bad_response"}}
	var dict: Dictionary = data
	if bool(dict.get("ok", false)) and typeof(dict.get("result", null)) == TYPE_DICTIONARY:
		return {"ok": true, "error": {}, "data": dict["result"]}
	return {"ok": true, "error": {}, "data": dict}


static func post(path: String, body: Dictionary,
		timeout_s: float = DEFAULT_TIMEOUT) -> Dictionary:
	return await request("POST", path, body, timeout_s)


## 取出 {"ok":true,"result":{...}} 里的 result。
static func result_of(r: Dictionary) -> Dictionary:
	if not bool(r.get("ok", false)):
		return {}
	var data = r.get("data", {})
	if typeof(data) != TYPE_DICTIONARY:
		return {}
	var dict: Dictionary = data
	var res = dict.get("result", null)
	if typeof(res) == TYPE_DICTIONARY:
		return res
	return dict


## 解析 Api.get_json / Api.post_json 直接返回的原始响应里的错误；成功返回空串。
static func api_error(r: Dictionary) -> String:
	var e = r.get("error", null)
	if e is Dictionary:
		var msg := str((e as Dictionary).get("message", ""))
		if msg != "":
			return msg
	if r.has("ok") and not bool(r.get("ok", true)) and not r.has("error"):
		return "后端返回失败（未提供错误说明）"
	return ""


## 解析 LineEdit 中的有限数字；空串/非数字/NaN/Inf 返回 NAN，调用方需显式校验。
static func parse_float(edit: LineEdit) -> float:
	if edit == null:
		return NAN
	var text := edit.text.strip_edges()
	if not text.is_valid_float():
		return NAN
	var value := text.to_float()
	return value if is_finite(value) else NAN


static func error_text(r: Dictionary) -> String:
	var e = r.get("error", {})
	if e is Dictionary:
		var msg := str((e as Dictionary).get("message", ""))
		if msg != "":
			return msg
	return "未知错误（后端未返回说明）"


# ------------------------------------------------------------------ 格式化
## 把 Unix 秒数格式成本地时间字符串。
static func fmt_time(unix_s: float) -> String:
	if unix_s <= 0.0:
		return "—"
	var bias := 0
	var zone = Time.get_time_zone_from_system()
	if zone is Dictionary:
		bias = int((zone as Dictionary).get("bias", 0))
	var d := Time.get_datetime_dict_from_unix_time(int(unix_s) + bias * 60)
	return "%04d-%02d-%02d %02d:%02d:%02d" % [
		int(d.get("year", 0)), int(d.get("month", 0)), int(d.get("day", 0)),
		int(d.get("hour", 0)), int(d.get("minute", 0)), int(d.get("second", 0))]


static func fmt_duration(sec: float) -> String:
	if sec < 0.0:
		return "—"
	if sec < 60.0:
		return "%.2f 秒" % sec
	var m := int(sec) / 60
	var s := int(sec) % 60
	return "%d 分 %02d 秒" % [m, s]


static func fmt_mm(meters: float, digits: int = 1) -> String:
	return "%s mm" % String.num(meters * 1000.0, digits)


## 后端 JSON 里的整数会被解析成 float（1 → 1.0），显示编号时去掉小数部分。
static func fmt_id(v) -> String:
	if v == null:
		return "—"
	match typeof(v):
		TYPE_FLOAT:
			return str(int(round(float(v))))
		TYPE_INT:
			return str(int(v))
	return str(v)


static func fmt_num(v, digits: int = 4) -> String:
	if v == null:
		return "—"
	match typeof(v):
		TYPE_FLOAT:
			return String.num(float(v), digits)
		TYPE_INT:
			return str(int(v))
		TYPE_BOOL:
			return "是" if bool(v) else "否"
		TYPE_ARRAY:
			var parts := PackedStringArray()
			for item in (v as Array):
				parts.append(fmt_num(item, digits))
			return "[%s]" % ", ".join(parts)
		TYPE_DICTIONARY:
			return JSON.stringify(v)
	return str(v)


## 后端返回 "#4a90d9" 形式的颜色。
static func hex_color(text: String, fallback: Color = Color(0.31, 0.60, 0.88)) -> Color:
	var t := text.strip_edges()
	if t.begins_with("#") and (t.length() == 7 or t.length() == 9):
		return Color.html(t)
	return fallback
