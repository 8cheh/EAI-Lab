extends PanelContainer
## 3D 视口内 PiP MuJoCo 真实离屏相机画中画预览（PipVisionOverlay）。
##
## 仅在用户主动开启时，以 ~10 Hz 轮询后端轻量 JPEG 端点 /api/vision/stream，
## 直观对照「Godot 渲染视图 vs MuJoCo 传感器真实成像（RGB / 深度）」。

const UiKit = preload("res://ui/ui_kit.gd")

const POLL_INTERVAL_S := 0.10

var _cam_opt: OptionButton = null
var _chan_btn: Button = null
var _img_rect: TextureRect = null
var _meta_label: Label = null
var _http: HTTPRequest = null
var _tex: ImageTexture = null
var _active: bool = false
var _channel: String = "rgb"
var _camera_name: String = "wrist_cam"
var _inflight: bool = false
var _timer: float = 0.0


func _ready() -> void:
	custom_minimum_size = Vector2(256, 218)
	var sb := UiKit.flat(Color(0.05, 0.07, 0.10, 0.90), UiKit.BORDER_STRONG, 8, 1, Vector4(6, 5, 6, 6))
	sb.shadow_color = Color(0, 0, 0, 0.45)
	sb.shadow_size = 8
	add_theme_stylebox_override("panel", sb)

	var vbox := VBoxContainer.new()
	vbox.add_theme_constant_override("separation", 4)
	add_child(vbox)

	var bar := HBoxContainer.new()
	bar.add_theme_constant_override("separation", 4)
	vbox.add_child(bar)

	var title := UiKit.bold("MuJoCo 相机", 11, UiKit.ACCENT_GREEN)
	title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	bar.add_child(title)

	_cam_opt = OptionButton.new()
	_cam_opt.custom_minimum_size = Vector2(90, 22)
	_cam_opt.add_theme_font_size_override("font_size", 11)
	_cam_opt.item_selected.connect(func(idx: int):
		_camera_name = _cam_opt.get_item_text(idx))
	bar.add_child(_cam_opt)

	_chan_btn = UiKit.button("RGB", _toggle_channel)
	_chan_btn.custom_minimum_size = Vector2(44, 22)
	_chan_btn.add_theme_font_size_override("font_size", 11)
	bar.add_child(_chan_btn)

	_img_rect = TextureRect.new()
	_img_rect.custom_minimum_size = Vector2(240, 168)
	_img_rect.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	_img_rect.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	vbox.add_child(_img_rect)

	_meta_label = UiKit.mono("等待 MuJoCo 离屏流…", 10, UiKit.TEXT_DIM)
	vbox.add_child(_meta_label)

	_http = HTTPRequest.new()
	_http.timeout = 4.0
	_http.request_completed.connect(_on_frame)
	add_child(_http)

	set_cameras(["wrist_cam", "top_cam", "side_cam"])
	visible = false


func set_cameras(names: Array) -> void:
	if _cam_opt == null:
		return
	var prev := _camera_name
	_cam_opt.clear()
	var list: Array = names if not names.is_empty() else ["wrist_cam", "top_cam", "side_cam"]
	var sel_idx := 0
	for i in list.size():
		var cname := str(list[i])
		_cam_opt.add_item(cname)
		if cname == prev:
			sel_idx = i
	_cam_opt.selected = sel_idx
	_camera_name = _cam_opt.get_item_text(sel_idx)


func set_active(on: bool) -> void:
	_active = on
	visible = on
	if not on:
		_timer = 0.0


func _toggle_channel() -> void:
	_channel = "depth" if _channel == "rgb" else "rgb"
	if _chan_btn != null:
		_chan_btn.text = "RGB" if _channel == "rgb" else "深度"


func _process(delta: float) -> void:
	if not _active or not visible or not Api.connected or _inflight:
		return
	_timer += delta
	if _timer < POLL_INTERVAL_S:
		return
	_timer = 0.0
	_request_frame()


func _request_frame() -> void:
	if _http == null or _inflight:
		return
	_inflight = true
	var url := "%s/api/vision/stream?camera=%s&width=240&height=180&channel=%s&quality=78" % [
		Api.base_url, _camera_name.uri_encode(), _channel]
	var err := _http.request(url, PackedStringArray(), HTTPClient.METHOD_GET)
	if err != OK:
		_inflight = false


func _on_frame(
	result: int,
	code: int,
	_headers: PackedStringArray,
	body: PackedByteArray
) -> void:
	_inflight = false
	if not _active or result != HTTPRequest.RESULT_SUCCESS or code != 200 or body.is_empty():
		return
	var img := Image.new()
	if img.load_jpg_from_buffer(body) != OK:
		return
	if _tex == null or _tex.get_width() != img.get_width() or _tex.get_height() != img.get_height():
		_tex = ImageTexture.create_from_image(img)
		_img_rect.texture = _tex
	else:
		_tex.update(img)
	_meta_label.text = "%s · %s · %dx%d · %.1f KB" % [
		_camera_name, _channel.to_upper(), img.get_width(), img.get_height(),
		float(body.size()) / 1024.0]
