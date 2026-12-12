extends Control
## 训练损失折线图：只画后端 /api/training/status 返回的真实 curve 数据点。
## 每个点是一轮训练结束后的 train_loss / val_loss，不做任何平滑或插值。
##
## 视觉精修（不改数据逻辑）：
##  · 图表整体改为圆角卡片 + 细描边，网格线更克制，刻度用等宽数字
##  · 折线下方加极淡的面积填充，末点带光环，便于读出趋势
##  · 空状态：居中图标（几何绘制，不依赖字体）+ 标题 + 说明 + 下一步建议

const UiKit = preload("res://ui/ui_kit.gd")

var points: Array = []                 # [{epoch, train_loss, val_loss}] 或自定义 keys
var log_scale := true                  # 纵轴默认对数（loss 常跨数量级）
var empty_text := "暂无训练数据：开始训练后，每一轮的真实损失会画在这里"
# 可自定义两条曲线（强化学习页用 mean_return / success_rate）
var series_a_key := "train_loss"
var series_b_key := "val_loss"
var series_a_name := "训练损失"
var series_b_name := "验证损失"
var title := "损失曲线（每点 = 后端返回的一轮真实结果）"
var x_axis_name := "轮次"
## 空状态里的「下一步建议」一行；留空则用通用建议（向后兼容，原有调用方无需修改）。
var empty_hint := ""

var _xmin := 0.0
var _xmax := 1.0
var _ymin := 0.0
var _ymax := 1.0
var _use_log := false
var _plot := Rect2()
var _bg_style: StyleBoxFlat = null
var _plot_style: StyleBoxFlat = null
var _pill_style: StyleBoxFlat = null

const PAD_LEFT := 62.0
const PAD_RIGHT := 12.0
const PAD_TOP := 56.0
const PAD_BOTTOM := 30.0
const COLOR_A := UiKit.ACCENT_GREEN
const COLOR_B := Color("#38bdf8")


func _ready() -> void:
	custom_minimum_size = Vector2(360, 230)
	size_flags_horizontal = Control.SIZE_EXPAND_FILL
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	resized.connect(_on_resized)


func _on_resized() -> void:
	queue_redraw()


func set_points(p: Array) -> void:
	points = p
	queue_redraw()


func _ensure_styles() -> void:
	if _bg_style != null:
		return
	_bg_style = StyleBoxFlat.new()
	_bg_style.bg_color = UiKit.BG_DARK
	_bg_style.border_color = UiKit.BORDER
	_bg_style.set_border_width_all(1)
	_bg_style.set_corner_radius_all(8)
	_plot_style = StyleBoxFlat.new()
	_plot_style.bg_color = Color("#080c12")
	_plot_style.border_color = UiKit.BORDER_SOFT
	_plot_style.set_border_width_all(1)
	_plot_style.set_corner_radius_all(5)
	_pill_style = StyleBoxFlat.new()
	_pill_style.bg_color = Color(UiKit.ACCENT.r, UiKit.ACCENT.g, UiKit.ACCENT.b, 0.10)
	_pill_style.border_color = Color(UiKit.ACCENT.r, UiKit.ACCENT.g, UiKit.ACCENT.b, 0.32)
	_pill_style.set_border_width_all(1)
	_pill_style.set_corner_radius_all(8)


func _draw() -> void:
	var font := get_theme_default_font()
	var mono := UiKit.mono_font()
	_ensure_styles()
	draw_style_box(_bg_style, Rect2(Vector2.ZERO, size))
	_plot = Rect2(Vector2(PAD_LEFT, PAD_TOP),
		Vector2(maxf(60.0, size.x - PAD_LEFT - PAD_RIGHT),
			maxf(50.0, size.y - PAD_TOP - PAD_BOTTOM)))
	draw_style_box(_plot_style, _plot)
	if points.is_empty():
		_use_log = log_scale
		_draw_header(font)
		_draw_empty(font)
		return

	var xs: Array = []
	var train_series: Array = []
	var val_series: Array = []
	for i in range(points.size()):
		var p: Dictionary = points[i]
		xs.append(float(p.get("epoch", i + 1)))
		var tl = p.get(series_a_key, null)
		var vl = p.get(series_b_key, null)
		train_series.append(null if tl == null else float(tl))
		val_series.append(null if vl == null else float(vl))

	_xmin = float(xs.min())
	_xmax = float(xs.max())
	if is_equal_approx(_xmin, _xmax):
		_xmin -= 0.5
		_xmax += 0.5

	var values: Array = []
	for v in train_series:
		if v != null and is_finite(float(v)):
			values.append(float(v))
	for v in val_series:
		if v != null and is_finite(float(v)):
			values.append(float(v))
	if values.is_empty():
		values.append(0.0)
	var raw_min := float(values.min())
	var raw_max := float(values.max())
	_use_log = log_scale
	for v in values:
		if float(v) <= 0.0:
			_use_log = false
	if _use_log:
		_ymin = log(maxf(raw_min, 1e-12))
		_ymax = log(maxf(raw_max, 1e-12))
	else:
		_ymin = raw_min
		_ymax = raw_max
	if is_equal_approx(_ymin, _ymax):
		var pad0 := 0.5 if _use_log else maxf(0.001, absf(_ymin) * 0.1)
		_ymin -= pad0
		_ymax += pad0
	else:
		var pad1 := (_ymax - _ymin) * 0.06
		_ymin -= pad1
		_ymax += pad1

	# 标题与纵轴说明必须在 _use_log 计算之后绘制，否则会显示上一次的轴模式。
	_draw_header(font)

	# ---- 网格与刻度（网格更克制，刻度用等宽数字）
	var grid := Color(1, 1, 1, 0.045)
	var span := _xmax - _xmin
	if span <= 4.0:
		var start_i := int(ceil(_xmin))
		var end_i := int(floor(_xmax))
		for xv in range(start_i, end_i + 1):
			var frac := (float(xv) - _xmin) / maxf(span, 1e-6)
			var gx := _plot.position.x + _plot.size.x * frac
			draw_line(Vector2(gx, _plot.position.y + 3.0),
				Vector2(gx, _plot.end.y - 3.0), grid, 1.0)
			if mono != null:
				var label := "%d" % xv
				var lw := mono.get_string_size(label, HORIZONTAL_ALIGNMENT_LEFT, -1, 10).x
				draw_string(mono, Vector2(gx - lw * 0.5, _plot.end.y + 15.0), label,
					HORIZONTAL_ALIGNMENT_LEFT, -1, 10, UiKit.TEXT_DIM)
	for i in range(5):
		var t := float(i) / 4.0
		if span > 4.0:
			var gx := _plot.position.x + _plot.size.x * t
			draw_line(Vector2(gx, _plot.position.y + 3.0),
				Vector2(gx, _plot.end.y - 3.0), grid, 1.0)
			if mono != null:
				var xv := int(round(_xmin + span * t))
				var label := "%d" % xv
				var lw := mono.get_string_size(label, HORIZONTAL_ALIGNMENT_LEFT, -1, 10).x
				draw_string(mono, Vector2(gx - lw * 0.5, _plot.end.y + 15.0), label,
					HORIZONTAL_ALIGNMENT_LEFT, -1, 10, UiKit.TEXT_DIM)
		var gy := _plot.position.y + _plot.size.y * (1.0 - t)
		draw_line(Vector2(_plot.position.x + 3.0, gy),
			Vector2(_plot.end.x - 3.0, gy), grid, 1.0)
		if mono != null:
			var lv := _ymin + (_ymax - _ymin) * t
			var shown := exp(lv) if _use_log else lv
			var ylabel := _fmt_loss(shown)
			var yw := mono.get_string_size(ylabel, HORIZONTAL_ALIGNMENT_LEFT, -1, 10).x
			draw_string(mono, Vector2(PAD_LEFT - 9.0 - yw, gy + 3.5), ylabel,
				HORIZONTAL_ALIGNMENT_LEFT, -1, 10, UiKit.TEXT_DIM)
	if mono != null:
		var xn := _fit_text(x_axis_name, mono, 9, 120.0)
		var xw := mono.get_string_size(xn, HORIZONTAL_ALIGNMENT_LEFT, -1, 9).x
		draw_string(mono, Vector2(_plot.end.x - xw - 2.0, _plot.end.y + 24.0), xn,
			HORIZONTAL_ALIGNMENT_LEFT, -1, 9, UiKit.TEXT_MUTED)

	# ---- 两条折线（真实数据点）+ 极淡面积
	_draw_series(xs, train_series, COLOR_A)
	_draw_series(xs, val_series, COLOR_B)

	# ---- 图例（带末值，第二行，避开标题/纵轴说明）
	_draw_legend(font)


## 顶部两行：标题 + 纵轴模式胶囊；图例画在图内第二行。
func _draw_header(font: Font) -> void:
	if font == null:
		return
	var max_w := maxf(80.0, size.x - 130.0)
	var t := _fit_text(title, font, 12, max_w)
	draw_string(font, Vector2(12.0, 20.0), t, HORIZONTAL_ALIGNMENT_LEFT, -1, 12,
		UiKit.TEXT_DIM)
	var mode_txt := "纵轴 · %s" % ("对数" if _use_log else "线性")
	var mw := font.get_string_size(mode_txt, HORIZONTAL_ALIGNMENT_LEFT, -1, 10).x
	var pill_w := mw + 16.0
	var pill_h := 18.0
	var pill := Rect2(Vector2(size.x - pill_w - 10.0, 6.0), Vector2(pill_w, pill_h))
	draw_style_box(_pill_style, pill)
	draw_string(font, Vector2(pill.position.x + 8.0, pill.position.y + 13.0), mode_txt,
		HORIZONTAL_ALIGNMENT_LEFT, -1, 10, UiKit.ACCENT.lightened(0.45))


func _draw_legend(font: Font) -> void:
	if font == null:
		return
	var entries: Array = []
	var last_a = null
	var last_b = null
	for p in points:
		var pa = (p as Dictionary).get(series_a_key, null)
		var pb = (p as Dictionary).get(series_b_key, null)
		if pa != null:
			last_a = float(pa)
		if pb != null:
			last_b = float(pb)
	var txt_a := series_a_name
	var txt_b := series_b_name
	if last_a != null:
		txt_a += " " + _fmt_loss(float(last_a))
	if last_b != null:
		txt_b += " " + _fmt_loss(float(last_b))
	entries.append({"text": txt_a, "color": COLOR_A})
	entries.append({"text": txt_b, "color": COLOR_B})
	var y := 41.0
	var total_w := 0.0
	for e in entries:
		total_w += 22.0 + font.get_string_size(str(e["text"]), HORIZONTAL_ALIGNMENT_LEFT, -1, 10).x + 14.0
	var x := maxf(12.0, size.x - 12.0 - total_w)
	for e in entries:
		var col: Color = e["color"]
		draw_line(Vector2(x, y), Vector2(x + 16.0, y), col, 2.0)
		draw_circle(Vector2(x + 16.0, y), 2.4, col)
		draw_string(font, Vector2(x + 22.0, y + 4.0), str(e["text"]),
			HORIZONTAL_ALIGNMENT_LEFT, -1, 10, UiKit.TEXT_DIM)
		x += 22.0 + font.get_string_size(str(e["text"]), HORIZONTAL_ALIGNMENT_LEFT, -1, 10).x + 14.0


## 空状态：居中图标（几何绘制）+ 标题 + 说明（自动换行，最多两行）+ 下一步建议。
func _draw_empty(font: Font) -> void:
	if font == null:
		return
	var cx := _plot.get_center().x
	var pw := _plot.size.x
	var ph := _plot.size.y
	# 淡淡的横向参考线，让空图表也有结构
	var grid := Color(1, 1, 1, 0.03)
	for i in range(1, 4):
		var gy := _plot.position.y + ph * float(i) / 4.0
		draw_line(Vector2(_plot.position.x + 6.0, gy),
			Vector2(_plot.end.x - 6.0, gy), grid, 1.0)
	var hint_size := 11
	var lines := _wrap_text(empty_text, font, hint_size, maxf(140.0, pw - 56.0), 2)
	var compact := ph < 148.0
	var icon_w := 34.0
	var icon_h := 24.0
	var next_txt := empty_hint if empty_hint != "" else "下一步：在「AI 训练」页开始一次训练，曲线会随真实数据刷新"
	var total := icon_h + 10.0 + 15.0
	if not compact:
		total += float(lines.size()) * float(hint_size + 4.0)
	total += 16.0
	var top := _plot.position.y + maxf(6.0, (ph - total) * 0.5)
	# 图标：坐标轴 + 三根柱（纯几何，避免依赖字体里的符号）
	var ix := cx - icon_w * 0.5
	var iy := top
	var axis_col := UiKit.TEXT_MUTED
	axis_col.a = 0.9
	draw_line(Vector2(ix, iy), Vector2(ix, iy + icon_h), axis_col, 1.4)
	draw_line(Vector2(ix, iy + icon_h), Vector2(ix + icon_w, iy + icon_h), axis_col, 1.4)
	var bars := [0.42, 0.72, 0.56]
	var bar_col := UiKit.ACCENT
	bar_col.a = 0.5
	for i in bars.size():
		var bx := ix + 7.0 + float(i) * 8.5
		var bh := (icon_h - 5.0) * float(bars[i])
		draw_rect(Rect2(bx, iy + icon_h - bh, 5.0, bh), bar_col)
	var y := iy + icon_h + 10.0
	var ttl := "暂无训练数据"
	var tw := font.get_string_size(ttl, HORIZONTAL_ALIGNMENT_LEFT, -1, 13).x
	draw_string(font, Vector2(cx - tw * 0.5, y + 13.0), ttl,
		HORIZONTAL_ALIGNMENT_LEFT, -1, 13, UiKit.TEXT_DIM)
	y += 15.0 + 6.0
	if not compact:
		for line in lines:
			var lw := font.get_string_size(line, HORIZONTAL_ALIGNMENT_LEFT, -1, hint_size).x
			draw_string(font, Vector2(cx - lw * 0.5, y + hint_size), line,
				HORIZONTAL_ALIGNMENT_LEFT, -1, hint_size, UiKit.TEXT_MUTED)
			y += float(hint_size + 4.0)
		y += 2.0
	var nw := font.get_string_size(next_txt, HORIZONTAL_ALIGNMENT_LEFT, -1, 10).x
	if nw > pw - 24.0:
		next_txt = _fit_text(next_txt, font, 10, pw - 24.0)
		nw = font.get_string_size(next_txt, HORIZONTAL_ALIGNMENT_LEFT, -1, 10).x
	var next_col := UiKit.ACCENT_GREEN
	next_col.a = 0.9
	draw_string(font, Vector2(cx - nw * 0.5, y + 10.0), next_txt,
		HORIZONTAL_ALIGNMENT_LEFT, -1, 10, next_col)


func _draw_series(xs: Array, series: Array, color: Color) -> void:
	var seg: Array = []
	var segments: Array = []
	for i in range(points.size()):
		var v = series[i]
		if v == null or not is_finite(float(v)):
			if seg.size() > 1:
				segments.append(seg)
			seg = []
			continue
		seg.append(_pt(float(xs[i]), float(v)))
	if seg.size() > 1:
		segments.append(seg)
	# 面积填充：折线到图底部之间的极淡色块
	for s in segments:
		var poly := PackedVector2Array()
		var first: Vector2 = s[0]
		var last: Vector2 = s[s.size() - 1]
		poly.append(Vector2(first.x, _plot.end.y - 1.0))
		for p in s:
			poly.append(p)
		poly.append(Vector2(last.x, _plot.end.y - 1.0))
		draw_colored_polygon(poly, Color(color.r, color.g, color.b, 0.07))
	# 折线
	for s in segments:
		draw_polyline(PackedVector2Array(s), color, 2.0, true)
	# 数据点 + 末点光环
	var count := points.size()
	for i in range(count):
		var v = series[i]
		if v == null or not is_finite(float(v)):
			continue
		var pt := _pt(float(xs[i]), float(v))
		draw_circle(pt, 2.4, color)
		if i == count - 1:
			draw_arc(pt, 5.2, 0.0, TAU, 20, Color(color.r, color.g, color.b, 0.55), 1.2, true)


func _pt(epoch: float, loss: float) -> Vector2:
	var tx := _plot.position.x
	if not is_equal_approx(_xmax, _xmin):
		tx += _plot.size.x * (epoch - _xmin) / (_xmax - _xmin)
	var ly := log(maxf(loss, 1e-12)) if _use_log else loss
	var frac := (ly - _ymin) / maxf(_ymax - _ymin, 1e-12)
	var ty := _plot.position.y + _plot.size.y * (1.0 - frac)
	return Vector2(tx, ty)


func _fmt_loss(v: float) -> String:
	if not is_finite(v):
		return "—"
	var a := absf(v)
	if a == 0.0:
		return "0"
	if a >= 1000.0 or a < 0.001:
		var e := int(floor(log(a) / log(10.0)))
		var m := v / pow(10.0, float(e))
		return "%s e%d" % [String.num(m, 2), e]
	return String.num(v, 4)


## 按像素宽度裁剪单行文本（超出用省略号），避免标题/说明溢出卡片。
func _fit_text(text: String, font: Font, font_size: int, max_w: float) -> String:
	if font == null or text == "":
		return text
	if font.get_string_size(text, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size).x <= max_w:
		return text
	var cut := text
	while cut.length() > 1:
		cut = cut.substr(0, cut.length() - 1)
		var test := cut + "…"
		if font.get_string_size(test, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size).x <= max_w:
			return test
	return "…"


## 按像素宽度换行（最多 max_lines 行，标题/说明用）。
func _wrap_text(text: String, font: Font, font_size: int, max_w: float,
		max_lines: int = 2) -> Array[String]:
	var out: Array[String] = []
	if font == null or text == "":
		return out
	var line := ""
	for ch in text:
		var test := line + ch
		if line != "" and font.get_string_size(test, HORIZONTAL_ALIGNMENT_LEFT, -1,
				font_size).x > max_w:
			out.append(line)
			line = ch
			if out.size() >= max_lines:
				line = ""
				break
		else:
			line = test
	if line != "" and out.size() < max_lines:
		out.append(line)
	return out
