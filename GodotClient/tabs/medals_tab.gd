extends VBoxContainer
## 标签页：勋章墙。
## 勋章定义、条件、是否获得、获得时间与备注全部来自 GET /api/medals；
## 新勋章通过 WebSocket 的 medal 消息实时提示。图标使用纯文本符号，不依赖图片资源。

const UiKit = preload("res://ui/ui_kit.gd")
const ApiUtil = preload("res://ui/api_util.gd")

## 后端 icon 名称 -> 纯文本符号（只用常见字体都有的字符）
const ICON_SYMBOLS := {
	"arm": "✦", "fk": "◆", "ik": "◆", "traj": "✦", "grip": "✚",
	"place": "◎", "stack": "⚙", "streak": "★", "eye": "◎", "depth": "●",
	"vgrasp": "✚", "record": "●", "train": "⚙", "load": "◆", "infer": "★",
	"trophy": "★", "target": "◎", "star": "✦",
}

var summary_label: Label
var progress: ProgressBar
var category_label: Label
var banner: Label
var medals_box: VBoxContainer
var status_label: Label

var _loading := false
var _banner_seq := 0


func _ready() -> void:
	add_theme_constant_override("separation", 8)
	_build()
	Api.medal_received.connect(_on_medal)
	Api.connection_changed.connect(_on_connection)
	await _load()


# ------------------------------------------------------------------ 构建
func _build() -> void:
	var scroll := UiKit.scroll()
	add_child(scroll)
	var root := VBoxContainer.new()
	root.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	root.add_theme_constant_override("separation", 8)
	scroll.add_child(root)

	root.add_child(UiKit.section("勋章墙统计"))
	var top := VBoxContainer.new()
	top.add_theme_constant_override("separation", 4)
	summary_label = UiKit.label("尚未读取勋章数据", 16, UiKit.TEXT)
	top.add_child(summary_label)
	progress = ProgressBar.new()
	progress.min_value = 0
	progress.max_value = 1
	progress.value = 0
	progress.custom_minimum_size = Vector2(0, 16)
	progress.show_percentage = false
	top.add_child(progress)
	category_label = UiKit.label("", 12, UiKit.TEXT_DIM)
	category_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	top.add_child(category_label)
	banner = UiKit.label("", 14, UiKit.ACCENT_GREEN)
	banner.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	banner.visible = false
	top.add_child(banner)
	status_label = UiKit.label("", 12, UiKit.TEXT_DIM)
	status_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	top.add_child(status_label)
	top.add_child(UiKit.hbox([
		UiKit.button("刷新勋章墙", _load, UiKit.ACCENT_GREEN),
	]))
	top.add_child(UiKit.dim(
		"勋章只由真实实验事件触发（例如完成一次真实 FK/IK、抓起物体、完成训练），" +
		"未获得时以灰色剪影显示条件与说明。"))
	root.add_child(UiKit.panel(top))

	root.add_child(UiKit.section("勋章列表（按类别分组）"))
	medals_box = VBoxContainer.new()
	medals_box.add_theme_constant_override("separation", 6)
	medals_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	root.add_child(medals_box)


# ------------------------------------------------------------------ 数据
func _load() -> void:
	if _loading:
		return
	_loading = true
	var r: Dictionary = await Api.get_json("/api/medals")
	_loading = false
	var err := ApiUtil.api_error(r)
	if err != "":
		_show_error("读取勋章墙失败：%s" % err)
		return
	var items: Array = []
	if typeof(r.get("items", null)) == TYPE_ARRAY:
		items = r.get("items", [])
	var summary: Dictionary = {}
	if typeof(r.get("summary", null)) == TYPE_DICTIONARY:
		summary = r.get("summary", {})
	_apply_summary(summary, items)
	_build_cards(items)
	status_label.text = "已同步 %d 枚勋章定义。" % items.size()
	status_label.add_theme_color_override("font_color", UiKit.TEXT_DIM)


func _apply_summary(summary: Dictionary, items: Array) -> void:
	var earned := int(summary.get("earned", 0))
	var total := int(summary.get("total", items.size()))
	if summary.is_empty():
		earned = 0
		for m in items:
			if typeof(m) == TYPE_DICTIONARY and bool((m as Dictionary).get("earned", false)):
				earned += 1
		total = items.size()
	summary_label.text = "已获得 %d / %d 枚勋章%s" % [earned, total,
		"（%.1f%%）" % (float(earned) * 100.0 / float(total)) if total > 0 else ""]
	summary_label.add_theme_color_override("font_color",
		UiKit.ACCENT_GREEN if earned > 0 else UiKit.TEXT)
	progress.max_value = maxf(1.0, float(total))
	progress.value = float(earned)

	var by_cat: Dictionary = {}
	if typeof(summary.get("by_category", null)) == TYPE_DICTIONARY:
		by_cat = summary.get("by_category", {})
	if by_cat.is_empty():
		category_label.text = ""
		return
	var parts := PackedStringArray()
	for cat in by_cat.keys():
		var info: Dictionary = by_cat[cat] if typeof(by_cat[cat]) == TYPE_DICTIONARY else {}
		parts.append("%s %d/%d" % [str(cat), int(info.get("earned", 0)),
			int(info.get("total", 0))])
	category_label.text = "分类进度：" + "　".join(parts)


func _build_cards(items: Array) -> void:
	for c in medals_box.get_children():
		medals_box.remove_child(c)
		c.queue_free()
	if items.is_empty():
		medals_box.add_child(UiKit.dim("后端没有返回勋章定义。", 12))
		return
	# 按后端顺序分组
	var order: Array = []
	var groups: Dictionary = {}
	for item in items:
		if typeof(item) != TYPE_DICTIONARY:
			continue
		var m: Dictionary = item
		var cat := str(m.get("category", "其它"))
		if not groups.has(cat):
			groups[cat] = []
			order.append(cat)
		(groups[cat] as Array).append(m)
	for cat in order:
		var list: Array = groups[cat]
		var earned_count := 0
		for m in list:
			if bool((m as Dictionary).get("earned", false)):
				earned_count += 1
		var head := UiKit.hbox([
			UiKit.label(str(cat), 15, UiKit.ACCENT),
			UiKit.label("%d / %d" % [earned_count, list.size()], 12, UiKit.TEXT_DIM),
		])
		medals_box.add_child(head)
		for m in list:
			medals_box.add_child(_make_card(m as Dictionary))
		medals_box.add_child(UiKit.spacer(4))


func _make_card(m: Dictionary) -> PanelContainer:
	var earned := bool(m.get("earned", false))
	var color := ApiUtil.hex_color(str(m.get("color", "")), UiKit.ACCENT) if earned else UiKit.TEXT_MUTED
	var card := PanelContainer.new()
	var sb := StyleBoxFlat.new()
	sb.bg_color = UiKit.BG_CARD.lerp(color, 0.06) if earned else UiKit.BG_INPUT
	sb.border_color = color.darkened(0.15) if earned else UiKit.BORDER_SOFT
	sb.set_border_width_all(1)
	sb.border_width_left = 3 if earned else 1
	sb.set_corner_radius_all(8)
	sb.set_content_margin_all(10)
	card.add_theme_stylebox_override("panel", sb)
	card.size_flags_horizontal = Control.SIZE_EXPAND_FILL

	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 8)
	card.add_child(row)

	var icon_key := str(m.get("icon", ""))
	var symbol := str(ICON_SYMBOLS.get(icon_key, "◆"))
	var icon := UiKit.label(symbol, 26, color)
	icon.custom_minimum_size = Vector2(38, 0)
	icon.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	icon.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	row.add_child(icon)

	var body := VBoxContainer.new()
	body.add_theme_constant_override("separation", 1)
	body.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	row.add_child(body)

	var title_row := HBoxContainer.new()
	title_row.add_theme_constant_override("separation", 8)
	var name_label := UiKit.label(str(m.get("name", "未命名勋章")), 15, color)
	title_row.add_child(name_label)
	var state_text := "已获得" if earned else "未获得"
	var state_color := color if earned else UiKit.TEXT_MUTED
	var state_label := UiKit.label(state_text, 12, state_color)
	title_row.add_child(state_label)
	if earned:
		var awarded := float(m.get("awarded_at", 0.0)) if m.get("awarded_at", null) != null else 0.0
		title_row.add_child(UiKit.label("· 获得于 %s" % ApiUtil.fmt_time(awarded), 12, UiKit.TEXT_DIM))
	body.add_child(title_row)

	var condition := UiKit.label("条件：%s" % str(m.get("condition", "—")), 12,
		UiKit.TEXT if earned else UiKit.TEXT_DIM)
	condition.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	body.add_child(condition)

	var desc := UiKit.label("说明：%s" % str(m.get("description", "—")), 11,
		UiKit.TEXT_DIM)
	desc.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	body.add_child(desc)

	if earned:
		var note := str(m.get("note", ""))
		if note != "":
			var note_label := UiKit.label("备注：%s" % note, 11, color)
			note_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
			body.add_child(note_label)
	return card


# ------------------------------------------------------------------ 事件
func _on_medal(entry: Dictionary) -> void:
	var name := str(entry.get("name", "新勋章"))
	var note := str(entry.get("note", ""))
	var color := ApiUtil.hex_color(str(entry.get("color", "")), UiKit.ACCENT_GREEN)
	banner.visible = true
	banner.text = "★ 刚刚获得：%s（%s）%s" % [
		name, str(entry.get("category", "—")),
		"· %s" % note if note != "" else ""]
	banner.add_theme_color_override("font_color", color)
	_banner_seq += 1
	var seq := _banner_seq
	get_tree().create_timer(7.0).timeout.connect(func() -> void:
		if is_instance_valid(banner) and seq == _banner_seq:
			banner.visible = false)
	# 立刻刷新勋章墙，让彩色勋章出现在列表里
	await _load()


func _show_error(message: String) -> void:
	status_label.text = message
	status_label.add_theme_color_override("font_color", UiKit.ERROR)
	for c in medals_box.get_children():
		medals_box.remove_child(c)
		c.queue_free()
	medals_box.add_child(UiKit.label(message, 12, UiKit.ERROR))


func _on_connection(connected: bool) -> void:
	if connected:
		_load()
