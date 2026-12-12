extends RefCounted
## 界面控件工厂 + 深色工程主题（Godot 4.7 / Forward+ / 1600×900 / 简体中文）。
##
## 主题：main.gd 在根 Control 上执行 `theme = UiKit.make_theme()`，因此 Theme 会作用于
## 全部标签页；本文件的工厂函数还会把同一份 Theme 挂到自己创建的控件上，并对
## 「主按钮 / 卡片 / 分节标题 / 数值输入」等变体补偿逐实例样式，保证任何页面的外观一致。
##
## 配色：深蓝灰工程风格 —— 背景 #0f141b、卡片 #141b24、描边 #263140、
## 主色青绿 #27c08a、次色蓝 #4c8dff、警告 #f2b544、错误 #ff5c6b、
## 正文 #e6ebf2、次要文字 #8b98a8。
##
## 用法：const UiKit = preload("res://ui/ui_kit.gd")

# ================================================================== 调色板
# 以下常量被 11 个标签页 + ui/scene_editor.gd + ui/chart.gd + main.gd 直接引用，名称不可改。
const BG_DARK := Color("#0a0e14")       # 窗口 / 页面底色
const BG_PANEL := Color("#111722")      # 面板面（部分页面直接引用）
const BG_CARD := Color("#131b26")       # 卡片面（PanelContainer / Panel）
const BG_INPUT := Color("#0c111a")      # 输入框底
const BG_INPUT_ALT := Color("#172130")  # 输入框右侧加减按钮底

const BORDER := Color("#212f42")        # 标准描边
const BORDER_SOFT := Color("#1b2738")   # 卡片描边
const BORDER_STRONG := Color("#2e4057") # 控件描边

const ACCENT := Color("#3b82f6")        # 次色蓝：辅助强调 / 普通操作
const ACCENT_GREEN := Color("#10b981")  # 主色青绿：主按钮 / 选中 / 成功
const TEXT := Color("#eef3f9")          # 正文
const TEXT_DIM := Color("#8b9db4")      # 次要文字
const TEXT_MUTED := Color("#5c6d82")    # 禁用 / 极弱文字
const WARN := Color("#f59e0b")
const ERROR := Color("#f43f5e")

# 兼容别名：外部代码以 BG / PANEL 引用底色与面板色。
const BG := BG_DARK
const PANEL := BG_PANEL

## 颜色色卡（vision_tab.gd、scene_editor.gd 等页面直接引用）。
## 键名固定：red/green/blue/yellow/orange/purple/gray —— 消费端用 .get(key, fallback) 安全取值。
const SWATCHES: Dictionary[String, Color] = {
	"red": Color("#c82a2a"),
	"green": Color("#2e9c46"),
	"blue": Color("#2860c4"),
	"yellow": Color("#deb228"),
	"orange": Color("#e07c26"),
	"purple": Color("#8046be"),
	"gray": Color("#8c9096"),
}

# ================================================================== 尺寸
const FONT_SIZE_BASE := 14            # 默认正文字号
const FONT_SIZE_UI := 13              # 按钮 / 输入框 / 页签
const RADIUS_BTN := 7                 # 按钮圆角
const RADIUS_FIELD := 5               # 输入框圆角
const RADIUS_CARD := 10               # 卡片圆角
const BTN_HEIGHT := 30                # 按钮最小高度
const COLOR_AUTO := Color(0, 0, 0, 0) # button() 的「自动/中性」哨兵色

# ================================================================== 基础样式色
const _BTN_BG := Color("#1d2733")
const _BTN_HOVER := Color("#26374a")
const _BTN_PRESSED := Color("#2f4762")
const _BTN_DISABLED_BG := Color("#151c25")
const _BTN_DISABLED_BORDER := Color("#222c39")
const _FIELD_BORDER := Color("#2a3646")
const _FIELD_BG_READONLY := Color("#0d131b")
const _TAB_BG := Color("#18212c")

static var _theme: Theme = null
static var _font_ui: SystemFont = null
static var _font_mono: SystemFont = null
static var _font_bold: SystemFont = null
static var _blank_icon: Texture2D = null

# ================================================================== 主题
## 构建并缓存全局主题（main.gd 会把它设在根 Control 上）。
static func make_theme() -> Theme:
	if _theme != null:
		return _theme
	var t := Theme.new()
	var font := _ui_font()
	t.default_font = font
	t.default_font_size = FONT_SIZE_BASE
	_build_label(t, font)
	_build_button(t, font)
	_build_field(t, font)
	_build_spin(t)
	_build_option(t, font)
	_build_check(t, font)
	_build_slider(t)
	_build_scrollbar(t)
	_build_panel(t)
	_build_tabs(t, font)
	_build_popup(t, font)
	_build_progress(t, font)
	_build_separator(t)
	_build_text_area(t)
	_build_rich_text(t)
	_build_tooltip(t, font)
	_build_dialog(t, font)
	_theme = t
	return t


static func _build_label(t: Theme, font: Font) -> void:
	# 正文默认使用无衬线 UI 字体，仅读数/坐标/代码显式使用等宽字体。
	t.set_font("font", "Label", font)
	t.set_font_size("font_size", "Label", FONT_SIZE_BASE)
	t.set_color("font_color", "Label", TEXT)
	t.set_constant("line_spacing", "Label", 2)


static func _build_button(t: Theme, font: Font) -> void:
	var pad := Vector4(13, 5, 13, 5)
	var normal := _style(_BTN_BG, BORDER_STRONG, RADIUS_BTN, 1, pad)
	normal.shadow_color = Color(0, 0, 0, 0.24)
	normal.shadow_size = 3
	normal.shadow_offset = Vector2(0, 1)
	var hover := _style(_BTN_HOVER, Color("#3a4d63"), RADIUS_BTN, 1, pad)
	hover.shadow_color = Color(0, 0, 0, 0.34)
	hover.shadow_size = 5
	hover.shadow_offset = Vector2(0, 2)
	var pressed := _style(_BTN_PRESSED, Color("#44607e"), RADIUS_BTN, 1, pad)
	pressed.shadow_color = Color(0, 0, 0, 0.18)
	pressed.shadow_size = 2
	t.set_stylebox("normal", "Button", normal)
	t.set_stylebox("hover", "Button", hover)
	t.set_stylebox("pressed", "Button", pressed)
	t.set_stylebox("disabled", "Button",
		_style(_BTN_DISABLED_BG, _BTN_DISABLED_BORDER, RADIUS_BTN, 1, pad))
	t.set_stylebox("focus", "Button", _focus_style(ACCENT_GREEN, RADIUS_BTN))
	t.set_font("font", "Button", font)
	t.set_font_size("font_size", "Button", FONT_SIZE_UI)
	t.set_color("font_color", "Button", TEXT)
	t.set_color("font_hover_color", "Button", Color("#ffffff"))
	t.set_color("font_pressed_color", "Button", Color("#ffffff"))
	t.set_color("font_hover_pressed_color", "Button", Color("#ffffff"))
	t.set_color("font_focus_color", "Button", Color("#ffffff"))
	t.set_color("font_disabled_color", "Button", TEXT_MUTED)
	t.set_constant("h_separation", "Button", 6)
	t.set_constant("outline_size", "Button", 0)


static func _build_field(t: Theme, _font: Font) -> void:
	var pad := Vector4(9, 4, 9, 4)
	t.set_stylebox("normal", "LineEdit", _style(BG_INPUT, _FIELD_BORDER, RADIUS_FIELD, 1, pad))
	t.set_stylebox("focus", "LineEdit", _focus_field_style(BG_INPUT, RADIUS_FIELD, pad))
	t.set_stylebox("read_only", "LineEdit",
		_style(_FIELD_BG_READONLY, BORDER_SOFT, RADIUS_FIELD, 1, pad))
	# 输入框里的坐标 / 角度 / 参数统一等宽，避免数字宽度跳动。
	t.set_font("font", "LineEdit", _mono_font())
	t.set_font_size("font_size", "LineEdit", FONT_SIZE_UI)
	t.set_color("font_color", "LineEdit", TEXT)
	t.set_color("font_selected_color", "LineEdit", Color("#ffffff"))
	t.set_color("font_uneditable_color", "LineEdit", TEXT_MUTED)
	t.set_color("font_placeholder_color", "LineEdit", _alpha(TEXT_DIM, 0.8))
	t.set_color("caret_color", "LineEdit", ACCENT_GREEN)
	t.set_color("selection_color", "LineEdit", _alpha(ACCENT, 0.32))
	t.set_constant("minimum_character_width", "LineEdit", 4)
	t.set_constant("caret_width", "LineEdit", 1)

	# SpinBox 内部 LineEdit（4.7 起使用主题类型变体 SpinBoxInnerLineEdit）：
	# 左侧圆角 + 左侧描边，右侧与上下箭头按钮无缝拼接。
	var fpad := Vector4(8, 4, 6, 4)
	var inner_normal := _style(BG_INPUT, _FIELD_BORDER, RADIUS_FIELD, 1, fpad)
	inner_normal.corner_radius_top_right = 0
	inner_normal.corner_radius_bottom_right = 0
	inner_normal.border_width_right = 0
	var inner_focus := _style(BG_INPUT, ACCENT_GREEN, RADIUS_FIELD, 1, fpad)
	inner_focus.corner_radius_top_right = 0
	inner_focus.corner_radius_bottom_right = 0
	inner_focus.border_width_right = 0
	inner_focus.shadow_color = _alpha(ACCENT_GREEN, 0.20)
	inner_focus.shadow_size = 3
	var inner_readonly := _style(_FIELD_BG_READONLY, BORDER_SOFT, RADIUS_FIELD, 1, fpad)
	inner_readonly.corner_radius_top_right = 0
	inner_readonly.corner_radius_bottom_right = 0
	inner_readonly.border_width_right = 0
	t.set_stylebox("normal", "SpinBoxInnerLineEdit", inner_normal)
	t.set_stylebox("focus", "SpinBoxInnerLineEdit", inner_focus)
	t.set_stylebox("read_only", "SpinBoxInnerLineEdit", inner_readonly)
	t.set_font("font", "SpinBoxInnerLineEdit", _mono_font())
	t.set_font_size("font_size", "SpinBoxInnerLineEdit", FONT_SIZE_UI)


static func _build_spin(t: Theme) -> void:
	t.set_constant("buttons_width", "SpinBox", 20)
	t.set_constant("field_and_buttons_separation", "SpinBox", 0)
	t.set_constant("buttons_vertical_separation", "SpinBox", 0)
	t.set_constant("set_min_buttons_width_from_icons", "SpinBox", 0)
	var sep := StyleBoxEmpty.new()

	# 上半按钮：上/左/右描边 + 底部 1px 分隔线，右上圆角
	var up_normal := _style(BG_INPUT_ALT, _FIELD_BORDER, 0, 1, Vector4.ZERO)
	up_normal.corner_radius_top_right = RADIUS_FIELD
	var up_hover := _style(_BTN_HOVER, Color("#3a4d63"), 0, 1, Vector4.ZERO)
	up_hover.corner_radius_top_right = RADIUS_FIELD
	var up_pressed := _style(_BTN_PRESSED, Color("#44607e"), 0, 1, Vector4.ZERO)
	up_pressed.corner_radius_top_right = RADIUS_FIELD
	var up_disabled := _style(_BTN_DISABLED_BG, _BTN_DISABLED_BORDER, 0, 1, Vector4.ZERO)
	up_disabled.corner_radius_top_right = RADIUS_FIELD

	# 下半按钮：左/右/下描边，底右圆角（顶部由上半按钮的分隔线覆盖）
	var down_normal := _style(BG_INPUT_ALT, _FIELD_BORDER, 0, 1, Vector4.ZERO)
	down_normal.border_width_top = 0
	down_normal.corner_radius_bottom_right = RADIUS_FIELD
	var down_hover := _style(_BTN_HOVER, Color("#3a4d63"), 0, 1, Vector4.ZERO)
	down_hover.border_width_top = 0
	down_hover.corner_radius_bottom_right = RADIUS_FIELD
	var down_pressed := _style(_BTN_PRESSED, Color("#44607e"), 0, 1, Vector4.ZERO)
	down_pressed.border_width_top = 0
	down_pressed.corner_radius_bottom_right = RADIUS_FIELD
	var down_disabled := _style(_BTN_DISABLED_BG, _BTN_DISABLED_BORDER, 0, 1, Vector4.ZERO)
	down_disabled.border_width_top = 0
	down_disabled.corner_radius_bottom_right = RADIUS_FIELD

	t.set_stylebox("up_background", "SpinBox", up_normal)
	t.set_stylebox("up_background_hovered", "SpinBox", up_hover)
	t.set_stylebox("up_background_pressed", "SpinBox", up_pressed)
	t.set_stylebox("up_background_disabled", "SpinBox", up_disabled)
	t.set_stylebox("down_background", "SpinBox", down_normal)
	t.set_stylebox("down_background_hovered", "SpinBox", down_hover)
	t.set_stylebox("down_background_pressed", "SpinBox", down_pressed)
	t.set_stylebox("down_background_disabled", "SpinBox", down_disabled)
	t.set_stylebox("field_and_buttons_separator", "SpinBox", sep)
	t.set_stylebox("up_down_buttons_separator", "SpinBox", sep)

	t.set_color("up_icon_modulate", "SpinBox", TEXT_DIM)
	t.set_color("up_hover_icon_modulate", "SpinBox", TEXT)
	t.set_color("up_pressed_icon_modulate", "SpinBox", ACCENT_GREEN)
	t.set_color("up_disabled_icon_modulate", "SpinBox", TEXT_MUTED)
	t.set_color("down_icon_modulate", "SpinBox", TEXT_DIM)
	t.set_color("down_hover_icon_modulate", "SpinBox", TEXT)
	t.set_color("down_pressed_icon_modulate", "SpinBox", ACCENT_GREEN)
	t.set_color("down_disabled_icon_modulate", "SpinBox", TEXT_MUTED)


static func _build_option(t: Theme, font: Font) -> void:
	var pad := Vector4(13, 5, 13, 5)
	t.set_stylebox("normal", "OptionButton", _style(_BTN_BG, BORDER_STRONG, RADIUS_BTN, 1, pad))
	t.set_stylebox("hover", "OptionButton",
		_style(_BTN_HOVER, Color("#3a4d63"), RADIUS_BTN, 1, pad))
	t.set_stylebox("pressed", "OptionButton",
		_style(_BTN_PRESSED, Color("#44607e"), RADIUS_BTN, 1, pad))
	t.set_stylebox("disabled", "OptionButton",
		_style(_BTN_DISABLED_BG, _BTN_DISABLED_BORDER, RADIUS_BTN, 1, pad))
	t.set_stylebox("focus", "OptionButton", _focus_style(ACCENT_GREEN, RADIUS_BTN))
	t.set_font("font", "OptionButton", font)
	t.set_font_size("font_size", "OptionButton", FONT_SIZE_UI)
	t.set_color("font_color", "OptionButton", TEXT)
	t.set_color("font_hover_color", "OptionButton", Color("#ffffff"))
	t.set_color("font_pressed_color", "OptionButton", Color("#ffffff"))
	t.set_color("font_hover_pressed_color", "OptionButton", Color("#ffffff"))
	t.set_color("font_focus_color", "OptionButton", Color("#ffffff"))
	t.set_color("font_disabled_color", "OptionButton", TEXT_MUTED)
	t.set_constant("arrow_margin", "OptionButton", 10)
	t.set_constant("h_separation", "OptionButton", 6)
	t.set_constant("outline_size", "OptionButton", 0)


static func _build_check(t: Theme, font: Font) -> void:
	for type in ["CheckBox", "CheckButton"]:
		# 用空样式覆盖 Button 的底板，保持复选框为纯图标 + 文字；
		# 但焦点态给一圈淡描边，键盘导航时能看出当前选中的是哪一项。
		for name in ["normal", "pressed", "hover", "hover_pressed", "disabled"]:
			t.set_stylebox(name, type, StyleBoxEmpty.new())
		t.set_stylebox("focus", type, _focus_style(ACCENT_GREEN, RADIUS_BTN))
		t.set_font("font", type, font)
		t.set_font_size("font_size", type, FONT_SIZE_UI)
		t.set_color("font_color", type, Color("#c9d5e3"))
		t.set_color("font_hover_color", type, TEXT)
		t.set_color("font_pressed_color", type, ACCENT_GREEN.lightened(0.20))
		t.set_color("font_hover_pressed_color", type, ACCENT_GREEN.lightened(0.30))
		t.set_color("font_focus_color", type, TEXT)
		t.set_color("font_disabled_color", type, TEXT_MUTED)
		t.set_constant("h_separation", type, 8)
		t.set_constant("check_v_offset", type, 0)
		t.set_constant("outline_size", type, 0)
	t.set_color("checkbox_checked_color", "CheckBox", ACCENT_GREEN)
	t.set_color("checkbox_unchecked_color", "CheckBox", Color("#5b6b7e"))
	t.set_color("button_checked_color", "CheckButton", ACCENT_GREEN)
	t.set_color("button_unchecked_color", "CheckButton", Color("#5b6b7e"))


static func _build_slider(t: Theme) -> void:
	t.set_stylebox("slider", "HSlider",
		_style(Color("#1a2531"), COLOR_AUTO, 3, 0, Vector4(0, 2, 0, 2)))
	t.set_stylebox("grabber_area", "HSlider",
		_style(ACCENT_GREEN.darkened(0.18), COLOR_AUTO, 3, 0, Vector4(0, 2, 0, 2)))
	t.set_stylebox("grabber_area_highlight", "HSlider",
		_style(ACCENT_GREEN, COLOR_AUTO, 3, 0, Vector4(0, 2, 0, 2)))
	t.set_icon("grabber", "HSlider", _circle_icon(16, ACCENT_GREEN, BG_DARK, 1.5))
	t.set_icon("grabber_highlight", "HSlider",
		_circle_icon(18, ACCENT_GREEN.lightened(0.12), Color("#081018"), 2.0))
	t.set_icon("grabber_disabled", "HSlider",
		_circle_icon(16, Color("#414f60"), BG_DARK, 1.5))
	t.set_constant("center_grabber", "HSlider", 0)
	t.set_constant("grabber_offset", "HSlider", 0)


static func _build_scrollbar(t: Theme) -> void:
	var blank := _get_blank_icon()
	for type in ["VScrollBar", "HScrollBar"]:
		t.set_stylebox("scroll", type,
			_style(Color(0.05, 0.07, 0.10, 0.55), COLOR_AUTO, 4, 0, Vector4.ZERO))
		t.set_stylebox("scroll_focus", type,
			_style(Color(0.05, 0.07, 0.10, 0.55), COLOR_AUTO, 4, 0, Vector4.ZERO))
		t.set_stylebox("grabber", type,
			_style(Color("#33455c"), COLOR_AUTO, 3, 0, Vector4(4, 10, 4, 10)))
		t.set_stylebox("grabber_highlight", type,
			_style(Color("#47607d"), COLOR_AUTO, 3, 0, Vector4(4, 10, 4, 10)))
		t.set_stylebox("grabber_pressed", type,
			_style(_alpha(ACCENT, 0.75), COLOR_AUTO, 3, 0, Vector4(4, 10, 4, 10)))
		for icon in ["increment", "increment_highlight", "increment_pressed",
				"decrement", "decrement_highlight", "decrement_pressed"]:
			t.set_icon(icon, type, blank)


static func _build_panel(t: Theme) -> void:
	# 卡片：圆角 8 + 1px 描边 + 轻微投影
	t.set_stylebox("panel", "PanelContainer", _card_style(10))
	t.set_stylebox("panel", "Panel", _card_style(0))


static func _build_tabs(t: Theme, font: Font) -> void:
	# 11 个页签要在一行里放下：字号 12 + 紧凑内边距，视觉上比正文更「工具条」。
	var tab_pad := Vector4(8, 5, 8, 5)
	var tab_font_size := 12
	# 选中页签：抬亮的底 + 2px 主色下划线 + 顶部圆角，和未选中拉开层次。
	var selected := _style(Color("#1c2733"), ACCENT_GREEN, 0, 0, tab_pad)
	selected.border_width_bottom = 2
	selected.corner_radius_top_left = 6
	selected.corner_radius_top_right = 6
	selected.shadow_color = Color(ACCENT_GREEN.r, ACCENT_GREEN.g, ACCENT_GREEN.b, 0.30)
	selected.shadow_size = 5
	selected.shadow_offset = Vector2(0, -1)
	# 未选中：透明底 + 透明 2px 下划线（保证与选中页签等高）。
	var unselected := _style(COLOR_AUTO, COLOR_AUTO, 0, 0, tab_pad)
	unselected.border_width_bottom = 2
	# 悬停：微亮底 + 偏亮的下划线，鼠标扫过时立刻有反馈。
	var hovered := _style(Color(1, 1, 1, 0.055), Color("#3d5878"), 0, 0, tab_pad)
	hovered.border_width_bottom = 2
	hovered.corner_radius_top_left = 6
	hovered.corner_radius_top_right = 6
	hovered.shadow_color = Color(0, 0, 0, 0.28)
	hovered.shadow_size = 4
	hovered.shadow_offset = Vector2(0, -1)
	var disabled := _style(COLOR_AUTO, COLOR_AUTO, 0, 0, tab_pad)
	disabled.border_width_bottom = 2
	var focus := StyleBoxEmpty.new()
	# 页签条底：与页面同色 + 1px 细分隔线，形成「控制台顶栏」。
	var bar_bg := _style(BG_DARK, BORDER_SOFT, 0, 0, Vector4(2, 0, 2, 0))
	bar_bg.border_width_bottom = 1

	for type in ["TabBar", "TabContainer"]:
		t.set_stylebox("tab_selected", type, selected)
		t.set_stylebox("tab_unselected", type, unselected)
		t.set_stylebox("tab_hovered", type, hovered)
		t.set_stylebox("tab_disabled", type, disabled)
		t.set_stylebox("tab_focus", type, focus)
		t.set_font("font", type, font)
		t.set_font_size("font_size", type, tab_font_size)
		t.set_color("font_selected_color", type, Color("#f2f7fd"))
		t.set_color("font_unselected_color", type, Color("#93a2b5"))
		t.set_color("font_hovered_color", type, Color("#dde7f3"))
		t.set_color("font_disabled_color", type, TEXT_MUTED)
		t.set_color("font_outline_color", type, COLOR_AUTO)
		t.set_constant("outline_size", type, 0)
	# TabContainer 内部页签条与页面面板
	t.set_stylebox("panel", "TabContainer", _style(BG_DARK, COLOR_AUTO, 0, 0, Vector4.ZERO))
	t.set_stylebox("tabbar_background", "TabContainer", bar_bg)
	t.set_constant("side_margin", "TabContainer", 6)
	t.set_constant("icon_separation", "TabContainer", 4)
	t.set_constant("h_separation", "TabBar", 2)
	# TabBar 滚动按钮（页签放不下时才出现，做成低调的小块）
	for type in ["TabBar"]:
		t.set_stylebox("button_pressed", type,
			_style(_BTN_HOVER, BORDER_STRONG, 4, 1, Vector4(6, 3, 6, 3)))
		t.set_stylebox("button_highlight", type,
			_style(_BTN_BG, BORDER_STRONG, 4, 1, Vector4(6, 3, 6, 3)))


static func _build_popup(t: Theme, font: Font) -> void:
	t.set_stylebox("panel", "PopupMenu", _card_style(6))
	t.set_stylebox("hover", "PopupMenu",
		_style(Color("#22303f"), COLOR_AUTO, 4, 0, Vector4(5, 2, 5, 2)))
	var line := _style(COLOR_AUTO, BORDER_SOFT, 0, 0, Vector4.ZERO)
	line.border_width_top = 1
	t.set_stylebox("separator", "PopupMenu", line)
	t.set_font("font", "PopupMenu", font)
	t.set_font_size("font_size", "PopupMenu", FONT_SIZE_UI)
	t.set_color("font_color", "PopupMenu", TEXT)
	t.set_color("font_hover_color", "PopupMenu", Color("#ffffff"))
	t.set_color("font_disabled_color", "PopupMenu", TEXT_MUTED)
	t.set_color("font_accelerator_color", "PopupMenu", TEXT_MUTED)
	t.set_color("font_separator_color", "PopupMenu", TEXT_DIM)
	t.set_constant("v_separation", "PopupMenu", 4)
	t.set_constant("h_separation", "PopupMenu", 8)
	t.set_constant("item_start_padding", "PopupMenu", 8)
	t.set_constant("item_end_padding", "PopupMenu", 8)
	t.set_constant("indent", "PopupMenu", 18)
	t.set_constant("outline_size", "PopupMenu", 0)


static func _build_progress(t: Theme, _font: Font) -> void:
	t.set_stylebox("background", "ProgressBar",
		_style(BG_INPUT, BORDER_SOFT, 4, 1, Vector4.ZERO))
	var progress_fill := _style(ACCENT_GREEN, COLOR_AUTO, 4, 0, Vector4.ZERO)
	progress_fill.shadow_color = Color(ACCENT_GREEN.r, ACCENT_GREEN.g, ACCENT_GREEN.b, 0.36)
	progress_fill.shadow_size = 4
	t.set_stylebox("fill", "ProgressBar", progress_fill)
	t.set_font("font", "ProgressBar", _mono_font())
	t.set_font_size("font_size", "ProgressBar", 10)
	t.set_color("font_color", "ProgressBar", Color(0.94, 0.97, 1.0, 0.92))


static func _build_separator(t: Theme) -> void:
	var hsep := _style(COLOR_AUTO, BORDER_SOFT, 0, 0, Vector4.ZERO)
	hsep.border_width_top = 1
	t.set_stylebox("separator", "HSeparator", hsep)
	var vsep := _style(COLOR_AUTO, BORDER_SOFT, 0, 0, Vector4.ZERO)
	vsep.border_width_left = 1
	t.set_stylebox("separator", "VSeparator", vsep)
	t.set_constant("separation", "HSeparator", 0)
	t.set_constant("separation", "VSeparator", 0)


static func _build_text_area(t: Theme) -> void:
	var pad := Vector4(9, 7, 9, 7)
	var normal := _style(Color("#0d131b"), BORDER, RADIUS_BTN, 1, pad)
	var focus := _style(Color("#0d131b"), ACCENT_GREEN, RADIUS_BTN, 1, pad)
	focus.shadow_color = _alpha(ACCENT_GREEN, 0.16)
	focus.shadow_size = 3
	var readonly := _style(Color("#0b1017"), BORDER_SOFT, RADIUS_BTN, 1, pad)
	for type in ["TextEdit", "CodeEdit"]:
		t.set_stylebox("normal", type, normal)
		t.set_stylebox("focus", type, focus)
		t.set_stylebox("read_only", type, readonly)
		t.set_font("font", type, _mono_font())
		t.set_font_size("font_size", type, FONT_SIZE_UI)
		t.set_color("background_color", type, COLOR_AUTO)
		t.set_color("font_color", type, Color("#d6e2ef"))
		t.set_color("font_selected_color", type, Color("#ffffff"))
		t.set_color("font_readonly_color", type, TEXT_DIM)
		t.set_color("font_placeholder_color", type, _alpha(TEXT_DIM, 0.8))
		t.set_color("caret_color", type, ACCENT_GREEN)
		t.set_color("selection_color", type, _alpha(ACCENT, 0.30))
		t.set_color("current_line_color", type, Color(1, 1, 1, 0.035))
		t.set_constant("line_spacing", type, 2)
		t.set_constant("outline_size", type, 0)
	t.set_color("line_number_color", "CodeEdit", Color("#4e6076"))
	t.set_color("bookmark_color", "CodeEdit", WARN)
	t.set_color("breakpoint_color", "CodeEdit", ERROR)
	t.set_color("executing_line_color", "CodeEdit", ACCENT_GREEN)


static func _build_rich_text(t: Theme) -> void:
	t.set_stylebox("normal", "RichTextLabel", _style(COLOR_AUTO, COLOR_AUTO, 0, 0, Vector4.ZERO))
	t.set_stylebox("focus", "RichTextLabel", StyleBoxEmpty.new())
	t.set_font("normal_font", "RichTextLabel", _mono_font())
	t.set_font("mono_font", "RichTextLabel", _mono_font())
	t.set_font_size("normal_font_size", "RichTextLabel", 12)
	t.set_font_size("mono_font_size", "RichTextLabel", 12)
	t.set_color("default_color", "RichTextLabel", Color("#bfcfdf"))
	t.set_color("font_selected_color", "RichTextLabel", Color("#ffffff"))
	t.set_color("selection_color", "RichTextLabel", _alpha(ACCENT, 0.30))
	t.set_constant("line_separation", "RichTextLabel", 2)


static func _build_tooltip(t: Theme, font: Font) -> void:
	# 悬浮提示：比卡片更亮一点的底 + 细描边，长时间阅读不刺眼。
	var sb := _style(Color("#1b2532"), Color("#33465c"), 7, 1, Vector4(9, 6, 9, 6))
	sb.shadow_color = Color(0, 0, 0, 0.45)
	sb.shadow_size = 4
	sb.shadow_offset = Vector2(0, 2)
	t.set_stylebox("panel", "TooltipPanel", sb)
	t.set_font("font", "TooltipLabel", font)
	t.set_font_size("font_size", "TooltipLabel", 12)
	t.set_color("font_color", "TooltipLabel", Color("#dfe8f3"))
	t.set_constant("outline_size", "TooltipLabel", 0)


static func _build_dialog(t: Theme, font: Font) -> void:
	t.set_stylebox("panel", "AcceptDialog", _card_style(12))
	t.set_constant("buttons_separation", "AcceptDialog", 8)
	t.set_font("title_font", "Window", font)
	t.set_font_size("title_font_size", "Window", FONT_SIZE_UI)
	t.set_color("title_color", "Window", TEXT)
	t.set_constant("title_height", "Window", 34)


# ================================================================== 样式工具
static func _ui_font() -> SystemFont:
	if _font_ui == null:
		_font_ui = SystemFont.new()
		_font_ui.font_names = PackedStringArray([
			"Microsoft YaHei", "微软雅黑", "Noto Sans CJK SC", "Source Han Sans SC",
			"PingFang SC", "Segoe UI", "sans-serif",
		])
		_font_ui.allow_system_fallback = true
	return _font_ui


static func _mono_font() -> SystemFont:
	if _font_mono == null:
		_font_mono = SystemFont.new()
		_font_mono.font_names = PackedStringArray([
			"Cascadia Mono", "Consolas", "JetBrains Mono", "DejaVu Sans Mono",
			"Microsoft YaHei", "sans-serif",
		])
		_font_mono.allow_system_fallback = true
	return _font_mono


static func _alpha(color: Color, a: float) -> Color:
	return Color(color.r, color.g, color.b, a)


## 通用 StyleBoxFlat：底色 + 描边 + 圆角 + 内边距。
static func _style(bg: Color, border: Color = COLOR_AUTO, radius: int = 0,
		border_w: int = 0, pad: Vector4 = Vector4.ZERO) -> StyleBoxFlat:
	var sb := StyleBoxFlat.new()
	sb.bg_color = bg
	if border_w > 0:
		sb.border_color = border
		sb.set_border_width_all(border_w)
	if radius > 0:
		sb.set_corner_radius_all(radius)
	sb.content_margin_left = pad.x
	sb.content_margin_top = pad.y
	sb.content_margin_right = pad.z
	sb.content_margin_bottom = pad.w
	return sb


## 焦点环：透明底 + 1px 同色描边，向外扩 1px（不改变布局）。
static func _focus_style(color: Color, radius: int) -> StyleBoxFlat:
	var sb := StyleBoxFlat.new()
	sb.bg_color = COLOR_AUTO
	sb.border_color = _alpha(color, 0.9)
	sb.set_border_width_all(1)
	sb.set_corner_radius_all(radius)
	sb.set_expand_margin_all(1)
	return sb


## 输入框聚焦态：深底 + 主色描边 + 微弱主色光晕。
static func _focus_field_style(bg: Color, radius: int, pad: Vector4) -> StyleBoxFlat:
	var sb := _style(bg, ACCENT_GREEN, radius, 1, pad)
	sb.shadow_color = _alpha(ACCENT_GREEN, 0.22)
	sb.shadow_size = 3
	return sb


## 卡片样式：圆角 8、1px 描边、内边距、轻微投影。
static func _card_style(padding: int) -> StyleBoxFlat:
	var sb := _style(BG_CARD, BORDER, RADIUS_CARD, 1,
		Vector4(padding, padding, padding, padding))
	sb.shadow_color = Color(0, 0, 0, 0.42)
	sb.shadow_size = 8
	sb.shadow_offset = Vector2(0, 3)
	return sb


## 主按钮（传了颜色参数）：半透明同色底 + 同色描边 + 亮字。
static func _tint_style(base: Color, bg_alpha: float, border_alpha: float) -> StyleBoxFlat:
	var sb := _style(_alpha(base, bg_alpha), _alpha(base, border_alpha), RADIUS_BTN, 1,
		Vector4(13, 5, 13, 5))
	sb.shadow_color = _alpha(base, 0.22)
	sb.shadow_size = 5
	sb.shadow_offset = Vector2(0, 1)
	return sb


static func _tint_text(base: Color, amount: float) -> Color:
	var c := base.lightened(amount)
	c.a = 1.0
	return c


static func _apply_colored_button(b: Button, base: Color) -> void:
	b.add_theme_stylebox_override("normal", _tint_style(base, 0.14, 0.50))
	b.add_theme_stylebox_override("hover", _tint_style(base, 0.24, 0.80))
	b.add_theme_stylebox_override("pressed", _tint_style(base, 0.34, 1.0))
	b.add_theme_stylebox_override("disabled",
		_style(_BTN_DISABLED_BG, _BTN_DISABLED_BORDER, RADIUS_BTN, 1, Vector4(13, 5, 13, 5)))
	b.add_theme_stylebox_override("focus", _focus_style(base, RADIUS_BTN))
	b.add_theme_color_override("font_color", _tint_text(base, 0.55))
	b.add_theme_color_override("font_hover_color", Color("#ffffff"))
	b.add_theme_color_override("font_pressed_color", Color("#ffffff"))
	b.add_theme_color_override("font_focus_color", _tint_text(base, 0.62))
	b.add_theme_color_override("font_hover_pressed_color", Color("#ffffff"))
	b.add_theme_color_override("font_disabled_color", TEXT_MUTED)


static func _get_blank_icon() -> Texture2D:
	if _blank_icon == null:
		var img := Image.create_empty(1, 1, false, Image.FORMAT_RGBA8)
		img.set_pixel(0, 0, Color(0, 0, 0, 0))
		_blank_icon = ImageTexture.create_from_image(img)
	return _blank_icon


## 程序化圆形图标（滑块的抓柄）：边缘抗锯齿、可选 1px 深色描边。
static func _circle_icon(diameter: int, fill: Color, border: Color,
		border_w: float) -> ImageTexture:
	var img := Image.create_empty(diameter, diameter, false, Image.FORMAT_RGBA8)
	var c := (diameter - 1) * 0.5
	var r := c - 0.5
	for y in diameter:
		for x in diameter:
			var d := Vector2(x - c, y - c).length()
			var outer := clampf(r - d + 0.5, 0.0, 1.0)
			if outer <= 0.001:
				img.set_pixel(x, y, COLOR_AUTO)
				continue
			var inner := clampf(r - border_w - d + 0.5, 0.0, 1.0)
			var col := border.lerp(fill, inner)
			col.a *= outer
			img.set_pixel(x, y, col)
	return ImageTexture.create_from_image(img)


# ================================================================== 组件工厂
## 正文标签。size/color 会被逐实例覆盖，字体族来自全局 Theme。
static func label(text: String, size: int = 14, color: Color = TEXT) -> Label:
	var l := Label.new()
	l.text = text
	l.theme = make_theme()
	l.add_theme_font_size_override("font_size", size)
	l.add_theme_color_override("font_color", color)
	l.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	return l


static func title(text: String) -> Label:
	var l := label(text, 16, TEXT)
	return l


static func dim(text: String, size: int = 12) -> Label:
	var l := label(text, size, TEXT_DIM)
	l.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	return l


## 按钮。color 为「自动」时使用中性的深色按钮；传 ACCENT / ACCENT_GREEN / WARN / ERROR
## 时生成半透明同色底 + 同色描边 + 亮字的「主按钮」。
static func button(text: String, cb: Callable, color: Color = COLOR_AUTO) -> Button:
	var b := Button.new()
	b.text = text
	b.theme = make_theme()
	b.custom_minimum_size = Vector2(0, BTN_HEIGHT)
	b.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	b.add_theme_font_size_override("font_size", FONT_SIZE_UI)
	if color.a > 0.01:
		_apply_colored_button(b, color)
	b.pressed.connect(cb)
	return b


## 数值输入框（右侧上下箭头有独立底色，聚焦时主色描边）。
static func spin(value: float, min_v: float, max_v: float, step: float = 0.1,
		suffix: String = "") -> SpinBox:
	var s := SpinBox.new()
	s.theme = make_theme()
	s.min_value = min_v
	s.max_value = max_v
	s.step = step
	s.value = value
	s.suffix = suffix
	s.custom_minimum_size = Vector2(110, 28)
	s.alignment = HORIZONTAL_ALIGNMENT_RIGHT
	var le := s.get_line_edit()
	if le != null:
		le.select_all_on_focus = true
		le.mouse_default_cursor_shape = Control.CURSOR_IBEAM
	return s


static func line_edit(text: String, placeholder: String = "") -> LineEdit:
	var e := LineEdit.new()
	e.theme = make_theme()
	e.text = text
	e.placeholder_text = placeholder
	e.custom_minimum_size = Vector2(90, 28)
	e.select_all_on_focus = true
	e.mouse_default_cursor_shape = Control.CURSOR_IBEAM
	return e


static func hbox(children: Array = [], sep: int = 6) -> HBoxContainer:
	var h := HBoxContainer.new()
	h.add_theme_constant_override("separation", sep)
	for c in children:
		if c is Control:
			h.add_child(c)
	return h


static func vbox(children: Array = [], sep: int = 6) -> VBoxContainer:
	var v := VBoxContainer.new()
	v.add_theme_constant_override("separation", sep)
	for c in children:
		if c is Control:
			v.add_child(c)
	return v


## 卡片面板（圆角 8 / 1px 描边 / 内边距）。
static func panel(child: Control = null, padding: int = 10) -> PanelContainer:
	var p := PanelContainer.new()
	p.theme = make_theme()
	p.add_theme_stylebox_override("panel", _card_style(padding))
	if child != null:
		p.add_child(child)
	return p


## 分节标题：左侧 3px 主色竖条 + 标题 + 下方细分隔线（高度固定 26px，视觉一致）。
static func section(text: String) -> PanelContainer:
	var p := PanelContainer.new()
	p.theme = make_theme()
	p.add_theme_stylebox_override("panel", StyleBoxEmpty.new())
	var v := VBoxContainer.new()
	v.add_theme_constant_override("separation", 5)
	var head := HBoxContainer.new()
	head.add_theme_constant_override("separation", 8)
	head.custom_minimum_size = Vector2(0, 20)
	var bar := Panel.new()
	var bar_sb := StyleBoxFlat.new()
	bar_sb.bg_color = ACCENT_GREEN
	bar_sb.set_corner_radius_all(2)
	bar.add_theme_stylebox_override("panel", bar_sb)
	bar.custom_minimum_size = Vector2(3, 14)
	bar.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	bar.mouse_filter = Control.MOUSE_FILTER_IGNORE
	head.add_child(bar)
	var t := label(text, 13, TEXT)
	t.add_theme_font_override("font", bold_font())
	t.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	head.add_child(t)
	v.add_child(head)
	v.add_child(separator())
	p.add_child(v)
	return p


static func scroll() -> ScrollContainer:
	var s := ScrollContainer.new()
	s.theme = make_theme()
	s.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	s.size_flags_vertical = Control.SIZE_EXPAND_FILL
	s.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	return s


static func spacer(height: int = 8) -> Control:
	var c := Control.new()
	c.custom_minimum_size = Vector2(0, height)
	c.mouse_filter = Control.MOUSE_FILTER_IGNORE
	return c


static func separator() -> HSeparator:
	var s := HSeparator.new()
	s.theme = make_theme()
	return s


static func value_row(key: String, init: String = "—", width: int = 220) -> Dictionary:
	var k := label(key, 13, TEXT_DIM)
	k.custom_minimum_size = Vector2(110, 0)
	var v := label(init, 13, TEXT)
	v.custom_minimum_size = Vector2(width, 0)
	var row := hbox([k, v])
	return {"row": row, "label": v}


## 等宽输出区（IDE 输出 / 执行日志 / Python 代码）：深底 + 等宽字体 + 自动跟随滚动。
static func mono_label(size: int = 12) -> RichTextLabel:
	var r := RichTextLabel.new()
	r.theme = make_theme()
	r.bbcode_enabled = false
	r.fit_content = false
	r.scroll_following = true
	r.custom_minimum_size = Vector2(0, 160)
	r.add_theme_font_override("normal_font", _mono_font())
	r.add_theme_font_size_override("normal_font_size", size)
	r.add_theme_font_size_override("mono_font_size", size)
	r.add_theme_color_override("default_color", Color("#bfcfdf"))
	return r


# ================================================================== 精修：字体 / 徽章 / 空状态
## 等宽字体（数字 / 坐标 / 角度 / FPS 用）：向 ui/ 与 main.gd 公开，图标轴也可直接用。
static func mono_font() -> SystemFont:
	return _mono_font()


## 加粗的系统 UI 字体：只用于品牌标题等少量需要字重的文字，不引入外部字体。
static func bold_font() -> SystemFont:
	if _font_bold == null:
		_font_bold = SystemFont.new()
		_font_bold.font_names = PackedStringArray([
			"Microsoft YaHei", "微软雅黑", "Noto Sans CJK SC", "Source Han Sans SC",
			"PingFang SC", "Segoe UI", "sans-serif",
		])
		_font_bold.font_weight = 700
		_font_bold.allow_system_fallback = true
	return _font_bold


## 等宽数字标签：读数、计时、坐标统一用它，等宽字形不会随数值跳动。
static func mono(text: String, size: int = FONT_SIZE_UI, color: Color = TEXT) -> Label:
	var l := label(text, size, color)
	l.add_theme_font_override("font", _mono_font())
	return l


## 加粗标题标签（品牌名 / 卡片标题）。
static func bold(text: String, size: int = 16, color: Color = TEXT) -> Label:
	var l := label(text, size, color)
	l.add_theme_font_override("font", bold_font())
	return l


## 状态圆点：连接状态、运行指示等，配合文字使用（不使用外部图标）。
static func dot(color: Color, diameter: int = 7) -> Panel:
	var p := Panel.new()
	p.theme = make_theme()
	p.custom_minimum_size = Vector2(diameter, diameter)
	p.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	p.mouse_filter = Control.MOUSE_FILTER_IGNORE
	var sb := StyleBoxFlat.new()
	sb.bg_color = color
	sb.set_corner_radius_all(int(ceil(diameter * 0.5)))
	p.add_theme_stylebox_override("panel", sb)
	return p


## 胶囊容器：把文字/圆点包成一个小徽章（圆角 10、细描边、低对比底）。
static func pill(content: Control, border: Color = BORDER_SOFT,
		bg: Color = Color(1, 1, 1, 0.028)) -> PanelContainer:
	var p := PanelContainer.new()
	p.theme = make_theme()
	var sb := StyleBoxFlat.new()
	sb.bg_color = bg
	sb.border_color = border
	sb.set_border_width_all(1)
	sb.set_corner_radius_all(10)
	sb.content_margin_left = 9
	sb.content_margin_right = 9
	sb.content_margin_top = 2
	sb.content_margin_bottom = 2
	p.add_theme_stylebox_override("panel", sb)
	p.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	p.add_child(content)
	return p


## 带主色倾向的卡片：新手任务 / 运动横幅等「状态卡」共用同一套底与描边。
static func tinted_panel(content: Control, tint: Color, padding: int = 8) -> PanelContainer:
	var p := PanelContainer.new()
	p.theme = make_theme()
	var sb := _card_style(padding)
	sb.bg_color = BG_CARD.lerp(tint, 0.055)
	sb.border_color = _alpha(tint, 0.44)
	sb.shadow_color = Color(0, 0, 0, 0.46)
	sb.shadow_size = 5
	sb.shadow_offset = Vector2(0, 2)
	p.add_theme_stylebox_override("panel", sb)
	if content != null:
		p.add_child(content)
	return p


## 空状态：居中大号符号 + 标题 + 说明 + （可选）下一步建议，用于图表 / 列表为空时。
static func empty_state(icon: String, title_text: String, hint: String,
		next_step: String = "") -> VBoxContainer:
	var v := VBoxContainer.new()
	v.theme = make_theme()
	v.add_theme_constant_override("separation", 6)
	v.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	v.size_flags_vertical = Control.SIZE_EXPAND_FILL
	var ic := label(icon, 26, _alpha(TEXT_MUTED, 0.85))
	ic.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	v.add_child(ic)
	var ttl := label(title_text, 14, TEXT_DIM)
	ttl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	v.add_child(ttl)
	if hint != "":
		var h := label(hint, 12, TEXT_MUTED)
		h.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		h.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		v.add_child(h)
	if next_step != "":
		var n := label(next_step, 12, _alpha(ACCENT_GREEN, 0.85))
		n.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		v.add_child(n)
	return v


## 给控件挂 tooltip 并原样返回，方便链式构造。
static func tip(c: Control, text: String) -> Control:
	if c != null:
		c.tooltip_text = text
	return c


## 公开的 StyleBoxFlat 构造（main.gd 的页眉 / 流程条 / 状态栏等局部面板用）。
static func flat(bg: Color, border: Color = COLOR_AUTO, radius: int = 0,
		border_w: int = 0, pad: Vector4 = Vector4.ZERO) -> StyleBoxFlat:
	return _style(bg, border, radius, border_w, pad)


## 把普通按钮切成「主色按钮」（用于相机视角的当前选中态）。
static func tint_button(b: Button, base: Color) -> void:
	_apply_colored_button(b, base)


## 把按钮还原成主题默认外观（移除逐实例覆盖）。
static func untint_button(b: Button) -> void:
	for name in ["normal", "hover", "pressed", "disabled", "focus"]:
		b.remove_theme_stylebox_override(name)
	for name in ["font_color", "font_hover_color", "font_pressed_color",
			"font_focus_color", "font_hover_pressed_color", "font_disabled_color"]:
		b.remove_theme_color_override(name)


## 统一的破坏性操作二次确认弹窗（取消录制 / 覆盖代码 / 删除物体等）。
static func confirm(parent: Node, title: String, text: String, on_confirm: Callable) -> void:
	if parent == null or not parent.is_inside_tree():
		return
	var dlg := ConfirmationDialog.new()
	dlg.theme = make_theme()
	dlg.title = title
	dlg.dialog_text = text
	dlg.ok_button_text = "确认"
	dlg.cancel_button_text = "取消"
	dlg.min_size = Vector2i(420, 140)
	dlg.confirmed.connect(func() -> void:
		dlg.queue_free()
		on_confirm.call())
	dlg.canceled.connect(dlg.queue_free)
	parent.add_child(dlg)
	dlg.popup_centered()


## 统一的单按钮信息弹窗（欢迎 / 帮助 / 操作结果等）：自动套主题、自动换行，
## 关闭即释放。替代各页面手搓的 AcceptDialog，保证标题栏 / 圆角 / 按钮一致。
static func notice(parent: Node, title: String, text: String,
		ok_text: String = "知道了", min_size: Vector2i = Vector2i(520, 200)) -> void:
	if parent == null or not parent.is_inside_tree():
		return
	var dlg := AcceptDialog.new()
	dlg.theme = make_theme()
	dlg.title = title
	dlg.dialog_text = text
	dlg.dialog_autowrap = true
	dlg.ok_button_text = ok_text
	dlg.min_size = min_size
	parent.add_child(dlg)
	dlg.popup_centered()
	dlg.confirmed.connect(dlg.queue_free)
	dlg.canceled.connect(dlg.queue_free)


## 实心高亮主按钮（用于关键提交动作）。
static func primary_button(text: String, cb: Callable, color: Color = ACCENT_GREEN) -> Button:
	var b := Button.new()
	b.text = text
	b.theme = make_theme()
	b.custom_minimum_size = Vector2(0, BTN_HEIGHT)
	b.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	b.add_theme_font_override("font", bold_font())
	b.add_theme_font_size_override("font_size", FONT_SIZE_UI)
	var pad := Vector4(14, 5, 14, 5)
	var n := _style(color.darkened(0.08), color.lightened(0.15), RADIUS_BTN, 1, pad)
	n.shadow_color = _alpha(color, 0.30)
	n.shadow_size = 6
	n.shadow_offset = Vector2(0, 2)
	b.add_theme_stylebox_override("normal", n)
	b.add_theme_stylebox_override("hover", _style(color, color.lightened(0.28), RADIUS_BTN, 1, pad))
	b.add_theme_stylebox_override("pressed", _style(color.darkened(0.18), color, RADIUS_BTN, 1, pad))
	b.add_theme_stylebox_override("disabled",
		_style(_BTN_DISABLED_BG, _BTN_DISABLED_BORDER, RADIUS_BTN, 1, pad))
	b.add_theme_stylebox_override("focus", _focus_style(color, RADIUS_BTN))
	b.add_theme_color_override("font_color", Color("#ffffff"))
	b.add_theme_color_override("font_hover_color", Color("#ffffff"))
	b.add_theme_color_override("font_pressed_color", Color("#ffffff"))
	b.add_theme_color_override("font_focus_color", Color("#ffffff"))
	b.add_theme_color_override("font_disabled_color", TEXT_MUTED)
	b.pressed.connect(cb)
	return b


## 小型彩色状态徽章。
static func badge(text: String, color: Color = ACCENT) -> PanelContainer:
	var p := PanelContainer.new()
	p.theme = make_theme()
	p.add_theme_stylebox_override("panel",
		_style(_alpha(color, 0.14), _alpha(color, 0.45), 99, 1, Vector4(7, 1, 7, 1)))
	p.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	var l := label(text, 11, color.lightened(0.32))
	p.add_child(l)
	return p


## 键值状态卡片（标题 + 等宽数值）。
static func kv_card(title_text: String, init_val: String = "—", accent: Color = ACCENT_GREEN) -> Dictionary:
	var v := VBoxContainer.new()
	v.add_theme_constant_override("separation", 3)
	var head := HBoxContainer.new()
	head.add_theme_constant_override("separation", 6)
	head.add_child(dot(accent, 6))
	var k := label(title_text, 11, TEXT_DIM)
	head.add_child(k)
	v.add_child(head)
	var val := mono(init_val, 12, TEXT)
	val.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	v.add_child(val)
	var p := panel(v, 8)
	p.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	return {"panel": p, "value": val}
