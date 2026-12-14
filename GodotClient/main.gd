extends Control
## 主界面：左侧 3D 实验室 + 右侧工程控制台（11 个标签页），底部状态栏。
## 界面只显示后端返回的真实状态；所有操作都通过 API 发往 MuJoCo 后端。

const UiKit = preload("res://ui/ui_kit.gd")

const TAB_DEFS := [
	{"title": "机器人控制", "short": "控制",
		"desc": "关节 / 夹爪 / 笛卡尔控制与实时状态", "script": "res://tabs/control_tab.gd"},
	{"title": "运动学", "short": "运动学",
		"desc": "正运动学 FK 与逆运动学 IK", "script": "res://tabs/kinematics_tab.gd"},
	{"title": "轨迹规划", "short": "规划",
		"desc": "关节 / 笛卡尔轨迹规划与执行", "script": "res://tabs/planning_tab.gd"},
	{"title": "RGB-D 视觉", "short": "视觉",
		"desc": "RGB-D 图像、检测与视觉引导抓取", "script": "res://tabs/vision_tab.gd"},
	{"title": "Python IDE", "short": "Python",
		"desc": "在沙箱里运行 Python 控制脚本", "script": "res://tabs/ide_tab.gd"},
	{"title": "图形化编程", "short": "节点",
		"desc": "节点式图形化编程与执行", "script": "res://tabs/nodes_tab.gd"},
	{"title": "示教系统", "short": "示教",
		"desc": "录制 / 保存 / 回放真实示教轨迹", "script": "res://tabs/demo_tab.gd"},
	{"title": "AI 训练", "short": "训练",
		"desc": "行为克隆训练、loss 曲线与策略推理", "script": "res://tabs/train_tab.gd"},
	{"title": "训练回放", "short": "回放",
		"desc": "逐帧回放训练与推理过程", "script": "res://tabs/replay_tab.gd"},
	{"title": "实验数据", "short": "数据",
		"desc": "实验记录、Benchmark 与数据表", "script": "res://tabs/data_tab.gd"},
	{"title": "勋章墙", "short": "勋章",
		"desc": "18 枚勋章与达成条件", "script": "res://tabs/medals_tab.gd"},
]

# 与 /api/progress 的步骤 key 对应，正运动学有独立入口。
const TASK_TABS := {"move": 0, "fk": 1, "detect": 3, "grasp": 3, "demo": 6, "train": 7}

var lab_view: Node3D
var viewport: SubViewport
var view_container: SubViewportContainer
var tab_container: TabContainer
var status_sim: Label
var status_fps: Label
var status_help: Label
var perf_label: Label
# 页眉
var header_scene: Label
var header_conn: Label
var header_medals: Button
var header_mode: Label
var mode_pill: PanelContainer
var brand_subtitle: Label
var header_dot: Panel
# 工作区与常用操作
var left_margin: MarginContainer
var left_pane: VBoxContainer
var right_pane: VBoxContainer
var quest_action: Button
var _task_tab := -1
var _quest_snapshot: Array = []
var _quest_loaded := false
var pause_btn: Button
var stop_btn: Button
var _tab_buttons: Array[Button] = []
var _tab_bar_box: HFlowContainer
# 勋章弹窗 Toast
var _toast_card: PanelContainer
var _toast_label: Label
var _toast_tween: Tween = null
# 新手任务卡
var quest_title: Label
var quest_progress: Label
var quest_next: Label
var quest_bar: ProgressBar
var quest_steps: VBoxContainer
var quest_toggle: Button
# 运动横幅卡
var motion_card: PanelContainer
var motion_banner: Label
var motion_pct: Label
# 其它
var labels_check: CheckBox
var gi_option: OptionButton
var _cam_buttons: Dictionary = {}
var _cam_active := ""
var demo_btn: Button
var _demo_running := false
var _demo_generation := 0
var _fps_accum: float = 0.0
var _fps_frames: int = 0
var _fps: float = 0.0
var _shot_path: String = ""
var _shot_delay: float = 5.0
var _shot_time: float = 0.0
var _perf_path: String = ""
var _perf_limit: float = 0.0
var _perf_elapsed: float = 0.0
var _perf_next: float = 1.0
var _perf_file: FileAccess = null
var _perf_last_states: int = 0
var _last_object_ids: String = ""
var _display_refreshing: bool = false
var _quest_time: float = 0.0
var _quest_busy: bool = false
var _quest_expanded := false
var _perf_poll_accum: float = 0.0
var _tab_fade: Tween = null
var _conn_connected := false
var _conn_error := ""
var _conn_ver := ""
var _conn_init := false

func _ready() -> void:
	theme = UiKit.make_theme()
	_build_ui()
	AppState.state_changed.connect(_on_state)
	AppState.model_changed.connect(_on_model)
	AppState.replay_frame_requested.connect(_on_replay_frame)
	AppState.replay_mode_changed.connect(_on_replay_mode)
	Api.connection_changed.connect(_on_connection)
	Api.motion_interrupted.connect(_cancel_demo)
	Api.medal_received.connect(_on_medal_toast)
	resized.connect(_apply_responsive_layout)
	_on_connection(Api.connected)
	_on_replay_mode(AppState.replay_active)
	_apply_responsive_layout.call_deferred()
	_refresh_perf.call_deferred()
	# 补一次：若 hello / model 在 _build_ui 期间就已到达，信号不会重放，
	# 这里按已有 AppState.model 建一次 3D 场景（与 control_tab 的补数据做法一致），
	# 避免偶发的「3D 视图空白」。
	if not AppState.model.is_empty():
		_on_model(AppState.model)
	# 诊断/验收用：EAI_SHOT=<png 路径> 时延迟若干秒截图并退出；EAI_SHOT_TAB 选择标签页序号
	_shot_path = OS.get_environment("EAI_SHOT")
	if _shot_path != "":
		var tab_env := OS.get_environment("EAI_SHOT_TAB")
		var tab_idx := int(tab_env) if tab_env != "" else 0
		if tab_idx >= 0 and tab_idx < tab_container.get_tab_count():
			tab_container.current_tab = tab_idx
		var cam_env := OS.get_environment("EAI_SHOT_CAM")
		if cam_env != "":
			_set_cam(cam_env)
		var delay_env := OS.get_environment("EAI_SHOT_DELAY")
		if delay_env != "":
			_shot_delay = maxf(0.0, float(delay_env))
	# 性能采样：EAI_PERF_LOG=<csv 路径> + EAI_PERF_SECONDS=<秒>，用于低配置实测
	_perf_path = OS.get_environment("EAI_PERF_LOG")
	if _perf_path != "":
		_perf_limit = float(OS.get_environment("EAI_PERF_SECONDS")) if OS.get_environment("EAI_PERF_SECONDS") != "" else 20.0
		_perf_file = FileAccess.open(_perf_path, FileAccess.WRITE)
		if _perf_file != null:
			_perf_file.store_line("t_s,fps,state_hz,draw_calls,objects,primitives,mem_mb")
			_perf_file.flush()
	# 日常使用由任务条引导，避免每次启动都要关闭模态窗口。
	if OS.get_environment("EAI_NO_WELCOME") == "" and OS.get_environment("EAI_SHOT_WELCOME") == "1":
		_show_welcome.call_deferred()
	# 鲁棒性自检：EAI_TAB_CYCLE=1 时每 1.2 s 自动切一个标签页，用于长跑查脚本错误
	if OS.get_environment("EAI_TAB_CYCLE") == "1":
		_cycle_tabs.call_deferred()
	# 界面自检：EAI_UI_DEBUG=1 时打印页签是否被裁切（复核 11 个页签用）
	if OS.get_environment("EAI_UI_DEBUG") == "1":
		_ui_debug.call_deferred()

func _cycle_tabs() -> void:
	var n := tab_container.get_tab_count()
	var i := 0
	while is_inside_tree():
		await get_tree().create_timer(1.2).timeout
		i = (i + 1) % maxi(n, 1)
		_goto_tab(i)
		print("TAB_CYCLE -> ", i, " ", tab_container.get_tab_title(i),
			" connected=", Api.connected, " states=", Api.state_count,
			" err=", Api.last_error)


# ================================================================== 构造
func _build_ui() -> void:
	set_anchors_preset(Control.PRESET_FULL_RECT)
	var bg := ColorRect.new()
	bg.color = UiKit.BG_DARK
	bg.set_anchors_preset(Control.PRESET_FULL_RECT)
	bg.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(bg)
	# 顶层 VBox：紧凑单行页眉 / 主体（左 3D + 右控制台）/ 底部状态栏
	var root := VBoxContainer.new()
	root.set_anchors_preset(Control.PRESET_FULL_RECT)
	root.add_theme_constant_override("separation", 0)
	add_child(root)
	_build_header(root)
	var split := HBoxContainer.new()
	split.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	split.size_flags_vertical = Control.SIZE_EXPAND_FILL
	split.add_theme_constant_override("separation", 6)
	root.add_child(split)
	_build_left(split)
	_build_right(split)
	_build_status(root)
	_refresh_quest()


# ------------------------------------------------------------- 页眉
func _build_header(parent: Control) -> void:
	var header := PanelContainer.new()
	header.custom_minimum_size = Vector2(0, 50)
	var hsb := StyleBoxFlat.new()
	hsb.bg_color = Color("#080c12")
	hsb.border_color = UiKit.BORDER_SOFT
	hsb.border_width_bottom = 1
	hsb.shadow_color = Color(0, 0, 0, 0.40)
	hsb.shadow_size = 6
	hsb.shadow_offset = Vector2(0, 2)
	hsb.content_margin_left = 14
	hsb.content_margin_right = 12
	hsb.content_margin_top = 6
	hsb.content_margin_bottom = 6
	header.add_theme_stylebox_override("panel", hsb)
	parent.add_child(header)
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 10)
	header.add_child(row)

	# 品牌区：3px 主色竖条 + 加粗中文 + 英文副题
	var bar := Panel.new()
	var bar_sb := StyleBoxFlat.new()
	bar_sb.bg_color = UiKit.ACCENT_GREEN
	bar_sb.set_corner_radius_all(2)
	bar_sb.shadow_color = Color(UiKit.ACCENT_GREEN.r, UiKit.ACCENT_GREEN.g, UiKit.ACCENT_GREEN.b, 0.45)
	bar_sb.shadow_size = 4
	bar.add_theme_stylebox_override("panel", bar_sb)
	bar.custom_minimum_size = Vector2(3, 24)
	bar.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	bar.mouse_filter = Control.MOUSE_FILTER_IGNORE
	row.add_child(bar)
	var brand := VBoxContainer.new()
	brand.add_theme_constant_override("separation", -3)
	row.add_child(brand)
	var brand_title := UiKit.bold("具身智能实验室", 17, UiKit.TEXT)
	brand_title.tooltip_text = "Embodied AI Laboratory · 本机 MuJoCo + PyTorch 真机仿真"
	brand.add_child(brand_title)
	brand_subtitle = UiKit.label("EMBODIED AI LABORATORY", 9, UiKit.TEXT_DIM)
	brand.add_child(brand_subtitle)

	row.add_child(_vline(20))
	header_scene = UiKit.label("等待场景", 13, UiKit.TEXT_DIM)
	header_scene.clip_text = true
	header_scene.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	header_scene.custom_minimum_size.x = 180
	row.add_child(header_scene)

	var hspace := Control.new()
	hspace.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	row.add_child(hspace)

	# 回放模式徽章
	header_mode = UiKit.label("回放模式 · 3D 已冻结", 11, UiKit.WARN)
	mode_pill = UiKit.pill(header_mode, Color(UiKit.WARN.r, UiKit.WARN.g, UiKit.WARN.b, 0.55),
		Color(UiKit.WARN.r, UiKit.WARN.g, UiKit.WARN.b, 0.12))
	mode_pill.tooltip_text = "训练回放正在显示历史帧；返回「训练回放」页点击「退出回放」恢复实时仿真"
	mode_pill.visible = AppState.replay_active
	row.add_child(mode_pill)

	# 连接胶囊
	header_dot = UiKit.dot(UiKit.WARN, 7)
	header_conn = UiKit.label("连接中", 12, UiKit.WARN)
	var conn_row := UiKit.hbox([header_dot, header_conn], 6)
	row.add_child(UiKit.pill(conn_row))

	row.add_child(_vline(20))
	pause_btn = UiKit.button("暂停仿真", _toggle_pause)
	pause_btn.tooltip_text = "暂停或继续仿真（空格）"
	row.add_child(pause_btn)
	stop_btn = UiKit.button("停止运动", func(): Api.cmd("robot.stop", {}), UiKit.WARN)
	stop_btn.tooltip_text = "停止当前运动，取消排队的拖动与演示动作"
	row.add_child(stop_btn)
	row.add_child(_vline(20))
	header_medals = _flat_btn("★ —/18", func(): _goto_tab(10), Vector2(70, 24),
		"勋章墙：已获得 / 总数（点击打开）", 11)
	row.add_child(header_medals)
	var guide_hdr := _flat_btn("入门指南", _show_welcome, Vector2(70, 30), "打开新手引导", 13)
	row.add_child(guide_hdr)
	var help_btn := _flat_btn("快捷键", _show_help, Vector2(62, 30), "帮助与快捷键（F1）", 13)
	help_btn.add_theme_font_override("font", UiKit.bold_font())
	help_btn.add_theme_color_override("font_color", UiKit.TEXT)
	row.add_child(help_btn)


# ------------------------------------------------------------- 左侧 3D 区
func _build_left(split: Control) -> void:
	left_margin = MarginContainer.new()
	left_margin.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	left_margin.size_flags_vertical = Control.SIZE_EXPAND_FILL
	left_margin.size_flags_stretch_ratio = 1.25
	left_margin.add_theme_constant_override("margin_left", 8)
	left_margin.add_theme_constant_override("margin_right", 2)
	left_margin.add_theme_constant_override("margin_top", 8)
	left_margin.add_theme_constant_override("margin_bottom", 8)
	split.add_child(left_margin)
	var left := VBoxContainer.new()
	left_pane = left
	left.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	left.size_flags_vertical = Control.SIZE_EXPAND_FILL
	left.custom_minimum_size = Vector2(400, 0)
	left.add_theme_constant_override("separation", 6)
	left_margin.add_child(left)

	# ---- 精简工具条：相机视角 / 演示 / 视图选项
	var toolbar := HFlowContainer.new()
	toolbar.add_theme_constant_override("h_separation", 6)
	toolbar.add_theme_constant_override("v_separation", 4)
	left.add_child(toolbar)
	var cameras := UiKit.hbox([_group_caption("视角")])
	toolbar.add_child(cameras)
	var cam_defs := [
		["环绕", "orbit", "第三人称环绕视角（快捷键 1）：相机绕工件旋转"],
		["俯视", "top", "俯视视角（快捷键 2）：从正上方看工作台"],
		["自由", "free", "自由相机（快捷键 3）：右键拖动转向 + WASD/QE 移动"],
		["腕部", "wrist", "腕部第一人称（快捷键 4）：跟随末端执行器"],
	]
	for d in cam_defs:
		var mode := str(d[1])
		var b: Button = UiKit.button(str(d[0]), func(): _set_cam(mode))
		b.custom_minimum_size = Vector2(54, 30)
		b.tooltip_text = str(d[2])
		_cam_buttons[mode] = b
		cameras.add_child(b)
	var flex0 := Control.new()
	flex0.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	toolbar.add_child(flex0)
	demo_btn = UiKit.button("演示动作", _demo_motion, UiKit.ACCENT)
	demo_btn.custom_minimum_size = Vector2(84, 30)
	demo_btn.tooltip_text = "依次执行 4 组关节动作（约 6 秒），快速确认仿真正在运行"
	labels_check = CheckBox.new()
	labels_check.text = "物体标签"
	labels_check.button_pressed = false
	labels_check.tooltip_text = "在 3D 视图中显示物体名称与颜色标签"
	labels_check.toggled.connect(func(on: bool):
		if lab_view != null:
			lab_view.set_labels_visible(on))
	gi_option = OptionButton.new()
	for gi_label in ["光影·关", "光影·均衡", "光影·高"]:
		gi_option.add_item(gi_label)
	gi_option.selected = 1
	gi_option.custom_minimum_size = Vector2(82, 26)
	gi_option.tooltip_text = "实时全局光照（SDFGI）画质：关/均衡/高"
	gi_option.item_selected.connect(func(idx: int):
		if lab_view != null and lab_view.has_method("set_gi_quality"):
			lab_view.set_gi_quality(idx))
	toolbar.add_child(UiKit.hbox([labels_check, gi_option, demo_btn], 12))

	# ---- 紧凑任务条（默认折叠为单行，点「展开」查看 6 步明细）
	var qv := VBoxContainer.new()
	qv.add_theme_constant_override("separation", 4)
	var qhead := HBoxContainer.new()
	qhead.add_theme_constant_override("separation", 8)
	quest_title = UiKit.bold("新手任务", 13, UiKit.TEXT)
	qhead.add_child(quest_title)
	quest_progress = UiKit.mono("—/—", 13, UiKit.ACCENT_GREEN)
	quest_progress.tooltip_text = "已完成任务 / 总任务"
	qhead.add_child(quest_progress)
	quest_bar = ProgressBar.new()
	quest_bar.show_percentage = false
	quest_bar.max_value = 100.0
	quest_bar.value = 0.0
	quest_bar.custom_minimum_size = Vector2(72, 4)
	quest_bar.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	qhead.add_child(quest_bar)
	quest_next = UiKit.label("正在读取任务进度…", 13, UiKit.TEXT_DIM)
	quest_next.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	quest_next.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	quest_next.clip_text = true
	qhead.add_child(quest_next)
	quest_action = UiKit.button("前往", func(): _goto_tab(_task_tab), UiKit.ACCENT_GREEN)
	quest_action.visible = false
	qhead.add_child(quest_action)
	quest_toggle = _flat_btn("展开", _toggle_quest, Vector2(48, 28), "展开 / 折叠新手任务明细", 12)
	qhead.add_child(quest_toggle)
	qv.add_child(qhead)
	quest_steps = VBoxContainer.new()
	quest_steps.add_theme_constant_override("separation", 2)
	quest_steps.visible = false
	qv.add_child(quest_steps)
	left.add_child(UiKit.panel(qv, 7))

	# ---- 运动横幅卡
	var mrow := HBoxContainer.new()
	mrow.add_theme_constant_override("separation", 8)
	mrow.add_child(UiKit.label("▶", 10, UiKit.ACCENT_GREEN.lightened(0.6)))
	motion_banner = UiKit.label("", 12, UiKit.ACCENT_GREEN.lightened(0.5))
	motion_banner.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	motion_banner.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	motion_banner.clip_text = true
	mrow.add_child(motion_banner)
	motion_pct = UiKit.mono("", 11, UiKit.ACCENT_GREEN.lightened(0.6))
	mrow.add_child(motion_pct)
	motion_card = UiKit.tinted_panel(mrow, UiKit.ACCENT_GREEN, 6)
	motion_card.visible = false
	left.add_child(motion_card)

	# ---- 3D 视图（画框 + 勋章浮动 Toast）
	var frame := PanelContainer.new()
	frame.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	frame.size_flags_vertical = Control.SIZE_EXPAND_FILL
	frame.add_theme_stylebox_override("panel",
		UiKit.flat(Color("#06090e"), UiKit.BORDER, 8, 1, Vector4(1, 1, 1, 1)))
	left.add_child(frame)
	var overlay := Control.new()
	overlay.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	overlay.size_flags_vertical = Control.SIZE_EXPAND_FILL
	frame.add_child(overlay)
	view_container = SubViewportContainer.new()
	view_container.stretch = true
	view_container.set_anchors_preset(Control.PRESET_FULL_RECT)
	view_container.mouse_filter = Control.MOUSE_FILTER_STOP
	overlay.add_child(view_container)
	viewport = SubViewport.new()
	viewport.own_world_3d = true
	viewport.handle_input_locally = false
	viewport.msaa_3d = Viewport.MSAA_4X
	viewport.screen_space_aa = Viewport.SCREEN_SPACE_AA_FXAA
	viewport.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	view_container.add_child(viewport)
	lab_view = preload("res://lab_view.gd").new()
	lab_view.name = "LabView"
	viewport.add_child(lab_view)
	_sync_cam_button("orbit")
	view_container.gui_input.connect(lab_view.handle_viewport_input)
	if gi_option != null and lab_view.has_method("gi_quality"):
		gi_option.selected = lab_view.gi_quality()

	# 勋章解锁浮动通知（3D 视口左下角）
	_toast_label = UiKit.label("", 12, Color("#ecfdf5"))
	_toast_label.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_toast_label.custom_minimum_size = Vector2(260, 0)
	_toast_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	var toast_star := UiKit.label("★", 14, UiKit.ACCENT_GREEN)
	toast_star.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	var toast_row := UiKit.hbox([toast_star, _toast_label], 8)
	toast_row.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_toast_card = UiKit.tinted_panel(toast_row, UiKit.ACCENT_GREEN, 10)
	_toast_card.anchor_left = 0.0
	_toast_card.anchor_right = 0.0
	_toast_card.anchor_top = 1.0
	_toast_card.anchor_bottom = 1.0
	_toast_card.offset_left = 14
	_toast_card.offset_right = 340
	_toast_card.offset_top = -78
	_toast_card.offset_bottom = -14
	_toast_card.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_toast_card.visible = false
	overlay.add_child(_toast_card)


# ------------------------------------------------------------- 右侧控制台
func _build_right(split: Control) -> void:
	var margin := MarginContainer.new()
	margin.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	margin.size_flags_vertical = Control.SIZE_EXPAND_FILL
	margin.size_flags_stretch_ratio = 1.05
	margin.add_theme_constant_override("margin_left", 2)
	margin.add_theme_constant_override("margin_right", 8)
	margin.add_theme_constant_override("margin_top", 8)
	margin.add_theme_constant_override("margin_bottom", 8)
	split.add_child(margin)
	var right := VBoxContainer.new()
	right_pane = right
	right.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	right.size_flags_vertical = Control.SIZE_EXPAND_FILL
	right.custom_minimum_size = Vector2(460, 0)
	right.add_theme_constant_override("separation", 6)
	margin.add_child(right)

	# 换行胶囊页签栏（彻底解决单行 11 页签裁切或滚动遮挡问题）
	var nav_bar := PanelContainer.new()
	nav_bar.add_theme_stylebox_override("panel",
		UiKit.flat(UiKit.BG_PANEL, UiKit.BORDER, 8, 1, Vector4(8, 6, 8, 6)))
	right.add_child(nav_bar)
	_tab_bar_box = HFlowContainer.new()
	_tab_bar_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_tab_bar_box.add_theme_constant_override("h_separation", 4)
	_tab_bar_box.add_theme_constant_override("v_separation", 4)
	nav_bar.add_child(_tab_bar_box)

	tab_container = TabContainer.new()
	tab_container.tabs_visible = false
	tab_container.size_flags_vertical = Control.SIZE_EXPAND_FILL
	tab_container.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	right.add_child(tab_container)
	_build_tabs()


func _build_tabs() -> void:
	_tab_buttons.clear()
	for i in TAB_DEFS.size():
		var def: Dictionary = TAB_DEFS[i]
		var path := str(def["script"])
		var node: Control
		if ResourceLoader.exists(path):
			var script: Script = load(path)
			node = script.new() as Control
			if node == null:
				var v0 := VBoxContainer.new()
				v0.add_child(UiKit.label("标签页脚本类型错误：%s" % path))
				node = v0
		else:
			var v := VBoxContainer.new()
			v.add_child(UiKit.empty_state("◇", "该模块界面尚未生成",
				"模块脚本 %s 不存在；后端功能仍可通过 API 使用。" % path, ""))
			node = v
		node.name = str(def["title"]).replace(" ", "_").replace("-", "_")
		var holder := MarginContainer.new()
		holder.name = str(def["title"])
		holder.add_theme_constant_override("margin_left", 2)
		holder.add_theme_constant_override("margin_right", 2)
		holder.add_theme_constant_override("margin_top", 2)
		holder.add_theme_constant_override("margin_bottom", 2)
		node.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		node.size_flags_vertical = Control.SIZE_EXPAND_FILL
		holder.add_child(node)
		tab_container.add_child(holder)
		var title_short := str(def["short"])
		tab_container.set_tab_title(i, title_short)
		var pill_btn := _flat_btn(title_short, func(): _goto_tab(i), Vector2(0, 31),
			"%s · %s" % [str(def["title"]), str(def["desc"])], 14)
		pill_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		_tab_bar_box.add_child(pill_btn)
		_tab_buttons.append(pill_btn)
	_sync_tab_pills(tab_container.current_tab)
	tab_container.tab_changed.connect(_on_tab_changed)


func _sync_tab_pills(active_idx: int) -> void:
	var pad := Vector4(7, 4, 7, 4)
	for i in _tab_buttons.size():
		var b := _tab_buttons[i]
		if i == active_idx:
			var act := UiKit.flat(Color(UiKit.ACCENT_GREEN.r, UiKit.ACCENT_GREEN.g, UiKit.ACCENT_GREEN.b, 0.16),
				Color(UiKit.ACCENT_GREEN.r, UiKit.ACCENT_GREEN.g, UiKit.ACCENT_GREEN.b, 0.65), 6, 1, pad)
			b.add_theme_stylebox_override("normal", act)
			b.add_theme_stylebox_override("hover", act)
			b.add_theme_color_override("font_color", UiKit.ACCENT_GREEN.lightened(0.42))
			b.add_theme_color_override("font_hover_color", Color.WHITE)
			b.add_theme_font_override("font", UiKit.bold_font())
		else:
			var idle := UiKit.flat(Color.TRANSPARENT, Color.TRANSPARENT, 6, 0, pad)
			b.add_theme_stylebox_override("normal", idle)
			b.add_theme_stylebox_override("hover",
				UiKit.flat(Color(1, 1, 1, 0.07), UiKit.BORDER_STRONG, 6, 1, pad))
			b.add_theme_color_override("font_color", UiKit.TEXT_DIM)
			b.add_theme_color_override("font_hover_color", UiKit.TEXT)
			b.remove_theme_font_override("font")


## 页签切换：120 ms 淡入（Tween modulate），不影响任何功能逻辑。
func _on_tab_changed(idx: int) -> void:
	_sync_tab_pills(idx)
	if tab_container == null:
		return
	for i in tab_container.get_tab_count():
		var page := tab_container.get_child(i) as Control
		if page != null:
			page.modulate = Color.WHITE
	if _tab_fade != null and _tab_fade.is_valid():
		_tab_fade.kill()
	var cur := tab_container.get_child(idx) as Control
	if cur == null:
		return
	cur.modulate = Color(1, 1, 1, 0.30)
	_tab_fade = create_tween()
	_tab_fade.tween_property(cur, "modulate", Color(1, 1, 1, 1), 0.12) \
		.set_trans(Tween.TRANS_SINE).set_ease(Tween.EASE_OUT)


# ------------------------------------------------------------- 底部状态栏
func _build_status(parent: Control) -> void:
	var status := PanelContainer.new()
	status.custom_minimum_size = Vector2(0, 28)
	var sb := UiKit.flat(Color("#0a0f16"), Color("#223347"), 0, 1, Vector4(14, 2, 14, 2))
	sb.border_width_top = 1
	sb.shadow_color = Color(0, 0, 0, 0.38)
	sb.shadow_size = 6
	sb.shadow_offset = Vector2(0, -2)
	status.add_theme_stylebox_override("panel", sb)
	parent.add_child(status)
	var srow := HBoxContainer.new()
	srow.add_theme_constant_override("separation", 9)
	status.add_child(srow)

	# 组 2：仿真
	status_sim = UiKit.label("仿真 —", 11, UiKit.TEXT_DIM)
	status_sim.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	status_sim.clip_text = true
	status_sim.custom_minimum_size = Vector2(310, 0)
	srow.add_child(status_sim)
	srow.add_child(_sep_dot())
	# 组 3：性能（FPS 用等宽数字 + 后端内存/线程，更弱一级）
	status_fps = UiKit.mono("FPS —", 11, UiKit.TEXT_DIM)
	srow.add_child(status_fps)
	perf_label = UiKit.mono("", 11, UiKit.TEXT_MUTED)
	srow.add_child(perf_label)
	# 组 4：操作提示（右对齐，长文本省略，悬浮看全文）
	status_help = UiKit.label("空格 暂停 / 继续    G 夹爪    R 重置    方向键 点动    F1 帮助", 12, UiKit.TEXT_DIM)
	status_help.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	status_help.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	status_help.clip_text = true
	status_help.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	status_help.tooltip_text = status_help.text
	srow.add_child(status_help)


## 宽度断点：窄窗口下缩小左右栏下限、压缩状态栏；
## 页签自动换行，避免 11 个页签被裁切后无法访问。
func _apply_responsive_layout() -> void:
	if left_pane == null or right_pane == null:
		return
	var w := size.x
	var narrow := w < 980.0
	var compact := w < 1250.0
	left_pane.custom_minimum_size.x = 300.0 if narrow else (400.0 if compact else 460.0)
	right_pane.custom_minimum_size.x = 360.0 if narrow else (460.0 if compact else 520.0)
	if left_margin != null:
		left_margin.size_flags_stretch_ratio = 1.0 if compact else 1.25
	if right_pane.get_parent() is MarginContainer:
		(right_pane.get_parent() as MarginContainer).size_flags_stretch_ratio = 1.2 if compact else 1.05
	if status_help != null:
		status_help.visible = w >= 1080.0
	if status_sim != null:
		status_sim.custom_minimum_size.x = 190.0 if compact else 310.0
	if brand_subtitle != null:
		brand_subtitle.visible = w >= 900.0


# ================================================================== 构造小工具
func _vline(height: int) -> Control:
	# 用 1px 亮一点的竖线做工具条分组分隔（VSeparator 的描边太暗，看不清）
	var c := ColorRect.new()
	c.color = Color("#2e3d4f")
	c.custom_minimum_size = Vector2(1, height)
	c.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	c.mouse_filter = Control.MOUSE_FILTER_IGNORE
	return c


func _dot_style(c: Color) -> StyleBoxFlat:
	var sb := StyleBoxFlat.new()
	sb.bg_color = c
	sb.set_corner_radius_all(4)
	return sb


func _sep_dot() -> Label:
	var l := UiKit.label("·", 10, UiKit.TEXT_MUTED)
	l.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	return l


func _group_caption(text: String) -> Label:
	var l := UiKit.label(text, 13, UiKit.TEXT_DIM)
	l.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	return l


## 低调的扁平按钮（页眉 / 流程条 / 状态卡里的小按钮），带 tooltip。
func _flat_btn(text: String, cb: Callable, min_size: Vector2, tip_text: String,
		font_size: int = 11) -> Button:
	var b := Button.new()
	b.text = text
	b.theme = UiKit.make_theme()
	b.custom_minimum_size = min_size
	b.tooltip_text = tip_text
	b.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	b.add_theme_font_size_override("font_size", font_size)
	b.add_theme_stylebox_override("normal",
		UiKit.flat(Color(1, 1, 1, 0.02), UiKit.BORDER_SOFT, 6, 1, Vector4(8, 2, 8, 2)))
	b.add_theme_stylebox_override("hover",
		UiKit.flat(Color(1, 1, 1, 0.07), Color("#3a4d63"), 6, 1, Vector4(8, 2, 8, 2)))
	b.add_theme_stylebox_override("pressed",
		UiKit.flat(Color(UiKit.ACCENT.r, UiKit.ACCENT.g, UiKit.ACCENT.b, 0.22),
			Color(UiKit.ACCENT.r, UiKit.ACCENT.g, UiKit.ACCENT.b, 0.75), 6, 1,
			Vector4(8, 2, 8, 2)))
	b.add_theme_color_override("font_color", UiKit.TEXT_DIM)
	b.add_theme_color_override("font_hover_color", UiKit.TEXT)
	b.add_theme_color_override("font_pressed_color", Color.WHITE)
	b.pressed.connect(cb)
	return b


func _goto_tab(idx: int) -> void:
	if tab_container != null and idx >= 0 and idx < tab_container.get_tab_count():
		tab_container.current_tab = idx
		_sync_tab_pills(idx)


# ================================================================== 事件
func _on_model(model: Dictionary) -> void:
	if lab_view != null and model.has("display"):
		lab_view.build(model.get("display", {}), model.get("scene", {}))
	var sc: Dictionary = model.get("scene", {})
	if header_scene != null:
		header_scene.text = "场景 %s · %d 物体" % [str(sc.get("name", "—")),
			int((sc.get("objects", []) as Array).size())]
	var ids: Array[String] = []
	for o in sc.get("objects", []):
		ids.append(str(o.get("object_id", o.get("id", ""))))
	_last_object_ids = ",".join(ids)


## 场景物体集合变化后重新拉取显示几何并重建 3D 网格（避免残影）。
func _refresh_display_model() -> void:
	if _display_refreshing or lab_view == null:
		return
	_display_refreshing = true
	var r: Dictionary = await Api.get_json("/api/robot/model")
	_display_refreshing = false
	if not r.has("display"):
		return
	AppState.model = r
	AppState.scene = r.get("scene", {})
	lab_view.build(r.get("display", {}), AppState.scene)
	if header_scene != null:
		header_scene.text = "场景 %s · %d 物体" % [str(AppState.scene.get("name", "—")),
			int((AppState.scene.get("objects", []) as Array).size())]


func _on_state(state: Dictionary) -> void:
	if lab_view != null and lab_view.has_method("apply_state") and not AppState.replay_active:
		lab_view.apply_state(state)
	# 场景被重建（增删物体/切换预设）时，后端不会主动推送新几何：
	# 这里对比物体 id 集合，一旦变化就重新拉取 /api/robot/model 并重建显示网格，
	# 避免已删除物体的网格残留在 3D 视图里。
	var ids: Array[String] = []
	for o in state.get("objects", []):
		ids.append(str(o.get("id", "")))
	var key := ",".join(ids)
	if key != _last_object_ids:
		_last_object_ids = key
		_refresh_display_model()
	var sim_time := float(state.get("sim_time", 0.0))
	var paused: bool = bool(state.get("paused", false))
	pause_btn.text = "继续仿真" if paused else "暂停仿真"
	var motion: Dictionary = state.get("motion", {})
	var motion_txt := ""
	if bool(motion.get("active", false)):
		motion_txt = "  运动: %s %.0f%%" % [str(motion.get("label", "")), float(motion.get("progress", 0)) * 100.0]
	status_sim.text = "仿真 %.1fs %s%s" % [sim_time, "（已暂停）" if paused else "", motion_txt]
	var coll := int((state.get("collision", {}) as Dictionary).get("count", 0))
	if coll > 0:
		status_sim.text += "  碰撞 %d" % coll
		status_sim.add_theme_color_override("font_color", UiKit.WARN)
	else:
		status_sim.add_theme_color_override("font_color", UiKit.TEXT_DIM)
	# 运动横幅卡：与新手任务卡同一套卡片样式
	if motion_card != null:
		if bool(motion.get("active", false)):
			motion_banner.text = "正在运动：%s" % str(motion.get("label", ""))
			motion_pct.text = "%d%%" % int(float(motion.get("progress", 0.0)) * 100.0)
			motion_card.visible = true
		else:
			motion_card.visible = false


func _on_replay_frame(frame: Dictionary) -> void:
	if lab_view == null:
		return
	var pseudo := {
		"bodies": frame.get("bodies", []),
		"tcp": frame.get("tcp", {}),
		"objects": frame.get("objects", []),
	}
	lab_view.apply_state(pseudo)


func _on_connection(_connected: bool) -> void:
	demo_btn.disabled = not _connected
	pause_btn.disabled = not _connected
	stop_btn.disabled = not _connected
	if not _connected:
		motion_card.hide()
		status_sim.text = "等待仿真连接…"
	_sync_conn(true)


## 回放模式是全局状态：3D 视图冻结时，任何页签都能在页眉看到提示。
func _on_replay_mode(active: bool) -> void:
	if mode_pill != null:
		mode_pill.visible = active


## 连接状态统一刷新：状态点 + 文字 + tooltip（只在状态变化时动，避免每帧重绘）。
func _sync_conn(force: bool = false) -> void:
	if header_conn == null:
		return
	var connected: bool = Api.connected
	var why: String = Api.last_error
	var ver: String = Api.protocol_version
	if not force and _conn_init and connected == _conn_connected and why == _conn_error and ver == _conn_ver:
		return
	_conn_init = true
	_conn_connected = connected
	_conn_error = why
	_conn_ver = ver
	var color := UiKit.ACCENT_GREEN if connected else UiKit.ERROR
	if header_dot != null:
		header_dot.add_theme_stylebox_override("panel", _dot_style(color))
	header_conn.text = "已连接" if connected else "重连中…"
	header_conn.add_theme_color_override("font_color", color)
	header_conn.tooltip_text = ("WebSocket %s · 协议 %s" % [Api.ws_url, ver] if connected
		else (why if why != "" else "正在连接后端…"))


func _process(delta: float) -> void:
	_fps_accum += delta
	_fps_frames += 1
	if _fps_accum >= 1.0:
		_fps = _fps_frames / _fps_accum
		_fps_accum = 0.0
		_fps_frames = 0
		var low := _fps < 28.0
		var fps_i := int(round(_fps))
		if status_fps != null:
			status_fps.text = "FPS %d" % fps_i
			status_fps.add_theme_color_override("font_color",
				UiKit.WARN if low else UiKit.TEXT_MUTED)
	_perf_poll_accum += delta
	if _perf_poll_accum >= 5.0:
		_perf_poll_accum = 0.0
		_refresh_perf()
	_sync_conn()
	_quest_time += delta
	if _quest_time >= 3.0:
		_quest_time = 0.0
		_refresh_quest()
	if _shot_path != "":
		_shot_time += delta
		if _shot_time >= _shot_delay:
			var img := get_viewport().get_texture().get_image()
			var err := img.save_png(_shot_path)
			print("EAI_SHOT saved=%s err=%d" % [_shot_path, err])
			get_tree().quit()
	if _perf_path != "" and _perf_file != null:
		_perf_elapsed += delta
		if _perf_elapsed >= _perf_next:
			_perf_next += 1.0
			var states: int = Api.state_count
			var state_hz: float = float(states - _perf_last_states)
			_perf_last_states = states
			var fps_now: float = float(Performance.get_monitor(Performance.TIME_FPS))
			var draw_calls: int = int(Performance.get_monitor(Performance.RENDER_TOTAL_DRAW_CALLS_IN_FRAME))
			var objs: int = int(Performance.get_monitor(Performance.RENDER_TOTAL_OBJECTS_IN_FRAME))
			var prims: int = int(Performance.get_monitor(Performance.RENDER_TOTAL_PRIMITIVES_IN_FRAME))
			var mem_mb: float = float(OS.get_static_memory_usage()) / 1048576.0
			_perf_file.store_line("%.1f,%.1f,%.1f,%d,%d,%d,%.1f" % [
				_perf_elapsed, fps_now, state_hz, draw_calls, objs, prims, mem_mb])
			_perf_file.flush()
			if _perf_limit > 0.0 and _perf_elapsed >= _perf_limit:
				_perf_file.close()
				print("EAI_PERF done: %s" % _perf_path)
				get_tree().quit()


func _refresh_perf() -> void:
	var r: Dictionary = await Api.get_json("/api/perf")
	var res: Dictionary = {}
	if r.has("memory_mb") or r.has("threads") or r.has("control_hz"):
		res = r
	elif bool(r.get("ok", false)) and typeof(r.get("result")) == TYPE_DICTIONARY:
		res = r.get("result", {})
	else:
		return
	if perf_label != null and res.has("memory_mb"):
		perf_label.text = "后端 %.0f MB · %d 线程" % [float(res.get("memory_mb", 0.0)),
			int(res.get("threads", 0))]


func _on_medal_toast(entry: Dictionary) -> void:
	if _toast_card == null or _toast_label == null:
		return
	var mname := str(entry.get("name", "新勋章"))
	var desc := str(entry.get("description", ""))
	_toast_label.text = "获得勋章：%s\n%s" % [mname, desc] if desc != "" else "获得勋章：%s" % mname
	_toast_card.modulate = Color(1, 1, 1, 0.0)
	_toast_card.visible = true
	if _toast_tween != null and _toast_tween.is_valid():
		_toast_tween.kill()
	_toast_tween = create_tween()
	_toast_tween.tween_property(_toast_card, "modulate:a", 1.0, 0.18)
	_toast_tween.tween_interval(4.5)
	_toast_tween.tween_property(_toast_card, "modulate:a", 0.0, 0.35)
	_toast_tween.tween_callback(func(): _toast_card.visible = false)


# ================================================================== 新手任务
func _toggle_quest() -> void:
	_quest_expanded = not _quest_expanded
	quest_steps.visible = _quest_expanded
	quest_toggle.text = "收起" if _quest_expanded else "展开"
	quest_toggle.tooltip_text = "折叠 / 展开新手任务列表"


func _refresh_quest() -> void:
	if not is_inside_tree() or _quest_busy:
		return
	_quest_busy = true
	var r: Dictionary = await Api.get_json("/api/progress")
	_quest_busy = false
	_apply_progress(r)


## 任务进度与勋章共享同一份快照。
func _apply_progress(r: Dictionary) -> void:
	var medals: Dictionary = r.get("medals", {})
	var steps: Array = r.get("steps", [])
	if header_medals != null and medals.has("earned"):
		header_medals.text = "★ %d/%d" % [int(medals.get("earned", 0)),
			int(medals.get("total", 18))]
		header_medals.tooltip_text = "勋章墙：%d / %d 枚已获得（点击打开）" % [
			int(medals.get("earned", 0)), int(medals.get("total", 18))]
	if steps.is_empty():
		quest_progress.text = "—/—"
		quest_bar.value = 0.0
		quest_action.hide()
		quest_next.text = "等待后端连接，任务会自动刷新"
		quest_next.tooltip_text = quest_next.text
		_rebuild_quest_steps([], true)
		return
	var done := 0
	var next_step: Dictionary = {}
	for s in steps:
		if bool((s as Dictionary).get("done", false)):
			done += 1
		elif next_step.is_empty():
			next_step = s
	quest_progress.text = "%d/%d" % [done, steps.size()]
	quest_bar.value = 100.0 * float(done) / float(maxi(1, steps.size()))
	_task_tab = 9 if next_step.is_empty() else int(TASK_TABS.get(next_step.get("key", ""), -1))
	quest_next.text = "全部完成，可以查看实验数据" if next_step.is_empty() else "下一步  %s" % next_step.get("title", "")
	quest_next.tooltip_text = str(next_step.get("hint", quest_next.text))
	quest_action.visible = _task_tab >= 0
	if _task_tab >= 0:
		quest_action.text = "前往%s" % TAB_DEFS[_task_tab]["short"]
		quest_action.tooltip_text = quest_next.tooltip_text
	_rebuild_quest_steps(steps, false)


## 新手任务列表：空状态居中提示；有数据时一行一个任务（✔/○ + 标题 + 提示，长提示省略）。
func _rebuild_quest_steps(steps: Array, is_empty: bool) -> void:
	if quest_steps == null or (_quest_loaded and steps == _quest_snapshot):
		return
	_quest_loaded = true
	_quest_snapshot = steps.duplicate(true)
	for child in quest_steps.get_children():
		child.queue_free()
	if is_empty:
		quest_steps.add_child(UiKit.empty_state("◇", "任务进度加载中",
			"正在读取任务进度", "请检查顶栏连接状态"))
		return
	for s in steps:
		var st: Dictionary = s
		var ok := bool(st.get("done", false))
		var line := HBoxContainer.new()
		line.add_theme_constant_override("separation", 6)
		var mark := UiKit.label("✔" if ok else "○", 11,
			UiKit.ACCENT_GREEN if ok else UiKit.TEXT_MUTED)
		mark.custom_minimum_size = Vector2(14, 0)
		line.add_child(mark)
		var title_txt := str(st.get("title", ""))
		var t := UiKit.label(title_txt, 11, UiKit.TEXT if ok else UiKit.TEXT_DIM)
		t.custom_minimum_size = Vector2(168, 0)
		line.add_child(t)
		var hint_txt := str(st.get("hint", ""))
		var hint := UiKit.label("— " + hint_txt, 10, UiKit.TEXT_MUTED)
		hint.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		hint.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
		hint.clip_text = true
		hint.tooltip_text = "%s\n提示：%s" % [title_txt, hint_txt]
		line.add_child(hint)
		quest_steps.add_child(line)


# ================================================================== 交互
func _set_cam(mode: String) -> void:
	if lab_view != null:
		lab_view.set_camera_mode(mode)
	_sync_cam_button(mode)


## 相机按钮的选中态：当前模式用主色按钮，其余恢复主题默认。
func _sync_cam_button(mode: String) -> void:
	if mode == _cam_active:
		return
	_cam_active = mode
	for k in _cam_buttons.keys():
		var b: Button = _cam_buttons[k]
		if b == null:
			continue
		if str(k) == mode:
			UiKit.tint_button(b, UiKit.ACCENT_GREEN)
		else:
			UiKit.untint_button(b)


## 输入框（含 IDE / 数值 SpinBox）获得焦点时，全局快捷键不得触发机械臂动作。
func _text_input_has_focus() -> bool:
	var focus := get_viewport().gui_get_focus_owner()
	if focus == null and get_tree() != null:
		focus = get_tree().root.gui_get_focus_owner()
	return focus is LineEdit or focus is TextEdit or focus is CodeEdit or focus is SpinBox


func _unhandled_key_input(event: InputEvent) -> void:
	var k := event as InputEventKey
	if k == null or not k.pressed or k.echo:
		return
	if k.ctrl_pressed or k.alt_pressed or k.meta_pressed:
		return
	for ch in get_children():
		if ch is Window and (ch as Window).visible:
			return
	if _text_input_has_focus():
		return
	match k.keycode:
		KEY_1: _set_cam("orbit")
		KEY_2: _set_cam("top")
		KEY_3: _set_cam("free")
		KEY_4: _set_cam("wrist")
		KEY_G: _toggle_gripper()
		KEY_SPACE: _toggle_pause()
		KEY_R: _reset_sim()
		KEY_UP: _jog_tcp(Vector3(0.01, 0, 0))
		KEY_DOWN: _jog_tcp(Vector3(-0.01, 0, 0))
		KEY_LEFT: _jog_tcp(Vector3(0, 0.01, 0))
		KEY_RIGHT: _jog_tcp(Vector3(0, -0.01, 0))
		KEY_PAGEUP: _jog_tcp(Vector3(0, 0, 0.01))
		KEY_PAGEDOWN: _jog_tcp(Vector3(0, 0, -0.01))
		KEY_BRACKETLEFT: _jog_joint(0, -2.0)
		KEY_BRACKETRIGHT: _jog_joint(0, 2.0)
		KEY_F1: _show_help()
		_:
			return
	get_viewport().set_input_as_handled()


func _cancel_demo() -> void:
	_demo_generation += 1
	_demo_running = false
	demo_btn.text = "演示动作"
	demo_btn.tooltip_text = "依次演示 4 组关节动作，约 6 秒"
	UiKit.tint_button(demo_btn, UiKit.ACCENT)


func _demo_motion() -> void:
	if _demo_running:
		Api.cmd("robot.stop", {})
		return
	if not Api.connected:
		return
	Api.motion_interrupted.emit()
	var generation := _demo_generation
	_demo_running = true
	demo_btn.text = "停止演示"
	demo_btn.tooltip_text = "停止运动并取消后续演示动作"
	UiKit.tint_button(demo_btn, UiKit.WARN)
	var poses: Array = [
		[0.0, 0.9, 2.0, 0.0, 0.24, 0.0],
		[0.55, 0.75, 1.85, 0.35, 0.45, 0.5],
		[-0.55, 1.05, 2.1, -0.35, 0.15, -0.5],
		[0.0, 0.9, 2.0, 0.0, 0.24, 0.0],
	]
	for q in poses:
		if generation != _demo_generation:
			return
		Api.cmd("robot.move_j", {"q": q, "speed": 1.6})
		await get_tree().create_timer(1.5).timeout
	if generation == _demo_generation:
		_cancel_demo()


func _show_welcome() -> void:
	UiKit.notice(self, "欢迎来到具身智能实验室", "\n".join([
		"这是一台真正在运行的六轴机械臂仿真：所有动作、图像和训练数据都来自本机 MuJoCo 与 PyTorch。",
		"",
		"第一步：在「控制」页拖动 J1–J6 滑块，观察左侧机械臂。关闭实时控制后，点「应用全部关节」执行。",
		"第二步：到「视觉」页点「抓取 RGB-D 图像」，再选颜色/形状点「视觉引导抓取」。",
		"第三步：到「示教」页录一段动作，再在「训练」页训练行为克隆模型。",
		"",
		"点击新手任务旁的「前往」打开对应页面。随时可在顶栏暂停仿真或停止运动。",
	]), "开始实验", Vector2i(640, 320))


func _show_help() -> void:
	UiKit.notice(self, "快捷键与操作说明", "\n".join([
		"视角：1 第三人称环绕 · 2 俯视 · 3 自由 · 4 腕部第一人称",
		"鼠标：右键拖动旋转（自由视角下为转向）· 滚轮缩放",
		"机械臂：方向键 = 末端 x/y 点动 10 mm · PageUp/PageDown = z 点动 10 mm",
		"         [ ] = J1 点动 ±2° · G = 夹爪开合",
		"仿真：空格 = 暂停/恢复 · R = 重置",
		"", "在输入框中编辑文字和数值时，机械臂快捷键会暂停响应。",
	]), "知道了", Vector2i(560, 300))


func _toggle_gripper() -> void:
	var opening := AppState.gripper_opening()
	var action := "close" if opening > 0.01 else "open"
	Api.cmd("robot.gripper", {"action": action})


func _toggle_pause() -> void:
	var paused: bool = bool(AppState.state.get("paused", false))
	Api.cmd("sim.pause", {"paused": not paused})


func _reset_sim() -> void:
	Api.cmd("sim.reset", {})


func _jog_tcp(delta_mj: Vector3) -> void:
	var p := AppState.tcp_pos()
	var target := p + delta_mj
	Api.cmd("robot.move_l", {"position": [target.x, target.y, target.z], "speed": 0.05})


func _jog_joint(index: int, delta_deg: float) -> void:
	var js: Array = AppState.joints()
	if js.size() <= index:
		return
	var q: Array = []
	for j in js:
		q.append(float(j.get("pos", 0.0)))
	q[index] = float(q[index]) + deg_to_rad(delta_deg)
	Api.cmd("robot.move_j", {"q": q, "speed": 0.6})


# ================================================================== 自检
## EAI_UI_DEBUG=1：打印 11 个胶囊页签的布局与裁剪检查结果。
func _ui_debug() -> void:
	await get_tree().process_frame
	await get_tree().process_frame
	if tab_container == null:
		return
	var count := tab_container.get_tab_count()
	var bar_w := _tab_bar_box.size.x if _tab_bar_box != null else tab_container.size.x
	print("EAI_UI_DEBUG tab_count=%d right_size=%s bar_width=%.1f" % [
		count, str(tab_container.size), bar_w])
	var any_clipped := false
	for i in _tab_buttons.size():
		var b := _tab_buttons[i]
		var clipped := b.position.x + b.size.x > bar_w + 1.0
		if clipped:
			any_clipped = true
		print("EAI_UI_DEBUG tab%d title=%s pos=%s size=%s clipped=%s" % [
			i, b.text, str(b.position), str(b.size), str(clipped)])
	print("EAI_UI_DEBUG all_tabs_fit=%s" % str(not any_clipped))
	var first_page := tab_container.get_child(0) as Control
	print("EAI_UI_DEBUG page0_size=%s visible=%s" % [str(first_page.size),
		str(first_page.visible)])
