extends Control
## 主界面：左侧 3D 实验室 + 右侧工程控制台（11 个标签页），底部状态栏。
## 界面只显示后端返回的真实状态；所有操作都通过 API 发往 MuJoCo 后端。
##
## 本轮「精修 + 易用性」只改视觉/交互层次，不改任何后端调用与业务逻辑：
##  · 页眉：加粗品牌区（中/英双行）+ 场景 / 连接 / 帧率 / 勋章胶囊分层，右上角「?」帮助（=F1）
##  · 实验流程条：5 步（控制→视觉→示教→训练→评测），数据复用现有 /api/progress（不新增接口），
##    当前步骤高亮、点击直接切到对应页签，可折叠
##  · 左侧 3D 区：工具条按「视角 / 演示 / 说明」分组并用竖向分隔线隔开；相机模式改小徽章；
##    新手任务卡与运动横幅统一为同一套卡片样式（图标 + 标题栏 + 进度）
##  · 底部状态栏（整窗宽）：连接 / 仿真 / 性能 / 提示 四组，用分隔点与颜色层级，长文本省略
##  · 页签栏：序号图标 + 更明显的选中态 + hover；切换时 120 ms 淡入（Tween modulate）

const UiKit = preload("res://ui/ui_kit.gd")
const PipVisionScript = preload("res://ui/pip_vision_overlay.gd")

## 11 个标签页：icon 用 Unicode 序号/符号（不引入外部字体），desc 用于页签 tooltip。
const TAB_DEFS := [
	{"title": "机器人控制", "short": "机器人", "icon": "①",
		"desc": "关节 / 夹爪 / 笛卡尔控制与实时状态", "script": "res://tabs/control_tab.gd"},
	{"title": "运动学", "short": "运动学", "icon": "②",
		"desc": "正运动学 FK 与逆运动学 IK", "script": "res://tabs/kinematics_tab.gd"},
	{"title": "轨迹规划", "short": "规划", "icon": "③",
		"desc": "关节 / 笛卡尔轨迹规划与执行", "script": "res://tabs/planning_tab.gd"},
	{"title": "RGB-D 视觉", "short": "视觉", "icon": "④",
		"desc": "RGB-D 图像、检测与视觉引导抓取", "script": "res://tabs/vision_tab.gd"},
	{"title": "Python IDE", "short": "IDE", "icon": "⑤",
		"desc": "在沙箱里运行 Python 控制脚本", "script": "res://tabs/ide_tab.gd"},
	{"title": "图形化编程", "short": "节点", "icon": "⑥",
		"desc": "节点式图形化编程与执行", "script": "res://tabs/nodes_tab.gd"},
	{"title": "示教系统", "short": "示教", "icon": "⑦",
		"desc": "录制 / 保存 / 回放真实示教轨迹", "script": "res://tabs/demo_tab.gd"},
	{"title": "AI 训练", "short": "训练", "icon": "⑧",
		"desc": "行为克隆训练、loss 曲线与策略推理", "script": "res://tabs/train_tab.gd"},
	{"title": "训练回放", "short": "回放", "icon": "⑨",
		"desc": "逐帧回放训练与推理过程", "script": "res://tabs/replay_tab.gd"},
	{"title": "实验数据", "short": "数据", "icon": "⑩",
		"desc": "实验记录、Benchmark 与数据表", "script": "res://tabs/data_tab.gd"},
	{"title": "勋章墙", "short": "勋章", "icon": "★",
		"desc": "18 枚勋章与达成条件", "script": "res://tabs/medals_tab.gd"},
]

## 实验流程的 5 个阶段：keys 对应 /api/progress 返回的 steps[].key，
## 评测阶段没有独立 step（后端也没有该接口），用同一份 payload 里的 medals 判断。
const FLOW_PHASES := [
	{"name": "控制", "icon": "①", "keys": ["move", "fk"], "tab": 0,
		"tip": "实验流程 1/5 · 控制\n让机械臂动一次、算一次正运动学\n点击切到「机器人控制」页"},
	{"name": "视觉", "icon": "②", "keys": ["detect", "grasp"], "tab": 3,
		"tip": "实验流程 2/5 · 视觉\n识别一个物体并完成一次视觉引导抓取\n点击切到「RGB-D 视觉」页"},
	{"name": "示教", "icon": "③", "keys": ["demo"], "tab": 6,
		"tip": "实验流程 3/5 · 示教\n录一段真实示教并保存\n点击切到「示教系统」页"},
	{"name": "训练", "icon": "④", "keys": ["train"], "tab": 7,
		"tip": "实验流程 4/5 · 训练\n用示教数据训练行为克隆模型\n点击切到「AI 训练」页"},
	{"name": "评测", "icon": "⑤", "keys": [], "tab": 9,
		"tip": "实验流程 5/5 · 评测\n查看实验数据与回放；勋章拿满即完成本阶段\n点击切到「实验数据」页"},
]

var lab_view: Node3D
var viewport: SubViewport
var view_container: SubViewportContainer
var tab_container: TabContainer
var status_conn: Label
var status_sim: Label
var status_fps: Label
var status_cam: Label
var status_help: Label
var perf_label: Label
# 页眉
var header_scene: Label
var header_conn: Label
var header_fps: Label
var header_medals: Button
var header_mode: Label
var mode_pill: PanelContainer
var brand_subtitle: Label
var scene_pill: PanelContainer
var conn_dot: Panel
var header_dot: Panel
# 实验流程条（合并进页眉）
var left_margin: MarginContainer
var left_pane: VBoxContainer
var right_pane: VBoxContainer
var flow_row: HBoxContainer
var flow_sep: Control
var flow_summary: Label
var _flow_buttons: Array[Button] = []
var _flow_states: Array[int] = []
# 折叠式工作区页签栏
var _tab_buttons: Array[Button] = []
var _tab_bar_box: HFlowContainer
# 勋章弹窗 Toast
var _toast_card: PanelContainer
var _toast_label: Label
var _toast_tween: Tween = null
# 新手任务卡
var quest_box: VBoxContainer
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
var debug_menu_btn: MenuButton
var robot_option: OptionButton
var pip_overlay: PanelContainer
var _robot_profiles: Array = []
var _robot_syncing: bool = false
var _debug_flags: Dictionary = {
	"collision_wireframe": false,
	"contacts": false,
	"gizmos": false,
	"trajectory": true,
	"pip": false,
	"interpolation": true,
}
var _env_style: String = "studio"
var _cam_buttons: Dictionary = {}
var _cam_active := ""
var _fps_accum: float = 0.0
var _fps_frames: int = 0
var _fps: float = 0.0
var _fps_low := false
var _shot_path: String = ""
var _shot_delay: float = 5.0
var _shot_time: float = 0.0
var _shot_cam: String = ""
var _perf_path: String = ""
var _perf_limit: float = 0.0
var _perf_elapsed: float = 0.0
var _perf_next: float = 1.0
var _perf_file: FileAccess = null
var _perf_last_states: int = 0
var _local_scene_revision: int = 0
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
	AppState.logs_changed.connect(_on_logs)
	AppState.settings_changed.connect(_on_settings_changed)
	AppState.debug_markers_changed.connect(_on_debug_markers)
	AppState.object_selected.connect(_on_object_selected)
	AppState.replay_frame_requested.connect(_on_replay_frame)
	AppState.replay_mode_changed.connect(_on_replay_mode)
	Api.connection_changed.connect(_on_connection)
	Api.medal_received.connect(_on_medal_toast)
	resized.connect(_apply_responsive_layout)
	_on_connection(Api.connected)
	_on_replay_mode(AppState.replay_active)
	_apply_responsive_layout.call_deferred()
	_refresh_perf.call_deferred()
	_refresh_robots.call_deferred()
	# 补一次：若 hello / model 在 _build_ui 期间就已到达，信号不会重放，
	# 这里按已有 AppState.model 建一次 3D 场景（与 control_tab 的补数据做法一致），
	# 避免偶发的「3D 视图空白」。
	if not AppState.settings.is_empty():
		_on_settings_changed(AppState.settings, false)
	if not AppState.model.is_empty():
		_on_model(AppState.model)
	if not AppState.debug_markers.is_empty():
		_on_debug_markers(AppState.debug_markers)
	# 诊断/验收用：EAI_SHOT=<png 路径> 时延迟若干秒截图并退出；EAI_SHOT_TAB 选择标签页序号
	_shot_path = OS.get_environment("EAI_SHOT")
	if _shot_path != "":
		var tab_env := OS.get_environment("EAI_SHOT_TAB")
		var tab_idx := int(tab_env) if tab_env != "" else 0
		if tab_idx >= 0 and tab_idx < tab_container.get_tab_count():
			tab_container.current_tab = tab_idx
		var cam_env := OS.get_environment("EAI_SHOT_CAM")
		if cam_env != "":
			_shot_cam = cam_env
			if lab_view != null:
				lab_view.set_camera_mode(_shot_cam)  # 只设一次，不必每帧重复
		var delay_env := OS.get_environment("EAI_SHOT_DELAY")
		if delay_env != "":
			_shot_delay = maxf(0.0, float(delay_env))
		_apply_shot_debug_env.call_deferred()
	# 性能采样：EAI_PERF_LOG=<csv 路径> + EAI_PERF_SECONDS=<秒>，用于低配置实测
	_perf_path = OS.get_environment("EAI_PERF_LOG")
	if _perf_path != "":
		_perf_limit = float(OS.get_environment("EAI_PERF_SECONDS")) if OS.get_environment("EAI_PERF_SECONDS") != "" else 20.0
		_perf_file = FileAccess.open(_perf_path, FileAccess.WRITE)
		if _perf_file != null:
			_perf_file.store_line("t_s,fps,state_hz,draw_calls,objects,primitives,mem_mb")
			_perf_file.flush()
	# 首次启动的新手引导（截图/自动化时可用 EAI_NO_WELCOME=1 关闭）
	if OS.get_environment("EAI_NO_WELCOME") == "" and (_shot_path == "" or OS.get_environment("EAI_SHOT_WELCOME") == "1"):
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

	# 内嵌实验流程步进器（宽屏可见，避免第二行顶栏浪费垂直空间）
	flow_sep = _vline(20)
	row.add_child(flow_sep)
	flow_row = HBoxContainer.new()
	flow_row.add_theme_constant_override("separation", 3)
	flow_row.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	row.add_child(flow_row)
	flow_summary = UiKit.mono("0/5", 11, UiKit.ACCENT_GREEN)
	flow_summary.tooltip_text = "已完成实验流程阶段 / 5"
	flow_row.add_child(flow_summary)
	for i in FLOW_PHASES.size():
		var ph: Dictionary = FLOW_PHASES[i]
		if i > 0:
			var arrow := UiKit.label("›", 11, UiKit.TEXT_MUTED)
			arrow.size_flags_vertical = Control.SIZE_SHRINK_CENTER
			flow_row.add_child(arrow)
		var b := _flat_btn("%s %s" % [str(ph.get("icon", "")), str(ph.get("name", ""))],
			func(): _goto_tab(int(ph.get("tab", 0))), Vector2(0, 22), str(ph.get("tip", "")), 11)
		b.size_flags_vertical = Control.SIZE_SHRINK_CENTER
		flow_row.add_child(b)
		_flow_buttons.append(b)

	var hspace := Control.new()
	hspace.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	row.add_child(hspace)

	# 场景胶囊
	header_scene = UiKit.label("场景 —", 11, UiKit.TEXT_DIM)
	scene_pill = UiKit.pill(header_scene)
	scene_pill.tooltip_text = "当前 MuJoCo 场景与物体数量"
	row.add_child(scene_pill)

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

	header_fps = UiKit.mono("FPS —", 11, UiKit.TEXT_MUTED)
	header_fps.tooltip_text = "渲染帧率（Godot 实测）"
	row.add_child(_vline(16))
	row.add_child(header_fps)
	header_medals = _flat_btn("★ —/18", func(): _goto_tab(10), Vector2(70, 24),
		"勋章墙：已获得 / 总数（点击打开）", 11)
	row.add_child(header_medals)
	var guide_hdr := _flat_btn("引导", _show_welcome, Vector2(44, 24), "打开新手引导", 11)
	row.add_child(guide_hdr)
	var help_btn := _flat_btn("?", _show_help, Vector2(26, 26), "帮助与快捷键（F1）", 13)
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
	var toolbar := HBoxContainer.new()
	toolbar.add_theme_constant_override("separation", 6)
	left.add_child(toolbar)
	toolbar.add_child(_group_caption("视角"))
	var cam_defs := [
		["环绕", "orbit", "第三人称环绕视角（快捷键 1）：相机绕工件旋转"],
		["俯视", "top", "俯视视角（快捷键 2）：从正上方看工作台"],
		["自由", "free", "自由相机（快捷键 3）：右键拖动转向 + WASD/QE 移动"],
		["腕部", "wrist", "腕部第一人称（快捷键 4）：跟随末端执行器"],
	]
	for d in cam_defs:
		var mode := str(d[1])
		var b: Button = UiKit.button(str(d[0]), func(): _set_cam(mode))
		b.custom_minimum_size = Vector2(48, 26)
		b.add_theme_font_size_override("font_size", 11)
		b.tooltip_text = str(d[2])
		_cam_buttons[mode] = b
		toolbar.add_child(b)
	status_cam = UiKit.label("第三人称环绕", 11, UiKit.TEXT_DIM)
	var cam_row := UiKit.hbox([UiKit.dot(UiKit.ACCENT_GREEN, 6), status_cam], 6)
	var cam_pill := UiKit.pill(cam_row)
	cam_pill.tooltip_text = "当前相机模式（快捷键 1–4 切换）"
	toolbar.add_child(cam_pill)
	toolbar.add_child(_vline(18))
	var demo_btn: Button = UiKit.button("演示动作", _demo_motion, UiKit.ACCENT)
	demo_btn.custom_minimum_size = Vector2(74, 26)
	demo_btn.add_theme_font_size_override("font_size", 11)
	demo_btn.tooltip_text = "依次执行 4 组关节动作（约 6 秒），快速确认仿真正在运行"
	toolbar.add_child(demo_btn)
	toolbar.add_child(_vline(18))
	labels_check = CheckBox.new()
	labels_check.text = "物体标签"
	labels_check.button_pressed = false
	labels_check.add_theme_font_size_override("font_size", 11)
	labels_check.tooltip_text = "在 3D 视图中显示物体名称与颜色标签"
	labels_check.toggled.connect(func(on: bool):
		if lab_view != null:
			lab_view.set_labels_visible(on))
	toolbar.add_child(labels_check)
	gi_option = OptionButton.new()
	for q_label in ["画质·极速", "画质·均衡", "画质·真实", "画质·影视"]:
		gi_option.add_item(q_label)
	gi_option.selected = 1
	gi_option.add_theme_font_size_override("font_size", 11)
	gi_option.custom_minimum_size = Vector2(88, 26)
	gi_option.tooltip_text = "统一 3D 渲染画质预设（抗锯齿 / 阴影 / SSAO / SDFGI / SSR）"
	gi_option.item_selected.connect(func(idx: int):
		if lab_view != null and lab_view.has_method("set_quality_preset"):
			lab_view.set_quality_preset(idx, true))
	toolbar.add_child(gi_option)

	debug_menu_btn = MenuButton.new()
	debug_menu_btn.text = "视图调试 ▾"
	debug_menu_btn.theme = UiKit.make_theme()
	debug_menu_btn.flat = false
	debug_menu_btn.add_theme_font_size_override("font_size", 11)
	debug_menu_btn.custom_minimum_size = Vector2(84, 26)
	debug_menu_btn.tooltip_text = "碰撞线框 / 接触力矢量 / 三轴 Gizmo / 规划轨迹 / MuJoCo 画中画 / 环境风格"
	_build_debug_menu(debug_menu_btn.get_popup())
	toolbar.add_child(debug_menu_btn)

	robot_option = OptionButton.new()
	robot_option.add_theme_font_size_override("font_size", 11)
	robot_option.custom_minimum_size = Vector2(104, 26)
	robot_option.tooltip_text = "在线热切换机器人物理模型（内置 EAI-A6 或 SimulationModels/robots 外部 MJCF/URDF）"
	robot_option.add_item("EAI-A6 (6DOF)")
	robot_option.set_item_metadata(0, "eai_a6")
	robot_option.item_selected.connect(_on_robot_selected)
	toolbar.add_child(robot_option)

	var flex0 := Control.new()
	flex0.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	toolbar.add_child(flex0)

	# ---- 紧凑任务条（默认折叠为单行，点「展开」查看 6 步明细）
	var qv := VBoxContainer.new()
	qv.add_theme_constant_override("separation", 4)
	var qhead := HBoxContainer.new()
	qhead.add_theme_constant_override("separation", 8)
	qhead.add_child(UiKit.label("◆", 11, UiKit.ACCENT_GREEN))
	quest_title = UiKit.bold("新手任务", 12, UiKit.TEXT)
	qhead.add_child(quest_title)
	quest_progress = UiKit.mono("0/6", 11, UiKit.ACCENT_GREEN)
	quest_progress.tooltip_text = "已完成任务 / 总任务"
	qhead.add_child(quest_progress)
	quest_bar = ProgressBar.new()
	quest_bar.show_percentage = false
	quest_bar.max_value = 100.0
	quest_bar.value = 0.0
	quest_bar.custom_minimum_size = Vector2(72, 4)
	quest_bar.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	qhead.add_child(quest_bar)
	quest_next = UiKit.label("正在读取任务进度…", 11, UiKit.TEXT_DIM)
	quest_next.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	quest_next.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	quest_next.clip_text = true
	qhead.add_child(quest_next)
	quest_toggle = _flat_btn("展开", _toggle_quest, Vector2(44, 22), "展开 / 折叠新手任务明细", 10)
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
	viewport.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	view_container.add_child(viewport)
	lab_view = preload("res://lab_view.gd").new()
	lab_view.name = "LabView"
	viewport.add_child(lab_view)
	_sync_cam_button("orbit")
	view_container.gui_input.connect(func(ev: InputEvent):
		if lab_view != null:
			lab_view.handle_viewport_input(ev, view_container.size))
	if lab_view.has_signal("cameras_changed"):
		lab_view.cameras_changed.connect(func(names: Array):
			if pip_overlay != null and pip_overlay.has_method("set_cameras"):
				pip_overlay.set_cameras(names))
	if gi_option != null and lab_view.has_method("quality_preset"):
		gi_option.selected = lab_view.quality_preset()

	# PiP MuJoCo 实时离屏相机画中画（3D 视口右上角，默认隐藏，由视图调试菜单开关）
	pip_overlay = PipVisionScript.new()
	pip_overlay.name = "PipVisionOverlay"
	pip_overlay.anchor_left = 1.0
	pip_overlay.anchor_right = 1.0
	pip_overlay.anchor_top = 0.0
	pip_overlay.anchor_bottom = 0.0
	pip_overlay.offset_left = -268
	pip_overlay.offset_right = -10
	pip_overlay.offset_top = 10
	pip_overlay.offset_bottom = 228
	overlay.add_child(pip_overlay)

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
		var title_short := "%s %s" % [str(def.get("icon", "")), str(def.get("short", def["title"]))]
		tab_container.set_tab_title(i, title_short)
		var pill_btn := _flat_btn(title_short, func(): _goto_tab(i), Vector2(0, 26),
			"%s %s · %s" % [str(def.get("icon", "")), str(def["title"]), str(def.get("desc", ""))], 12)
		_tab_bar_box.add_child(pill_btn)
		_tab_buttons.append(pill_btn)
	_sync_tab_pills(tab_container.current_tab)
	tab_container.tab_changed.connect(_on_tab_changed)


func _sync_tab_pills(active_idx: int) -> void:
	var pad := Vector4(9, 3, 9, 3)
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
			var idle := UiKit.flat(Color(1, 1, 1, 0.025), UiKit.BORDER_SOFT, 6, 1, pad)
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

	# 组 1：连接（状态点 + 文字）
	conn_dot = UiKit.dot(UiKit.ERROR, 7)
	status_conn = UiKit.label("未连接", 11, UiKit.ERROR)
	status_conn.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	status_conn.clip_text = true
	# 注意：clip_text 的 Label 最小宽度为 0，必须给固定宽度，否则会被 HBox 压成空
	status_conn.custom_minimum_size = Vector2(158, 0)
	srow.add_child(conn_dot)
	srow.add_child(status_conn)
	srow.add_child(_sep_dot())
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
	status_help = UiKit.label("快捷键：空格暂停 · G 夹爪 · R 重置 · 方向键点动 · F1 帮助", 10, UiKit.TEXT_MUTED)
	status_help.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	status_help.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	status_help.clip_text = true
	status_help.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	status_help.tooltip_text = status_help.text
	srow.add_child(status_help)


## 宽度断点：窄窗口下缩小左右栏下限、压缩状态栏并折叠流程条；
## 页签始终保留滚动能力，避免 11 个页签被裁切后无法访问。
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
	if status_conn != null:
		status_conn.custom_minimum_size.x = 112.0 if compact else 158.0
	if status_sim != null:
		status_sim.custom_minimum_size.x = 190.0 if compact else 310.0
	if brand_subtitle != null:
		brand_subtitle.visible = w >= 900.0
	if scene_pill != null:
		scene_pill.visible = w >= 820.0
	if flow_row != null:
		flow_row.visible = w >= 1260.0
	if flow_sep != null:
		flow_sep.visible = w >= 1260.0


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
	var l := UiKit.label(text, 10, UiKit.TEXT_MUTED)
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
	b.add_theme_stylebox_override("focus", StyleBoxEmpty.new())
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
	var disp: Dictionary = model.get("display", {})
	var sc: Dictionary = model.get("scene", {})
	var rev := int(model.get("scene_revision", disp.get("scene_revision", 0)))
	if rev > 0:
		_local_scene_revision = rev
	if lab_view != null and model.has("display"):
		lab_view.build(disp, sc)
	if header_scene != null:
		var prof := str((model.get("robot", {}) as Dictionary).get("profile_id", disp.get("robot_profile", "")))
		var prof_tag := (" · %s" % prof) if prof != "" else ""
		header_scene.text = "场景 %s · %d 物体%s" % [str(sc.get("name", "—")),
			int((sc.get("objects", []) as Array).size()), prof_tag]
		_sync_robot_dropdown(prof)


func _on_debug_markers(markers: Dictionary) -> void:
	if lab_view != null and lab_view.has_method("set_debug_markers"):
		lab_view.set_debug_markers(markers)


func _on_object_selected(oid: String) -> void:
	if lab_view != null and lab_view.has_method("select_object"):
		lab_view.select_object(oid)


func _build_debug_menu(popup: PopupMenu) -> void:
	popup.clear()
	popup.hide_on_checkable_item_selection = false
	popup.add_check_item("碰撞体线框", 0)
	popup.add_check_item("实时接触力箭头", 1)
	popup.add_check_item("世界 / TCP 三轴 Gizmo", 2)
	popup.add_check_item("规划轨迹与目标预览", 3)
	popup.add_check_item("PiP MuJoCo 相机画中画", 4)
	popup.add_check_item("60 FPS 状态插值平滑", 5)
	popup.add_separator("环境风格")
	popup.add_radio_check_item("深色实验室（默认）", 10)
	popup.add_radio_check_item("科研白棚（论文配图）", 11)
	popup.add_radio_check_item("极简高帧率视口", 12)
	popup.add_separator("相机快捷操作")
	popup.add_item("聚焦选中 / 工作区 (F)", 20)
	popup.add_item("复位默认视角 (0)", 21)
	popup.id_pressed.connect(_on_debug_menu_id)
	_sync_debug_menu_checks(popup)


func _sync_debug_menu_checks(popup: PopupMenu) -> void:
	popup.set_item_checked(popup.get_item_index(0), bool(_debug_flags["collision_wireframe"]))
	popup.set_item_checked(popup.get_item_index(1), bool(_debug_flags["contacts"]))
	popup.set_item_checked(popup.get_item_index(2), bool(_debug_flags["gizmos"]))
	popup.set_item_checked(popup.get_item_index(3), bool(_debug_flags["trajectory"]))
	popup.set_item_checked(popup.get_item_index(4), bool(_debug_flags["pip"]))
	popup.set_item_checked(popup.get_item_index(5), bool(_debug_flags["interpolation"]))
	popup.set_item_checked(popup.get_item_index(10), _env_style == "studio")
	popup.set_item_checked(popup.get_item_index(11), _env_style == "white_cyc")
	popup.set_item_checked(popup.get_item_index(12), _env_style == "minimal")


func _on_debug_menu_id(id: int) -> void:
	var popup := debug_menu_btn.get_popup() if debug_menu_btn != null else null
	match id:
		0: _toggle_debug_flag("collision_wireframe")
		1: _toggle_debug_flag("contacts")
		2: _toggle_debug_flag("gizmos")
		3: _toggle_debug_flag("trajectory")
		4: _toggle_debug_flag("pip")
		5: _toggle_debug_flag("interpolation")
		10: _set_env_style("studio")
		11: _set_env_style("white_cyc")
		12: _set_env_style("minimal")
		20:
			if lab_view != null and lab_view.has_method("focus_selected_or_workspace"):
				lab_view.focus_selected_or_workspace()
				_sync_cam_button("orbit")
		21:
			if lab_view != null and lab_view.has_method("reset_camera_view"):
				lab_view.reset_camera_view()
				_sync_cam_button("orbit")
	if popup != null:
		_sync_debug_menu_checks(popup)


func _toggle_debug_flag(key: String, force_val = null) -> void:
	var on := (not bool(_debug_flags.get(key, false))) if force_val == null else bool(force_val)
	_debug_flags[key] = on
	if key == "pip":
		if pip_overlay != null and pip_overlay.has_method("set_active"):
			pip_overlay.set_active(on)
	elif lab_view != null and lab_view.has_method("set_debug_option"):
		lab_view.set_debug_option(key, on)


func _set_env_style(style: String) -> void:
	_env_style = style
	if lab_view != null and lab_view.has_method("set_environment_style"):
		lab_view.set_environment_style(style)


func _refresh_robots() -> void:
	if robot_option == null or not Api.connected:
		return
	var r: Dictionary = await Api.get_json("/api/robots")
	var list_v = r.get("robots", null)
	if typeof(list_v) != TYPE_ARRAY:
		return
	_robot_profiles = list_v
	var cur := str(r.get("current", "eai_a6"))
	_robot_syncing = true
	robot_option.clear()
	var sel := 0
	for i in _robot_profiles.size():
		var item = _robot_profiles[i]
		if typeof(item) != TYPE_DICTIONARY:
			continue
		var d: Dictionary = item
		var pid := str(d.get("profile_id", ""))
		var dof := int(d.get("dof", 6))
		var short_name := pid.to_upper() if pid != "" else str(d.get("name", "Robot"))
		robot_option.add_item("%s (%dDOF)" % [short_name, dof])
		var idx := robot_option.item_count - 1
		robot_option.set_item_metadata(idx, pid)
		robot_option.set_item_tooltip(idx, str(d.get("name", pid)))
		if pid == cur:
			sel = idx
	if robot_option.item_count > 0:
		robot_option.selected = sel
	_robot_syncing = false


func _sync_robot_dropdown(profile_id: String) -> void:
	if robot_option == null or profile_id == "":
		return
	_robot_syncing = true
	for i in robot_option.item_count:
		if str(robot_option.get_item_metadata(i)) == profile_id:
			robot_option.selected = i
			_robot_syncing = false
			return
	_robot_syncing = false


func _on_robot_selected(idx: int) -> void:
	if _robot_syncing or robot_option == null:
		return
	var pid := str(robot_option.get_item_metadata(idx))
	if pid == "":
		return
	var cur := str((AppState.model.get("robot", {}) as Dictionary).get("profile_id", ""))
	if pid == cur:
		return
	robot_option.disabled = true
	var r: Dictionary = await Api.post_json("/api/robot/load", {"profile_id": pid})
	robot_option.disabled = false
	if not bool(r.get("ok", false)):
		_sync_robot_dropdown(cur)
		UiKit.notice(self, "切换机器人失败", str((r.get("error", {}) as Dictionary).get("message", "未知错误")))


## 诊断截图模式辅助：支持通过环境变量一键激活调试层/PiP/白棚/网格机器人以完成视觉验收。
func _apply_shot_debug_env() -> void:
	var style_env := OS.get_environment("EAI_SHOT_STYLE").strip_edges()
	if style_env != "":
		_set_env_style(style_env)
	var dbg_env := OS.get_environment("EAI_SHOT_DEBUG").strip_edges()
	if dbg_env != "":
		for tok in dbg_env.split(","):
			var k := tok.strip_edges()
			if _debug_flags.has(k):
				_toggle_debug_flag(k, true)
	if debug_menu_btn != null:
		_sync_debug_menu_checks(debug_menu_btn.get_popup())
	var rob_env := OS.get_environment("EAI_SHOT_ROBOT").strip_edges()
	if rob_env != "":
		var deadline := Time.get_ticks_msec() + 4000
		while not Api.connected and Time.get_ticks_msec() < deadline:
			await get_tree().process_frame
		if Api.connected:
			await Api.post_json("/api/robot/load", {"profile_id": rob_env})


func _on_settings_changed(settings: Dictionary, from_live_update: bool) -> void:
	if not from_live_update or lab_view == null:
		return
	if settings.has("low_end_mode") and lab_view.has_method("sync_low_end_mode"):
		var preset: int = lab_view.sync_low_end_mode(bool(settings["low_end_mode"]), true)
		if gi_option != null and preset >= 0 and preset < gi_option.item_count:
			gi_option.selected = preset


## 兜底拉取 DisplayModel（仅在 WS scene_model 漏包且 scene_revision 不匹配时触发）。
func _refresh_display_model() -> void:
	if _display_refreshing or lab_view == null:
		return
	_display_refreshing = true
	var r: Dictionary = await Api.get_json("/api/robot/model")
	_display_refreshing = false
	if not r.has("display"):
		return
	var rev := int(r.get("scene_revision", (r.get("display", {}) as Dictionary).get("scene_revision", 0)))
	AppState._on_scene_model(r, rev)


func _on_state(state: Dictionary) -> void:
	if lab_view != null and lab_view.has_method("apply_state") and not AppState.replay_active:
		lab_view.apply_state(state)
	# 按后端 scene_revision 单调版本号精确校验同步，彻底告别 objects[].id 猜测逻辑
	var rev := int(state.get("scene_revision", 0))
	if rev > 0 and rev != _local_scene_revision:
		_local_scene_revision = rev
		_refresh_display_model()
	var sim_time := float(state.get("sim_time", 0.0))
	var paused: bool = bool(state.get("paused", false))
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


func _on_logs() -> void:
	pass


func _on_replay_frame(frame: Dictionary) -> void:
	if lab_view == null:
		return
	if lab_view.has_method("apply_replay_state"):
		lab_view.apply_replay_state(frame)
	else:
		var pseudo := {
			"bodies": frame.get("bodies", []),
			"tcp": frame.get("tcp", {}),
			"objects": frame.get("objects", []),
		}
		lab_view.apply_state(pseudo)


func _on_connection(_connected: bool) -> void:
	if robot_option != null:
		robot_option.disabled = not _connected
	if _connected:
		_refresh_robots()
	_sync_conn(true)


## 回放模式是全局状态：3D 视图冻结时，任何页签都能在页眉看到提示。
func _on_replay_mode(active: bool) -> void:
	if mode_pill != null:
		mode_pill.visible = active


## 连接状态统一刷新：状态点 + 文字 + tooltip（只在状态变化时动，避免每帧重绘）。
func _sync_conn(force: bool = false) -> void:
	if status_conn == null or header_conn == null:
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
	if conn_dot != null:
		conn_dot.add_theme_stylebox_override("panel", _dot_style(color))
	if header_dot != null:
		header_dot.add_theme_stylebox_override("panel", _dot_style(color))
	if connected:
		status_conn.text = "已连接 %s" % ver
		header_conn.text = "已连接"
	else:
		status_conn.text = "未连接：%s" % (why if why != "" else "正在连接后端…")
		header_conn.text = "未连接"
	status_conn.add_theme_color_override("font_color", color)
	status_conn.tooltip_text = status_conn.text
	header_conn.add_theme_color_override("font_color", color)
	header_conn.tooltip_text = "WebSocket %s · 协议 %s · %s" % [
		Api.ws_url, ver if ver != "" else "—", status_conn.text]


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
		if header_fps != null:
			header_fps.text = "FPS %d" % fps_i
			if low != _fps_low:
				_fps_low = low
				header_fps.add_theme_color_override("font_color",
					UiKit.WARN if low else UiKit.TEXT_MUTED)
	_perf_poll_accum += delta
	if _perf_poll_accum >= 5.0:
		_perf_poll_accum = 0.0
		_refresh_perf()
	if status_cam != null and lab_view != null:
		var cam_name: String = lab_view.camera_mode_name()
		if status_cam.text != cam_name:
			status_cam.text = cam_name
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
	if res.has("low_end_mode"):
		AppState.update_low_end_mode(bool(res.get("low_end_mode", false)))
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


# ================================================================== 新手任务 / 实验流程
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


## 一份 /api/progress 同时驱动「新手任务卡」和「实验流程条」。
func _apply_progress(r: Dictionary) -> void:
	var medals: Dictionary = r.get("medals", {})
	var steps: Array = r.get("steps", [])
	_update_flow(steps, medals)
	if header_medals != null and medals.has("earned"):
		header_medals.text = "★ %d/%d" % [int(medals.get("earned", 0)),
			int(medals.get("total", 18))]
		header_medals.tooltip_text = "勋章墙：%d / %d 枚已获得（点击打开）" % [
			int(medals.get("earned", 0)), int(medals.get("total", 18))]
	if steps.is_empty():
		quest_progress.text = "—/—"
		quest_bar.value = 0.0
		quest_next.text = "任务进度尚未就绪：请确认底部状态栏的「连接」为已连接"
		quest_next.tooltip_text = quest_next.text
		_rebuild_quest_steps([], true)
		return
	var done := 0
	for s in steps:
		if bool((s as Dictionary).get("done", false)):
			done += 1
	quest_progress.text = "%d/%d" % [done, steps.size()]
	quest_bar.value = 100.0 * float(done) / float(maxi(1, steps.size()))
	var nxt := str(r.get("next", ""))
	quest_next.text = ("下一步：" + nxt) if nxt != "" else "全部任务完成，试试 Benchmark 与自主实验"
	quest_next.tooltip_text = quest_next.text
	_rebuild_quest_steps(steps, false)


## 新手任务列表：空状态居中提示；有数据时一行一个任务（✔/○ + 标题 + 提示，长提示省略）。
func _rebuild_quest_steps(steps: Array, is_empty: bool) -> void:
	if quest_steps == null:
		return
	for child in quest_steps.get_children():
		child.queue_free()
	if is_empty:
		quest_steps.add_child(UiKit.empty_state("◇", "任务进度加载中",
			"等待后端 /api/progress 返回，通常 1–2 秒内就绪",
			"下一步：检查底部状态栏的「连接」是否为已连接"))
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


## 实验流程条：5 个阶段，当前步骤高亮，点击切到对应页签（不新增后端接口）。
func _update_flow(steps: Array, medals: Dictionary) -> void:
	if _flow_buttons.is_empty():
		return
	var by_key: Dictionary = {}
	for s in steps:
		if s is Dictionary:
			by_key[str((s as Dictionary).get("key", ""))] = s
	var states: Array[int] = []
	var fracs: Array[String] = []
	var done_phases := 0
	var current := -1
	var active_name := ""
	var active_frac := ""
	for i in FLOW_PHASES.size():
		var ph: Dictionary = FLOW_PHASES[i]
		var keys: Array = ph.get("keys", [])
		var total: int = keys.size()
		var done: int = 0
		for k in keys:
			var kk := str(k)
			if by_key.has(kk) and bool((by_key[kk] as Dictionary).get("done", false)):
				done += 1
		var frac := ""
		if total == 0:
			# 评测阶段：复用同一个 payload 里的勋章数据（未新增接口）
			var earned := int(medals.get("earned", 0))
			var mtot := int(medals.get("total", 0))
			total = 1
			done = 1 if (mtot > 0 and earned >= mtot) else 0
			frac = "勋章 %d/%d" % [earned, mtot] if mtot > 0 else "—/—"
		elif total > 1:
			frac = "%d/%d" % [done, total]
		var state := 0
		if done >= total and total > 0:
			state = 1
			done_phases += 1
		elif current < 0:
			state = 2
			current = i
			active_name = str(ph.get("name", ""))
			active_frac = frac
		states.append(state)
		fracs.append(frac)
	for i in _flow_buttons.size():
		var b: Button = _flow_buttons[i]
		var ph: Dictionary = FLOW_PHASES[i]
		var state := int(states[i])
		var frac := str(fracs[i])
		var txt := "%s %s" % [str(ph.get("icon", "")), str(ph.get("name", ""))]
		if frac != "":
			txt += " · " + frac
		if state == 1:
			txt += " ✔"
		if b.text != txt:
			b.text = txt
		if _flow_states.size() <= i or int(_flow_states[i]) != state:
			while _flow_states.size() <= i:
				_flow_states.append(-1)
			_flow_states[i] = state
			_style_flow_button(b, state)
	flow_summary.text = "%d/5" % done_phases
	flow_summary.add_theme_color_override("font_color",
		UiKit.ACCENT_GREEN if done_phases >= 5 else UiKit.TEXT_MUTED)


func _style_flow_button(b: Button, state: int) -> void:
	var pad := Vector4(9, 2, 9, 2)
	# 底色/描边统一取自全局调色板（ACCENT / ACCENT_GREEN），只调透明度，
	# 保证流程条与其余页面同色；hover/pressed 描边提亮是刻意的交互反馈。
	var ac := UiKit.ACCENT
	var gr := UiKit.ACCENT_GREEN
	if state == 1:
		var done := UiKit.flat(Color(gr.r, gr.g, gr.b, 0.10), Color(gr.r, gr.g, gr.b, 0.38), 6, 1, pad)
		done.shadow_color = Color(gr.r, gr.g, gr.b, 0.22)
		done.shadow_size = 4
		b.add_theme_stylebox_override("normal", done)
		b.add_theme_stylebox_override("hover",
			UiKit.flat(Color(gr.r, gr.g, gr.b, 0.16), Color(gr.r, gr.g, gr.b, 0.60), 6, 1, pad))
		b.add_theme_stylebox_override("pressed",
			UiKit.flat(Color(gr.r, gr.g, gr.b, 0.24), Color(gr.r, gr.g, gr.b, 0.80), 6, 1, pad))
		b.add_theme_color_override("font_color", gr.lightened(0.6))
		b.add_theme_color_override("font_hover_color", gr.lightened(0.8))
		b.remove_theme_font_override("font")
	elif state == 2:
		var active := UiKit.flat(Color(ac.r, ac.g, ac.b, 0.20), Color(ac.r, ac.g, ac.b, 0.68), 6, 1, pad)
		active.shadow_color = Color(ac.r, ac.g, ac.b, 0.36)
		active.shadow_size = 7
		b.add_theme_stylebox_override("normal", active)
		b.add_theme_stylebox_override("hover",
			UiKit.flat(Color(ac.r, ac.g, ac.b, 0.28), Color(ac.r, ac.g, ac.b, 0.85), 6, 1, pad))
		b.add_theme_stylebox_override("pressed",
			UiKit.flat(Color(ac.r, ac.g, ac.b, 0.36), Color(ac.r, ac.g, ac.b, 1.0), 6, 1, pad))
		b.add_theme_color_override("font_color", Color(0.95, 0.97, 1.0))
		b.add_theme_color_override("font_hover_color", Color.WHITE)
		b.add_theme_font_override("font", UiKit.bold_font())
	else:
		b.add_theme_stylebox_override("normal",
			UiKit.flat(Color(1, 1, 1, 0.02), Color(1, 1, 1, 0.0), 6, 0, pad))
		b.add_theme_stylebox_override("hover",
			UiKit.flat(Color(1, 1, 1, 0.07), Color("#3a4d63"), 6, 1, pad))
		b.add_theme_stylebox_override("pressed",
			UiKit.flat(Color(ac.r, ac.g, ac.b, 0.18), Color(ac.r, ac.g, ac.b, 0.55), 6, 1, pad))
		b.add_theme_color_override("font_color", UiKit.TEXT_DIM)
		b.add_theme_color_override("font_hover_color", UiKit.TEXT)
		b.remove_theme_font_override("font")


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
		KEY_0:
			if lab_view != null and lab_view.has_method("reset_camera_view"):
				lab_view.reset_camera_view()
				_sync_cam_button("orbit")
		KEY_F:
			if lab_view != null and lab_view.has_method("focus_selected_or_workspace"):
				lab_view.focus_selected_or_workspace()
				_sync_cam_button("orbit")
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


## 一键演示：让机械臂做一段可见的关节运动，让新手立刻看到仿真在跑。
func _demo_motion() -> void:
	var dof := maxi(6, AppState.joints().size())
	var poses: Array = []
	if dof == 6:
		poses = [
			[0.0, 0.9, 2.0, 0.0, 0.24, 0.0],
			[0.55, 0.75, 1.85, 0.35, 0.45, 0.5],
			[-0.55, 1.05, 2.1, -0.35, 0.15, -0.5],
			[0.0, 0.9, 2.0, 0.0, 0.24, 0.0],
		]
	else:
		var base_q: Array = []
		for j in AppState.joints():
			base_q.append(float((j as Dictionary).get("pos", 0.0)))
		var p1 := base_q.duplicate(); p1[0] = 0.55
		var p2 := base_q.duplicate(); p2[0] = -0.55
		poses = [base_q, p1, p2, base_q]
	for q in poses:
		Api.cmd("robot.move_j", {"q": q, "speed": 1.6})
		await get_tree().create_timer(1.5).timeout


func _show_welcome() -> void:
	UiKit.notice(self, "欢迎来到具身智能实验室", "\n".join([
		"这是一台真正在运行的六轴机械臂仿真：所有动作、图像和训练数据都来自本机 MuJoCo 与 PyTorch。",
		"",
		"第一步：在「机器人」页拖动 J1–J6 滑块 —— 机械臂会立刻跟着动（看左侧 3D 视图与绿色末端轨迹）。",
		"第二步：到「视觉」页点「抓取 RGB-D 图像」，再选颜色/形状点「视觉引导抓取」。",
		"第三步：到「示教」页录一段动作，再在「训练」页训练行为克隆模型。",
		"",
		"左上角「新手任务」会实时打勾；按 F1 查看全部快捷键；底部状态栏显示连接与仿真状态。",
		"遇到红色错误提示时，按提示操作，或看 README 的常见问题。",
	]), "开始实验", Vector2i(640, 320))


func _show_help() -> void:
	UiKit.notice(self, "快捷键与操作说明", "\n".join([
		"视角：1 第三人称环绕 · 2 俯视 · 3 自由 · 4 腕部第一人称 · F 聚焦 · 0 复位视角",
		"鼠标：右键拖动旋转 · 中键/Shift+右键平移 · 滚轮缩放",
		"3D 交互：左键点击拾取物体 · Alt+左键拖动物体到桌面任意位置（零重编译热更新）",
		"机械臂：方向键 = 末端 x/y 点动 10 mm · PageUp/PageDown = z 点动 10 mm",
		"         [ ] = J1 点动 ±2° · G = 夹爪开合",
		"仿真：空格 = 暂停/恢复 · R = 重置",
		"", "在输入框中编辑文字和数值时，机械臂快捷键会暂停响应。",
	]), "知道了", Vector2i(600, 320))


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
