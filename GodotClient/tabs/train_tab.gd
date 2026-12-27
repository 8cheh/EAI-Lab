extends VBoxContainer
## 标签页：AI 训练（行为克隆）。
## 示教多选、超参数、开始/停止、每 0.5 秒轮询真实训练状态并用 ui/chart.gd 画真实 loss 曲线；
## 训练结束后自动调用 /api/training/commit 落库，随后可加载模型做真实策略推理。

const UiKit = preload("res://ui/ui_kit.gd")
const ApiUtil = preload("res://ui/api_util.gd")
const Chart = preload("res://ui/chart.gd")

var demo_scroll: ScrollContainer
var demo_box: VBoxContainer
var demo_summary: Label
var demo_checks: Dictionary = {}      # demo_id(int) -> CheckBox
var collect_task_opt: OptionButton
var collect_count_spin: SpinBox
var collect_btn: Button

var epochs_spin: SpinBox
var batch_spin: SpinBox
var lr_edit: LineEdit
var val_spin: SpinBox
var bc_mode_opt: OptionButton
var log_check: CheckBox

var train_status: Label
var epoch_label: Label
var loss_label: Label
var elapsed_label: Label
var chart
var start_btn: Button
var stop_btn: Button

var models_box: VBoxContainer
var models_summary: Label
var model_result: VBoxContainer
var infer_note: Label
var infer_steps: SpinBox

var _training := false
var _polling := false
var _poll_accum := 0.0
var _committed := false
var _inferring := false
var _demos: Array = []

# 强化学习（PPO）
var rl_task_opt: OptionButton
var rl_task_desc: Label
var rl_updates: SpinBox
var rl_seed: SpinBox
var rl_start_btn: Button
var rl_stop_btn: Button
var rl_commit_btn: Button
var rl_eval_btn: Button
var rl_play_btn: Button
var rl_status: Label
var rl_metrics: Label
var rl_chart
var _rl_running := false
var _rl_polling := false
var _rl_poll_accum := 0.0
var _rl_tasks: Array = []
var _rl_commit_done := false


func _ready() -> void:
	add_theme_constant_override("separation", 8)
	_build()
	Api.connection_changed.connect(_on_connection)
	await _refresh_demos()
	await _refresh_models()
	await _poll_status_once()
	if not _training and chart.points.is_empty():
		await _load_history_curve()
	# 诊断用：EAI_RL_FOCUS=1 时把页面滚到底部，便于截图核对强化学习区块
	if OS.get_environment("EAI_RL_FOCUS") == "1":
		await get_tree().process_frame
		await get_tree().process_frame
		for c in get_children():
			if c is ScrollContainer:
				(c as ScrollContainer).scroll_vertical = 100000


# ------------------------------------------------------------------ 构建
func _build() -> void:
	var scroll := UiKit.scroll()
	add_child(scroll)
	var root := VBoxContainer.new()
	root.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	root.add_theme_constant_override("separation", 8)
	scroll.add_child(root)

	# ---- 训练数据
	root.add_child(UiKit.section("训练数据（勾选参与训练的示教）"))
	var data_panel := VBoxContainer.new()
	data_panel.add_theme_constant_override("separation", 4)
	demo_summary = UiKit.label("尚未读取示教列表", 13, UiKit.TEXT_DIM)
	demo_summary.clip_text = true
	demo_summary.custom_minimum_size = Vector2(120, 0)
	demo_summary.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	data_panel.add_child(UiKit.hbox([
		UiKit.button("刷新示教列表", _refresh_demos),
		UiKit.button("全选", func() -> void: _set_all(true), UiKit.ACCENT_GREEN),
		UiKit.button("全不选", func() -> void: _set_all(false), UiKit.WARN),
		demo_summary,
	]))
	collect_task_opt = OptionButton.new()
	collect_task_opt.custom_minimum_size = Vector2(148, 28)
	for pair in [["抓取放置 (pick_place)", "pick_place"],
			["推动目标 (push_goal)", "push_goal"],
			["越障搬运 (obstacle_pick_place)", "obstacle_pick_place"]]:
		collect_task_opt.add_item(str(pair[0]))
		collect_task_opt.set_item_metadata(collect_task_opt.item_count - 1, str(pair[1]))
	collect_count_spin = UiKit.spin(32.0, 1.0, 60.0, 1.0, " 条")
	collect_btn = UiKit.button("批量采专家示教", _collect_expert_demos, UiKit.ACCENT)
	data_panel.add_child(UiKit.hbox([
		UiKit.label("专家批量采集", 12, UiKit.TEXT_DIM), collect_task_opt,
		collect_count_spin, collect_btn,
	]))
	demo_scroll = ScrollContainer.new()
	demo_scroll.custom_minimum_size = Vector2(0, 64)
	demo_scroll.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	demo_box = VBoxContainer.new()
	demo_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	demo_box.add_theme_constant_override("separation", 2)
	demo_scroll.add_child(demo_box)
	data_panel.add_child(demo_scroll)
	root.add_child(UiKit.panel(data_panel))

	# ---- 超参数
	root.add_child(UiKit.section("超参数配置"))
	var hp := VBoxContainer.new()
	hp.add_theme_constant_override("separation", 4)
	epochs_spin = UiKit.spin(60.0, 1.0, 500.0, 1.0, " 轮")
	batch_spin = UiKit.spin(64.0, 8.0, 512.0, 8.0, "")
	lr_edit = UiKit.line_edit("0.001", "0.001")
	lr_edit.custom_minimum_size = Vector2(90, 28)
	val_spin = UiKit.spin(0.2, 0.05, 0.5, 0.05, "")
	bc_mode_opt = OptionButton.new()
	bc_mode_opt.custom_minimum_size = Vector2(260, 28)
	bc_mode_opt.add_item("BC v2（task_state 32维 + 前瞻 delta_q，推荐）")
	bc_mode_opt.set_item_metadata(0, "v2")
	bc_mode_opt.add_item("经典 BC v1（本体 13维 + 原始动作）")
	bc_mode_opt.set_item_metadata(1, "v1")
	hp.add_child(UiKit.hbox([
		UiKit.label("特征/动作模式", 13, UiKit.TEXT_DIM), bc_mode_opt,
	]))
	hp.add_child(UiKit.hbox([
		UiKit.label("epochs", 13, UiKit.TEXT_DIM), epochs_spin,
		UiKit.label("batch_size", 13, UiKit.TEXT_DIM), batch_spin,
	]))
	hp.add_child(UiKit.hbox([
		UiKit.label("lr", 13, UiKit.TEXT_DIM), lr_edit,
		UiKit.label("val_ratio", 13, UiKit.TEXT_DIM), val_spin,
	]))
	log_check = CheckBox.new()
	log_check.text = "损失曲线使用对数纵轴"
	log_check.button_pressed = true
	log_check.toggled.connect(_on_log_toggled)
	hp.add_child(log_check)
	hp.add_child(UiKit.dim("BC v2 自动启用 32 维任务相对状态、按回合切分、前瞻 delta_q 与平滑闭环执行；经典 v1 保留 13 维本体模式。"))
	root.add_child(UiKit.panel(hp))

	# ---- 训练控制
	root.add_child(UiKit.section("训练与损失曲线（真实 PyTorch 训练过程）"))
	var train_panel := VBoxContainer.new()
	train_panel.add_theme_constant_override("separation", 4)
	start_btn = UiKit.button("开始训练", _start_training, UiKit.ACCENT_GREEN)
	stop_btn = UiKit.button("停止训练", _stop_training, UiKit.ERROR)
	stop_btn.disabled = true
	train_panel.add_child(UiKit.hbox([
		start_btn, stop_btn,
		UiKit.button("刷新状态", _poll_status_once),
	]))
	train_status = UiKit.label("训练状态：空闲", 13, UiKit.TEXT_DIM)
	train_status.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	epoch_label = UiKit.label("轮次：—", 12, UiKit.TEXT_DIM)
	loss_label = UiKit.label("损失：—", 12, UiKit.TEXT_DIM)
	loss_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	elapsed_label = UiKit.label("耗时：—", 12, UiKit.TEXT_DIM)
	train_panel.add_child(train_status)
	train_panel.add_child(UiKit.hbox([epoch_label, elapsed_label]))
	train_panel.add_child(loss_label)
	chart = Chart.new()
	chart.custom_minimum_size = Vector2(0, 240)
	train_panel.add_child(chart)
	root.add_child(UiKit.panel(train_panel))

	# ---- 强化学习（PPO）
	root.add_child(UiKit.section("强化学习（PPO：真实 MuJoCo 环境训练，非行为克隆）"))
	var rl_panel := VBoxContainer.new()
	rl_panel.add_theme_constant_override("separation", 4)
	var rl_row := HBoxContainer.new()
	rl_row.add_theme_constant_override("separation", 8)
	rl_task_opt = OptionButton.new()
	rl_task_opt.custom_minimum_size = Vector2(150, 30)
	rl_task_opt.item_selected.connect(_on_rl_task_selected)
	rl_row.add_child(UiKit.label("任务", 13, UiKit.TEXT_DIM))
	rl_row.add_child(rl_task_opt)
	rl_row.add_child(UiKit.label("更新轮数", 13, UiKit.TEXT_DIM))
	rl_updates = UiKit.spin(300.0, 50.0, 2000.0, 50.0, " 轮")
	rl_row.add_child(rl_updates)
	rl_row.add_child(UiKit.label("随机种子", 13, UiKit.TEXT_DIM))
	rl_seed = UiKit.spin(0.0, 0.0, 9999.0, 1.0, "")
	rl_row.add_child(rl_seed)
	rl_panel.add_child(rl_row)
	rl_task_desc = UiKit.dim("读取 RL 任务中…")
	rl_panel.add_child(rl_task_desc)
	var rl_btns := HFlowContainer.new()
	rl_btns.add_theme_constant_override("h_separation", 8)
	rl_btns.add_theme_constant_override("v_separation", 6)
	rl_start_btn = UiKit.button("开始 RL 训练", _start_rl, UiKit.ACCENT_GREEN)
	rl_stop_btn = UiKit.button("停止 RL 训练", _stop_rl, UiKit.ERROR)
	rl_stop_btn.disabled = true
	rl_commit_btn = UiKit.button("保存 RL 模型", _commit_rl, UiKit.ACCENT)
	rl_commit_btn.disabled = true
	rl_btns.add_child(rl_start_btn)
	rl_btns.add_child(rl_stop_btn)
	rl_btns.add_child(rl_commit_btn)
	rl_eval_btn = UiKit.button("评估 RL 模型", _eval_rl, UiKit.ACCENT_GREEN)
	rl_play_btn = UiKit.button("RL 实机演示", _play_rl, UiKit.WARN)
	rl_btns.add_child(rl_eval_btn)
	rl_btns.add_child(rl_play_btn)
	rl_btns.add_child(UiKit.button("刷新 RL 状态", _poll_rl_once))
	rl_panel.add_child(rl_btns)
	rl_status = UiKit.label("RL 状态：空闲", 13, UiKit.TEXT_DIM)
	rl_status.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	rl_metrics = UiKit.label("平均回报：—   成功率：—", 12, UiKit.TEXT_DIM)
	rl_metrics.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	rl_panel.add_child(rl_status)
	rl_panel.add_child(rl_metrics)
	rl_chart = Chart.new()
	rl_chart.custom_minimum_size = Vector2(0, 210)
	rl_chart.log_scale = false
	rl_chart.series_a_key = "mean_return"
	rl_chart.series_b_key = "success_rate"
	rl_chart.series_a_name = "平均回合回报"
	rl_chart.series_b_name = "成功率 %"
	rl_chart.title = "强化学习曲线（每点 = 一轮 PPO update 的真实回合统计）"
	rl_chart.x_axis_name = "更新轮"
	rl_chart.empty_text = "暂无强化学习数据：开始训练后，每轮真实回合回报与成功率会画在这里"
	rl_panel.add_child(rl_chart)
	rl_panel.add_child(UiKit.dim(
		"· PPO 在 MuJoCo 里真实训练（含超时自举与观测归一化）：reach = 末端到达随机目标（2 cm 内）；push = 3D 背后推点 + 雅可比 DLS 推物入区（3 cm 内）。\n" +
		"· 训练完成后自动保存 Data/models/rl_*.pt 并按固定 eval_seed 评估；点「保存 RL 模型」登记进模型库，均支持「RL 实机演示」。\n" +
		"· 训练期间可点「停止 RL 训练」，会在当前 rollout 结束时停止，已完成的曲线保留。"))
	root.add_child(UiKit.panel(rl_panel))
	_refresh_rl_tasks()

	# ---- 模型库
	root.add_child(UiKit.section("模型库"))
	var models_panel := VBoxContainer.new()
	models_panel.add_theme_constant_override("separation", 4)
	models_summary = UiKit.label("尚未读取模型", 13, UiKit.TEXT_DIM)
	models_summary.clip_text = true
	models_summary.custom_minimum_size = Vector2(120, 0)
	models_summary.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	models_panel.add_child(UiKit.hbox([
		UiKit.button("刷新模型列表", _refresh_models),
		models_summary,
	]))
	models_box = VBoxContainer.new()
	models_box.add_theme_constant_override("separation", 2)
	models_panel.add_child(models_box)
	# BC v2 抓取放置完整回合通常需要 40~65 步 @ 10 Hz，默认 80 步（任务完成后后端会提前结束）。
	infer_steps = UiKit.spin(80.0, 5.0, 500.0, 1.0, " 步")
	var steps_row := HBoxContainer.new()
	steps_row.add_theme_constant_override("separation", 8)
	steps_row.add_child(UiKit.label("策略推理步数", 13, UiKit.TEXT_DIM))
	steps_row.add_child(infer_steps)
	steps_row.add_child(UiKit.label("10 Hz（BC v2 推荐 60~80 步，任务完成后提前结束）", 11, UiKit.TEXT_DIM))
	models_panel.add_child(steps_row)
	infer_note = UiKit.label("", 12, UiKit.TEXT_DIM)
	infer_note.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	models_panel.add_child(infer_note)
	model_result = VBoxContainer.new()
	model_result.add_theme_constant_override("separation", 2)
	models_panel.add_child(model_result)
	models_panel.add_child(UiKit.dim(
		"· 加载模型会把权重读入后端推理器；策略推理会让策略网络真实控制机械臂（10 Hz），并记录回放。\n" +
		"· 推理过程中本页会显示「进行中」，完成后如实显示是否成功、物体位移与回放文件。"))
	root.add_child(UiKit.panel(models_panel))


# ------------------------------------------------------------------ 示教列表
func _refresh_demos() -> void:
	var r: Dictionary = await ApiUtil.fetch_array("/api/demos")
	if not bool(r.get("ok", false)):
		demo_summary.text = "读取失败：%s" % ApiUtil.error_text(r)
		demo_summary.add_theme_color_override("font_color", UiKit.ERROR)
		return
	_demos = r.get("items", [])
	demo_summary.text = "共 %d 条示教" % _demos.size()
	demo_summary.add_theme_color_override("font_color", UiKit.TEXT_DIM)
	var was_checked: Dictionary = {}
	for id in demo_checks.keys():
		was_checked[id] = (demo_checks[id] as CheckBox).button_pressed
	demo_checks.clear()
	for c in demo_box.get_children():
		demo_box.remove_child(c)
		c.queue_free()
	if _demos.is_empty():
		if demo_scroll != null:
			demo_scroll.custom_minimum_size = Vector2(0, 40)
		demo_box.add_child(UiKit.dim("没有示教数据：先到「示教系统」录制并保存一段示教。", 12))
		return
	if demo_scroll != null:
		demo_scroll.custom_minimum_size = Vector2(0, clampi(_demos.size() * 26 + 8, 44, 168))
	for item in _demos:
		if typeof(item) != TYPE_DICTIONARY:
			continue
		var d: Dictionary = item
		var demo_id := int(d.get("id", 0))
		var cb := CheckBox.new()
		cb.text = "#%d　%s　%d 帧　%s　%s" % [
			demo_id, str(d.get("name", "")), int(d.get("n_frames", 0)),
			ApiUtil.fmt_duration(float(d.get("duration_s", 0.0))),
			"成功" if bool(d.get("success", false)) else "未标记成功"]
		cb.button_pressed = bool(was_checked.get(demo_id, true))
		cb.add_theme_font_size_override("font_size", 12)
		demo_box.add_child(cb)
		demo_checks[demo_id] = cb


func _set_all(on: bool) -> void:
	for id in demo_checks.keys():
		(demo_checks[id] as CheckBox).button_pressed = on


func _selected_ids() -> Array:
	var ids: Array = []
	for id in demo_checks.keys():
		if (demo_checks[id] as CheckBox).button_pressed:
			ids.append(int(id))
	ids.sort()
	return ids


func _collect_expert_demos() -> void:
	if collect_btn != null and collect_btn.disabled:
		return
	var task_id := "pick_place"
	if collect_task_opt != null and collect_task_opt.selected >= 0:
		task_id = str(collect_task_opt.get_item_metadata(collect_task_opt.selected))
	var n_ep := int(collect_count_spin.value) if collect_count_spin != null else 12
	if collect_btn != null:
		collect_btn.disabled = true
	demo_summary.text = "正在批量采集 %s 专家示教（%d 回合，经 TaskEvaluator 严格校验）…" % [task_id, n_ep]
	demo_summary.add_theme_color_override("font_color", UiKit.WARN)
	var r: Dictionary = await ApiUtil.post("/api/demos/collect_batch", {
		"task": task_id,
		"n_episodes": n_ep,
		"base_seed": 0,
		"randomize": true,
	}, ApiUtil.LONG_TIMEOUT)
	if collect_btn != null:
		collect_btn.disabled = false
	if not bool(r.get("ok", false)):
		demo_summary.text = "批量采集失败：%s" % ApiUtil.error_text(r)
		demo_summary.add_theme_color_override("font_color", UiKit.ERROR)
		return
	var res := ApiUtil.result_of(r)
	await _refresh_demos()
	demo_summary.text = "批量采集完成：%s 成功 %d/%d 回合（共 %d 帧）" % [
		task_id, int(res.get("collected", 0)), int(res.get("requested", n_ep)),
		int(res.get("total_frames", 0))]
	demo_summary.add_theme_color_override("font_color", UiKit.ACCENT_GREEN)


# ------------------------------------------------------------------ 训练
func _start_training() -> void:
	if _training:
		_set_train_status("已有训练在进行中，请先停止。", UiKit.WARN)
		return
	var ids := _selected_ids()
	if ids.is_empty():
		_set_train_status("请至少勾选一条示教数据。", UiKit.ERROR)
		return
	var lr_text := lr_edit.text.strip_edges()
	if not lr_text.is_valid_float() or lr_text.to_float() <= 0.0:
		_set_train_status("lr 必须是正数（例如 0.001），当前为「%s」。" % lr_text, UiKit.ERROR)
		return
	var config := {
		"epochs": int(epochs_spin.value),
		"batch_size": int(batch_spin.value),
		"lr": lr_text.to_float(),
		"val_ratio": float(val_spin.value),
	}
	var mode_tag := "v2"
	if bc_mode_opt != null and bc_mode_opt.selected >= 0:
		mode_tag = str(bc_mode_opt.get_item_metadata(bc_mode_opt.selected))
	if mode_tag == "v1":
		config["obs_mode"] = "proprio"
		config["action_mode"] = "raw"
	else:
		config["obs_mode"] = "task_state"
		config["action_mode"] = "delta_q"
	_committed = false
	_set_training(true)
	_set_train_status("已提交训练请求，等待后端启动…", UiKit.WARN)
	chart.set_points([])
	var r: Dictionary = await Api.post_json("/api/training/start", {"demo_ids": ids, "config": config})
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_training(false)
		_set_train_status("开始训练失败：%s" % err, UiKit.ERROR)
		return
	var res: Dictionary = r.get("result", {})
	_set_train_status("训练已开始：run_id %s，使用 %s 段示教，epochs=%s。" % [
		ApiUtil.fmt_id(res.get("run_id", null)), ApiUtil.fmt_id(res.get("demo_count", ids.size())),
		ApiUtil.fmt_id((res.get("config", {}) as Dictionary).get("epochs", null))], UiKit.ACCENT_GREEN)


func _stop_training() -> void:
	if not _training:
		return
	_set_train_status("已请求停止训练（等待当前 mini-batch 结束）…", UiKit.WARN)
	var r: Dictionary = await Api.post_json("/api/training/stop", {})
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_train_status("停止失败：%s" % err, UiKit.ERROR)
		return
	var st: Dictionary = r.get("result", {})
	_set_train_status("停止请求已提交，当前后端状态：%s" % str(st.get("state", "—")), UiKit.WARN)


func _process(delta: float) -> void:
	if _training:
		_poll_accum += delta
		if _poll_accum >= 0.5 and not _polling:
			_poll_accum = 0.0
			_poll_status()
	if _rl_running:
		_rl_poll_accum += delta
		if _rl_poll_accum >= 0.5 and not _rl_polling:
			_rl_poll_accum = 0.0
			_poll_rl()


func _poll_status_once() -> void:
	if _polling:
		return
	_polling = true
	var r: Dictionary = await Api.get_json("/api/training/status")
	_polling = false
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_train_status("读取训练状态失败：%s" % err, UiKit.ERROR)
		return
	_apply_status(r)


func _poll_status() -> void:
	if _polling:
		return
	_polling = true
	var r: Dictionary = await Api.get_json("/api/training/status")
	_polling = false
	if not _training:
		return
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_train_status("读取训练状态失败：%s" % err, UiKit.ERROR)
		return
	_apply_status(r)


## 重启客户端后没有正在进行的训练时，用最近一次真实训练记录的曲线填充图表。
func _load_history_curve() -> void:
	var r: Dictionary = await ApiUtil.fetch_array("/api/training/runs")
	if not bool(r.get("ok", false)):
		return
	var items: Array = r.get("items", [])
	for item in items:
		if typeof(item) != TYPE_DICTIONARY:
			continue
		var d: Dictionary = item
		var curve: Array = []
		if typeof(d.get("curve", null)) == TYPE_ARRAY:
			curve = d.get("curve", [])
		if curve.is_empty():
			continue
		chart.set_points(curve)
		var config: Dictionary = {}
		if typeof(d.get("config", null)) == TYPE_DICTIONARY:
			config = d.get("config", {})
		epoch_label.text = "轮次：%d / %d" % [curve.size(),
			int(config.get("epochs", curve.size()))]
		loss_label.text = "train_loss %s · val_loss %s" % [
			ApiUtil.fmt_num(d.get("final_train_loss", null), 6),
			ApiUtil.fmt_num(d.get("final_val_loss", null), 6)]
		elapsed_label.text = "历史训练记录 #%s" % ApiUtil.fmt_id(d.get("id", null))
		_set_train_status("当前没有训练任务；曲线显示历史训练记录 #%s（状态 %s，%d 轮）的真实损失。" % [
			ApiUtil.fmt_id(d.get("id", null)), _train_state_zh(str(d.get("status", "—"))),
			curve.size()], UiKit.TEXT_DIM)
		return


func _apply_status(st: Dictionary) -> void:
	var state := str(st.get("state", "idle"))
	var epoch := int(st.get("epoch", 0))
	var epochs := int(st.get("epochs", 0))
	var curve: Array = []
	if typeof(st.get("curve", null)) == TYPE_ARRAY:
		curve = st.get("curve", [])
	if not curve.is_empty():
		chart.set_points(curve)
	# 空闲且没有新曲线时不覆盖历史曲线与读数（避免"刷新状态"把图表清空）
	if not curve.is_empty() or state != "idle":
		epoch_label.text = "轮次：%d / %d" % [epoch, epochs]
		loss_label.text = "train_loss %s · val_loss %s" % [
			ApiUtil.fmt_num(st.get("train_loss", null), 6),
			ApiUtil.fmt_num(st.get("val_loss", null), 6)]
		elapsed_label.text = "耗时：%s · 设备 %s" % [
			ApiUtil.fmt_duration(float(st.get("elapsed_s", 0.0))), str(st.get("device", "—"))]
	var msg := str(st.get("message", ""))
	match state:
		"running":
			_set_train_status("训练中（%d/%d）：%s" % [epoch, epochs, msg], UiKit.WARN)
			if not _training:
				# 训练可能是本客户端重启前/其它客户端启动的：接上轮询继续显示。
				_training = true
				_committed = false
				_set_training(true)
		"idle":
			_set_train_status("训练状态：空闲（后端没有训练任务）", UiKit.TEXT_DIM)
		_:
			_set_train_status("训练状态：%s　%s" % [_train_state_zh(state), msg], 
				UiKit.ACCENT_GREEN if state == "done" else UiKit.WARN)
			if _training:
				_training = false
				_set_training(false)
				if state == "failed" and st.get("model_path", null) == null:
					_committed = true
				else:
					await _commit_training(state)


## 后端状态码 -> 中文（界面其余部分都用中文，避免直接显示 done/failed）。
func _train_state_zh(state: String) -> String:
	match state:
		"done": return "完成"
		"failed": return "失败"
		"stopped": return "已停止"
		"idle": return "空闲"
		"running": return "训练中"
		_: return state


func _commit_training(state: String) -> void:
	if _committed:
		return
	_committed = true
	_set_train_status("训练结束（%s），正在写入模型库（POST /api/training/commit）…" % state, UiKit.WARN)
	var r: Dictionary = await Api.post_json("/api/training/commit", {})
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_train_status("落库失败：%s" % err, UiKit.ERROR)
		return
	var result: Dictionary = r.get("result", {})
	var saved := bool(result.get("saved", false))
	if saved:
		_set_train_status("训练完成，模型已入库（model_id %s）。" % ApiUtil.fmt_id(result.get("model_id", null)),
			UiKit.ACCENT_GREEN)
	else:
		_set_train_status("训练结束但没有生成模型文件（saved=false），常见原因是训练在保存前被停止或失败。",
			UiKit.WARN)
	await _refresh_models()


# ------------------------------------------------------------------ 模型库
func _refresh_models() -> void:
	var r: Dictionary = await ApiUtil.fetch_array("/api/models")
	if not bool(r.get("ok", false)):
		models_summary.text = "读取失败：%s" % ApiUtil.error_text(r)
		models_summary.add_theme_color_override("font_color", UiKit.ERROR)
		return
	var items: Array = r.get("items", [])
	models_summary.text = "共 %d 个模型" % items.size()
	models_summary.add_theme_color_override("font_color", UiKit.TEXT_DIM)
	for c in models_box.get_children():
		models_box.remove_child(c)
		c.queue_free()
	if items.is_empty():
		models_box.add_child(UiKit.dim("模型库为空：完成一次训练并落库后会出现模型。", 12))
		return
	for item in items:
		if typeof(item) != TYPE_DICTIONARY:
			continue
		var m: Dictionary = item
		var model_id := int(m.get("id", 0))
		var mkind := str(m.get("kind", "bc"))
		var is_rl := mkind == "rl"
		var row := HBoxContainer.new()
		row.add_theme_constant_override("separation", 6)
		var info_box := VBoxContainer.new()
		info_box.add_theme_constant_override("separation", 2)
		info_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		var meta_dict: Dictionary = m.get("meta", {}) if typeof(m.get("meta", null)) == TYPE_DICTIONARY else {}
		var mode_suffix := ""
		var rtask := ""
		if is_rl:
			rtask = str(meta_dict.get("task", ""))
			var ract := str(meta_dict.get("action_mode", ""))
			if rtask != "":
				mode_suffix = " · %s%s" % [rtask, ("/" + ract) if ract != "" else ""]
		else:
			var om := str(meta_dict.get("obs_mode", ""))
			var am := str(meta_dict.get("action_mode", ""))
			if om != "":
				mode_suffix = " · %s/%s" % [om, am]
		var badge := UiKit.badge("RL" if is_rl else "BC", UiKit.ACCENT if is_rl else UiKit.ACCENT_GREEN)
		var title_label := UiKit.label("#%d  %s · %s 轮%s" % [
			model_id, str(m.get("name", "")),
			ApiUtil.fmt_num(m.get("epochs", null), 0), mode_suffix], 12, UiKit.TEXT)
		title_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		var head_row := UiKit.hbox([badge, title_label], 6)
		var meta_text := ""
		if is_rl:
			var ev_dict: Dictionary = meta_dict.get("eval", {}) if typeof(meta_dict.get("eval", null)) == TYPE_DICTIONARY else {}
			var sr_str := "—"
			var ret_str := "—"
			var dist_str := "—"
			if not ev_dict.is_empty():
				var sr_v = ev_dict.get("success_rate", null)
				if sr_v != null:
					sr_str = "%.0f%%" % (float(sr_v) * 100.0)
				ret_str = ApiUtil.fmt_num(ev_dict.get("mean_return", null), 2)
				var dist_v = ev_dict.get("mean_final_distance_m", null)
				if dist_v != null:
					dist_str = "%.1f mm" % (float(dist_v) * 1000.0)
			meta_text = "评估成功率=%s · 平均回报=%s · 误差=%s · %s" % [
				sr_str, ret_str, dist_str,
				ApiUtil.fmt_time(float(m.get("created_at", 0.0)))]
		else:
			meta_text = "train_loss=%s · val_loss=%s · %s" % [
				ApiUtil.fmt_num(m.get("train_loss", null), 6),
				ApiUtil.fmt_num(m.get("val_loss", null), 6),
				ApiUtil.fmt_time(float(m.get("created_at", 0.0)))]
		var meta_label := UiKit.mono(meta_text, 11, UiKit.TEXT_DIM)
		meta_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		info_box.add_child(head_row)
		info_box.add_child(meta_label)
		row.add_child(info_box)
		if is_rl:
			var rl_task_cap := rtask
			row.add_child(UiKit.button("评估 RL", func() -> void: _eval_rl(model_id, rl_task_cap), UiKit.ACCENT))
			row.add_child(UiKit.button("实时演示", func() -> void: _play_rl(model_id, rl_task_cap), UiKit.ACCENT_GREEN))
		else:
			row.add_child(UiKit.button("加载模型", func() -> void: _load_model(model_id), UiKit.ACCENT))
			row.add_child(UiKit.button("策略推理", func() -> void: _infer(model_id), UiKit.ACCENT_GREEN))
			row.add_child(UiKit.button("多回合评测", func() -> void: _eval_bc(model_id), UiKit.WARN))
		models_box.add_child(row)


func _load_model(model_id: int) -> void:
	_clear(model_result)
	infer_note.text = "正在加载模型 #%d…" % model_id
	infer_note.add_theme_color_override("font_color", UiKit.WARN)
	var r: Dictionary = await Api.post_json("/api/models/%d/load" % model_id, {})
	var err := ApiUtil.api_error(r)
	if err != "":
		infer_note.text = "加载模型失败：%s" % err
		infer_note.add_theme_color_override("font_color", UiKit.ERROR)
		model_result.add_child(UiKit.label("加载失败：%s" % err, 12, UiKit.ERROR))
		return
	var res: Dictionary = r.get("result", {})
	infer_note.text = "模型已加载：%s（obs_dim %s / act_dim %s）" % [
		str(res.get("name", "—")), ApiUtil.fmt_num(res.get("obs_dim", null), 0),
		ApiUtil.fmt_num(res.get("act_dim", null), 0)]
	infer_note.add_theme_color_override("font_color", UiKit.ACCENT_GREEN)
	var path_label := UiKit.label("加载成功：%s" % str(res.get("path", "")), 12, UiKit.TEXT_DIM)
	path_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	model_result.add_child(path_label)
	model_result.add_child(UiKit.label("val_loss %s · train_loss %s" % [
		ApiUtil.fmt_num(res.get("val_loss", null), 6),
		ApiUtil.fmt_num(res.get("train_loss", null), 6)], 12, UiKit.TEXT_DIM))


func _infer(model_id: int) -> void:
	if _inferring:
		infer_note.text = "已有推理在进行中，请等待完成。"
		infer_note.add_theme_color_override("font_color", UiKit.WARN)
		return
	_inferring = true
	_clear(model_result)
	var steps := int(infer_steps.value) if infer_steps != null else 80
	infer_note.text = "策略推理进行中：模型 #%d，%d 步 @ 10 Hz（真实 MuJoCo 步进）…" % [model_id, steps]
	infer_note.add_theme_color_override("font_color", UiKit.WARN)
	var r: Dictionary = await ApiUtil.post("/api/models/%d/infer" % model_id,
		{"steps": steps, "hz": 10}, ApiUtil.LONG_TIMEOUT)
	_inferring = false
	if not bool(r.get("ok", false)):
		var msg := ApiUtil.error_text(r)
		infer_note.text = "策略推理失败：%s" % msg
		infer_note.add_theme_color_override("font_color", UiKit.ERROR)
		model_result.add_child(UiKit.label("失败原因：%s" % msg, 12, UiKit.ERROR))
		return
	var res := ApiUtil.result_of(r)
	var success := bool(res.get("success", false))
	var eval_mode := str(res.get("eval_mode", ""))
	if eval_mode == "task_evaluator":
		var te: Dictionary = res.get("task_eval", {}) if typeof(res.get("task_eval", null)) == TYPE_DICTIONARY else {}
		var prog := int(round(float(te.get("progress", 0.0)) * 100.0))
		var reset_tag := "（已自动重置任务）" if bool(res.get("auto_reset", false)) else ""
		infer_note.text = "策略推理完成（TaskEvaluator）%s：%s（进度 %d%%），共 %s 步，耗时 %s。" % [
			reset_tag, "任务成功" if success else "未完成任务", prog,
			ApiUtil.fmt_num(res.get("steps", null), 0),
			ApiUtil.fmt_duration(float(res.get("elapsed_s", 0.0)))]
	else:
		infer_note.text = "策略推理完成：%s，共 %s 步，耗时 %s。" % [
			"成功（物体位移超过阈值）" if success else "未成功（物体位移不足）",
			ApiUtil.fmt_num(res.get("steps", null), 0),
			ApiUtil.fmt_duration(float(res.get("elapsed_s", 0.0)))]
	infer_note.add_theme_color_override("font_color", UiKit.ACCENT_GREEN if success else UiKit.WARN)
	model_result.add_child(UiKit.label("模型：%s" % str(res.get("model", "—")), 12, UiKit.TEXT))

	var disp: Dictionary = {}
	if typeof(res.get("object_displacement", null)) == TYPE_DICTIONARY:
		disp = res.get("object_displacement", {})
	if disp.is_empty():
		model_result.add_child(UiKit.dim("后端未返回物体位移数据。", 12))
	else:
		var parts := PackedStringArray()
		for oid in disp.keys():
			var dv = disp[oid]
			parts.append("%s: %s" % [str(oid), "—" if dv == null else ApiUtil.fmt_mm(float(dv), 1)])
		model_result.add_child(UiKit.label("物体位移：" + "　".join(parts), 12, UiKit.TEXT_DIM))

	var replay: Dictionary = {}
	if typeof(res.get("replay", null)) == TYPE_DICTIONARY:
		replay = res.get("replay", {})
	if replay.is_empty():
		model_result.add_child(UiKit.label("回放：后端未记录（record=false 或没有帧）", 12, UiKit.WARN))
	else:
		var replay_label := UiKit.label("回放：id %s · %s 帧 · %s" % [
			ApiUtil.fmt_id(replay.get("id", null)), ApiUtil.fmt_num(replay.get("n_frames", null), 0),
			str(replay.get("path", ""))], 12, UiKit.TEXT_DIM)
		replay_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		model_result.add_child(replay_label)
		model_result.add_child(UiKit.dim("可到「训练回放」标签页选择这条回放逐帧查看。", 11))


func _eval_bc(model_id: int) -> void:
	if _inferring:
		infer_note.text = "已有推理/评测在进行中，请等待完成。"
		infer_note.add_theme_color_override("font_color", UiKit.WARN)
		return
	_inferring = true
	_clear(model_result)
	infer_note.text = "多回合闭环评测中：模型 #%d，在 5 个未见随机种子上真跑 MuJoCo 并由 TaskEvaluator 判定…" % model_id
	infer_note.add_theme_color_override("font_color", UiKit.WARN)
	var r: Dictionary = await ApiUtil.post("/api/models/%d/eval" % model_id, {
		"episodes": 5,
		"eval_seed": 200,
		"randomize": true,
		"max_steps": 80,
	}, ApiUtil.LONG_TIMEOUT)
	_inferring = false
	if not bool(r.get("ok", false)):
		var msg := ApiUtil.error_text(r)
		infer_note.text = "多回合评测失败：%s" % msg
		infer_note.add_theme_color_override("font_color", UiKit.ERROR)
		model_result.add_child(UiKit.label("失败原因：%s" % msg, 12, UiKit.ERROR))
		return
	var res := ApiUtil.result_of(r)
	var sr := float(res.get("success_rate", 0.0))
	var ok_n := int(res.get("successes", 0))
	var tot_n := int(res.get("episodes", 0))
	infer_note.text = "BC 多回合闭环评测完成（%s）：成功率 %.0f%%（%d/%d 回合）· 平均 %.1f 步 · 耗时 %.1f s" % [
		str(res.get("task", "—")), sr * 100.0, ok_n, tot_n,
		float(res.get("mean_steps", 0.0)), float(res.get("elapsed_s", 0.0))]
	infer_note.add_theme_color_override("font_color", UiKit.ACCENT_GREEN if sr >= 0.7 else UiKit.WARN)
	var eps = res.get("per_episode", [])
	if typeof(eps) == TYPE_ARRAY:
		var parts := PackedStringArray()
		for item in eps:
			if typeof(item) == TYPE_DICTIONARY:
				var d: Dictionary = item
				parts.append("s%d:%s(%d%%)" % [
					int(d.get("seed", 0)),
					"✓" if bool(d.get("success", false)) else "✗",
					int(round(float(d.get("progress", 0.0)) * 100.0))])
		if not parts.is_empty():
			var detail_lbl := UiKit.mono("逐回合：" + "  ".join(parts), 11, UiKit.TEXT_DIM)
			detail_lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
			model_result.add_child(detail_lbl)


# ------------------------------------------------------------------ 工具
func _set_training(training: bool) -> void:
	_training = training
	_poll_accum = 0.0
	if start_btn != null:
		start_btn.disabled = training
		stop_btn.disabled = not training


func _set_train_status(text: String, color: Color) -> void:
	train_status.text = text
	train_status.add_theme_color_override("font_color", color)


func _on_log_toggled(on: bool) -> void:
	chart.log_scale = on
	chart.queue_redraw()


func _clear(parent: Node) -> void:
	for c in parent.get_children():
		parent.remove_child(c)
		c.queue_free()


func _on_connection(connected: bool) -> void:
	if not connected:
		if _training:
			_set_train_status("后端连接已断开（%s），训练状态可能不再更新。" % Api.last_error, UiKit.ERROR)
		return
	_refresh_demos()
	_refresh_models()
	_refresh_rl_tasks()


# ------------------------------------------------------------------ 强化学习
func _refresh_rl_tasks() -> void:
	if rl_task_opt == null:
		return
	var r: Dictionary = await Api.get_json("/api/rl/tasks")
	if r.has("detail"):
		rl_task_desc.text = "后端未提供 RL 接口（请重启后端到最新版本）"
		return
	_rl_tasks = r.get("tasks", [])
	rl_task_opt.clear()
	for t in _rl_tasks:
		rl_task_opt.add_item(str((t as Dictionary).get("name", "任务")))
	if rl_task_opt.item_count > 0:
		rl_task_opt.select(0)
		_on_rl_task_selected(0)
		_poll_rl_once()
	else:
		rl_task_desc.text = "后端未提供 RL 任务"


func _on_rl_task_selected(idx: int) -> void:
	if idx < 0 or idx >= _rl_tasks.size():
		return
	var t: Dictionary = _rl_tasks[idx]
	rl_task_desc.text = str(t.get("desc", ""))
	if rl_updates != null and not _rl_running:
		var tid := str(t.get("id", "reach"))
		rl_updates.value = 250.0 if tid == "push" else 300.0


func _rl_selected_task() -> String:
	var idx := rl_task_opt.selected
	if idx < 0 or idx >= _rl_tasks.size():
		return "reach"
	return str((_rl_tasks[idx] as Dictionary).get("id", "reach"))


func _start_rl() -> void:
	if _rl_running:
		return
	var task := _rl_selected_task()
	rl_start_btn.disabled = true
	rl_commit_btn.disabled = true
	_rl_commit_done = false
	rl_status.text = "RL 状态：正在启动 %s …" % task
	var r: Dictionary = await Api.post_json("/api/rl/start", {
		"task": task,
		"seed": int(rl_seed.value),
		"config": {"total_updates": int(rl_updates.value)},
	})
	var err := ApiUtil.api_error(r)
	if err != "":
		rl_start_btn.disabled = false
		rl_status.text = "RL 启动失败：%s" % err
		return
	_rl_running = true
	rl_stop_btn.disabled = false
	_apply_rl_status(r.get("result", {}))


func _stop_rl() -> void:
	var r: Dictionary = await Api.post_json("/api/rl/stop", {})
	var err := ApiUtil.api_error(r)
	if err != "":
		rl_status.text = "停止 RL 失败：%s" % err
		return
	_apply_rl_status(r.get("result", r))


func _poll_rl_once() -> void:
	if _rl_polling:
		return
	_rl_polling = true
	var r: Dictionary = await Api.get_json("/api/rl/status")
	_rl_polling = false
	if r.has("detail"):
		rl_status.text = "RL 状态读取失败：后端接口不存在"
		return
	_apply_rl_status(r)


func _poll_rl() -> void:
	if _rl_polling:
		return
	_rl_polling = true
	var r: Dictionary = await Api.get_json("/api/rl/status")
	_rl_polling = false
	if not _rl_running and not r.has("curve"):
		return
	_apply_rl_status(r)


func _apply_rl_status(st: Dictionary) -> void:
	if st.is_empty():
		rl_status.text = "RL 状态：空闲"
		return
	var state := str(st.get("state", "idle"))
	_rl_running = state == "running"
	rl_stop_btn.disabled = not _rl_running
	if _rl_running:
		rl_start_btn.disabled = true
	else:
		rl_start_btn.disabled = false
	var curve: Array = st.get("curve", [])
	var pts: Array = []
	for c in curve:
		if typeof(c) != TYPE_DICTIONARY:
			continue
		var d: Dictionary = c
		pts.append({
			"epoch": int(d.get("update", pts.size() + 1)),
			"mean_return": float(d.get("mean_return", 0.0)),
			"success_rate": float(d.get("success_rate", 0.0)) * 100.0,
		})
	rl_chart.set_points(pts)
	var upd := int(st.get("update", 0))
	var total := int(st.get("total_updates", 0))
	var msg := str(st.get("message", ""))
	rl_status.text = "RL 状态：%s · %d/%d 轮 · 回合 %d · 步数 %d · %.1fs" % [
		_rl_state_zh(state), upd, total, int(st.get("episodes", 0)), int(st.get("steps", 0)),
		float(st.get("elapsed_s", 0.0))]
	if msg != "":
		rl_status.text += "\n" + msg
	if not pts.is_empty():
		var last: Dictionary = pts[pts.size() - 1]
		rl_metrics.text = "平均回报：%.2f   成功率：%.0f%%" % [
			float(last["mean_return"]), float(last["success_rate"])]
	var ev = st.get("eval")
	if ev is Dictionary and not (ev as Dictionary).is_empty():
		var e: Dictionary = ev
		rl_metrics.text += "   |   评估成功率：%.0f%%（%d 回合，回报 %.2f）" % [
			float(e.get("success_rate", 0.0)) * 100.0, int(e.get("episodes", 0)),
			float(e.get("mean_return", 0.0))]
	if state == "failed":
		rl_commit_btn.disabled = true
	elif st.get("model_path") != null and not _rl_commit_done:
		rl_commit_btn.disabled = false
	if state in ["done", "stopped", "failed"]:
		_rl_running = false


func _rl_state_zh(s: String) -> String:
	match s:
		"idle": return "空闲"
		"running": return "训练中"
		"done": return "已完成"
		"stopped": return "已停止"
		"failed": return "失败"
		_: return s


func _commit_rl() -> void:
	rl_commit_btn.disabled = true
	var r: Dictionary = await Api.post_json("/api/rl/commit", {})
	var err := ApiUtil.api_error(r)
	if err != "":
		rl_commit_btn.disabled = false
		rl_status.text = "保存 RL 模型失败：%s" % err
		return
	var res: Dictionary = r.get("result", {})
	_rl_commit_done = true
	rl_metrics.text = "已保存 RL 模型 #%d：%s（%s）" % [
		int(res.get("model_id", 0)), str(res.get("model_path", "")), str(res.get("note", ""))]
	_refresh_models()


func _set_rl_action_busy(busy: bool) -> void:
	if rl_eval_btn != null:
		rl_eval_btn.disabled = busy
	if rl_play_btn != null:
		rl_play_btn.disabled = busy


func _eval_rl(model_id: int = -1, model_task: String = "") -> void:
	if rl_eval_btn != null and rl_eval_btn.disabled:
		return
	_set_rl_action_busy(true)
	var sel_task := model_task if model_task != "" else _rl_selected_task()
	var seed_base := 2000 if sel_task == "push" else 1000
	var eval_seed := seed_base + (int(rl_seed.value) if rl_seed != null else 0)
	rl_status.text = "RL 模型评估中（%s · 固定 eval_seed=%d）：在真实 MuJoCo 里跑 10 个新回合…" % [sel_task, eval_seed]
	var body := {"episodes": 10, "eval_seed": eval_seed}
	if model_id > 0:
		body["model_id"] = model_id
	else:
		body["task"] = sel_task
	var r: Dictionary = await ApiUtil.post("/api/rl/infer", body, ApiUtil.LONG_TIMEOUT)
	_set_rl_action_busy(false)
	if not bool(r.get("ok", false)):
		rl_status.text = "RL 评估失败：%s" % ApiUtil.error_text(r)
		return
	var res := ApiUtil.result_of(r)
	var ev: Dictionary = res.get("eval", {}) if typeof(res.get("eval", null)) == TYPE_DICTIONARY else {}
	var ev_dist_v = ev.get("mean_final_distance_m", null)
	var ev_dist_str := "—" if ev_dist_v == null else ("%.1f mm" % (float(ev_dist_v) * 1000.0))
	rl_metrics.text = "RL 模型 #%d（%s · %s）评估：成功率 %.0f%%（%d 回合，平均回报 %.2f，平均误差 %s，%.1f 步）" % [
		int(res.get("model_id", 0)), str(res.get("model", "")), str(res.get("task", sel_task)),
		float(ev.get("success_rate", 0.0)) * 100.0, int(ev.get("episodes", 0)),
		float(ev.get("mean_return", 0.0)), ev_dist_str,
		float(ev.get("mean_length", 0.0))]
	rl_status.text = "RL 评估完成（%s · eval_seed=%d）。" % [str(res.get("task", sel_task)), eval_seed]


func _play_rl(model_id: int = -1, model_task: String = "") -> void:
	if rl_play_btn != null and rl_play_btn.disabled:
		return
	_set_rl_action_busy(true)
	var sel_task := model_task if model_task != "" else _rl_selected_task()
	rl_status.text = "RL 实机演示（%s）：策略正在实时控制机械臂执行任务（看左侧 3D 视图）…" % sel_task
	var body := {}
	if model_id > 0:
		body["model_id"] = model_id
	else:
		body["task"] = sel_task
	var r: Dictionary = await ApiUtil.post("/api/rl/play", body, ApiUtil.LONG_TIMEOUT)
	_set_rl_action_busy(false)
	if not bool(r.get("ok", false)):
		rl_status.text = "RL 实机演示失败：%s" % ApiUtil.error_text(r)
		return
	var res := ApiUtil.result_of(r)
	var raw_replay = res.get("replay", {})
	var replay: Dictionary = raw_replay if typeof(raw_replay) == TYPE_DICTIONARY else {}
	var target_v = res.get("target", [0.0, 0.0, 0.0])
	var target: Array = target_v if (typeof(target_v) == TYPE_ARRAY and (target_v as Array).size() >= 3) else [0.0, 0.0, 0.0]
	var rtask := str(res.get("task", sel_task))
	var err_label := "物体距目标区" if rtask == "push" else "末端误差"
	var rid_v = replay.get("id", null)
	var rid_int := int(rid_v) if rid_v != null else 0
	rl_metrics.text = "RL 实机演示（%s）：%s · %s %.1f mm · %d 步 · %.1f s · 目标(%.0f, %.0f, %.0f) mm · 回放 #%d" % [
		rtask,
		"成功" if bool(res.get("success", false)) else "未达标",
		err_label,
		float(res.get("final_distance_m", 0.0)) * 1000.0, int(res.get("steps", 0)),
		float(res.get("elapsed_s", 0.0)),
		float(target[0]) * 1000.0, float(target[1]) * 1000.0, float(target[2]) * 1000.0,
		rid_int]
	if rid_v != null:
		rl_status.text = "RL 实机演示（%s）已生成回放 #%d，可到「回放」页查看机械臂运动过程。" % [rtask, rid_int]
	else:
		rl_status.text = "RL 实机演示（%s）已结束。" % rtask

