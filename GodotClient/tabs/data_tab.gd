extends VBoxContainer
## 标签页：实验数据。
## 实验、运行记录、示教、模型、训练记录、Benchmark 全部来自后端数据库的真实记录，
## 本页只做汇总展示，并提供新建实验与运行 Benchmark 两个真实操作。

const UiKit = preload("res://ui/ui_kit.gd")
const ApiUtil = preload("res://ui/api_util.gd")

var tabs: TabContainer
var pages: Dictionary = {}       # key -> {"page","toolbar","summary","table"}

var exp_name: LineEdit
var exp_notes: LineEdit
var exp_note: Label
var bench_task_opt: OptionButton
var bench_btn: Button
var bench_note: Label
var bench_result: VBoxContainer

var _bench_tasks: Array = []
var _busy_bench := false

# ---- 课程分页（/api/courses · 16 课 · 4 个阶段）
var course_progress: ProgressBar
var course_status: Label
var course_lessons: Array = []
var course_rows: Dictionary = {}          # lesson_id -> {badge, evidence, button, passed}
var course_stage_headers: Dictionary = {} # level -> 阶段小标题右上角的「本阶段 x/y」
var _busy_course: Dictionary = {}         # lesson_id -> true（检查请求进行中）


func _ready() -> void:
	add_theme_constant_override("separation", 8)
	_build()
	# 诊断/验收用：EAI_COURSE_FIRST=1 时把「课程」分页设为默认分页（便于截图核对）。
	if OS.get_environment("EAI_COURSE_FIRST") == "1" and pages.has("课程"):
		tabs.current_tab = tabs.get_tab_count() - 1
	Api.connection_changed.connect(_on_connection)
	await refresh_all()


# ------------------------------------------------------------------ 构建
func _build() -> void:
	var scroll := UiKit.scroll()
	add_child(scroll)
	var root := VBoxContainer.new()
	root.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	root.add_theme_constant_override("separation", 8)
	scroll.add_child(root)

	root.add_child(UiKit.section("科研数据总览（全部来自后端 SQLite 记录）"))
	var top := VBoxContainer.new()
	top.add_theme_constant_override("separation", 4)
	top.add_child(UiKit.hbox([
		UiKit.button("刷新全部", refresh_all, UiKit.ACCENT_GREEN),
	]))
	top.add_child(UiKit.dim(
		"所有数据均实时来自后端本地数据库，记录每次实验、示教、模型训练与评测结果，缺失字段以「—」展示。"))
	root.add_child(UiKit.panel(top))

	tabs = TabContainer.new()
	tabs.custom_minimum_size = Vector2(0, 480)
	tabs.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	root.add_child(tabs)

	_build_experiments_page()
	_build_runs_page()
	_build_demos_page()
	_build_models_page()
	_build_training_page()
	_build_benchmark_page()
	_build_course_page()


## 生成一个数据页：工具条 + （可选附加区）+ 可滚动的表格区。
func _make_page(title: String, extra: Control = null) -> Dictionary:
	var page := VBoxContainer.new()
	page.name = title
	page.add_theme_constant_override("separation", 4)
	var toolbar := HBoxContainer.new()
	toolbar.add_theme_constant_override("separation", 6)
	page.add_child(toolbar)
	var summary := UiKit.label("尚未读取", 12, UiKit.TEXT_DIM)
	summary.clip_text = true
	summary.custom_minimum_size = Vector2(90, 0)
	summary.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	toolbar.add_child(summary)
	if extra != null:
		page.add_child(extra)
	var scroll := ScrollContainer.new()
	scroll.custom_minimum_size = Vector2(0, 380)
	scroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_AUTO
	scroll.vertical_scroll_mode = ScrollContainer.SCROLL_MODE_AUTO
	page.add_child(scroll)
	var table := VBoxContainer.new()
	table.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	scroll.add_child(table)
	tabs.add_child(page)
	return {"page": page, "toolbar": toolbar, "summary": summary, "table": table}


func _build_experiments_page() -> void:
	var extra := VBoxContainer.new()
	extra.add_theme_constant_override("separation", 2)
	var form := HBoxContainer.new()
	form.add_theme_constant_override("separation", 6)
	exp_name = UiKit.line_edit("", "实验名称")
	exp_name.custom_minimum_size = Vector2(140, 28)
	exp_notes = UiKit.line_edit("", "备注")
	exp_notes.custom_minimum_size = Vector2(170, 28)
	form.add_child(exp_name)
	form.add_child(exp_notes)
	form.add_child(UiKit.button("新建实验", _create_experiment, UiKit.ACCENT_GREEN))
	extra.add_child(form)
	exp_note = UiKit.label("", 12, UiKit.TEXT_DIM)
	exp_note.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	extra.add_child(exp_note)
	var holder := _make_page("实验", extra)
	var toolbar: HBoxContainer = holder["toolbar"]
	toolbar.add_child(UiKit.button("刷新", _load_experiments))
	pages["实验"] = holder


func _build_runs_page() -> void:
	var holder := _make_page("运行记录")
	var toolbar: HBoxContainer = holder["toolbar"]
	toolbar.add_child(UiKit.button("刷新", _load_runs))
	pages["运行记录"] = holder


func _build_demos_page() -> void:
	var holder := _make_page("示教")
	var toolbar: HBoxContainer = holder["toolbar"]
	toolbar.add_child(UiKit.button("刷新", _load_demos))
	pages["示教"] = holder


func _build_models_page() -> void:
	var holder := _make_page("模型")
	var toolbar: HBoxContainer = holder["toolbar"]
	toolbar.add_child(UiKit.button("刷新", _load_models))
	pages["模型"] = holder


func _build_training_page() -> void:
	var holder := _make_page("训练")
	var toolbar: HBoxContainer = holder["toolbar"]
	toolbar.add_child(UiKit.button("刷新", _load_training))
	pages["训练"] = holder


func _build_benchmark_page() -> void:
	var extra := VBoxContainer.new()
	extra.add_theme_constant_override("separation", 2)
	bench_note = UiKit.label("", 12, UiKit.TEXT_DIM)
	bench_note.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	extra.add_child(bench_note)
	bench_result = VBoxContainer.new()
	bench_result.add_theme_constant_override("separation", 2)
	extra.add_child(bench_result)
	var holder := _make_page("Benchmark", extra)
	var toolbar: HBoxContainer = holder["toolbar"]
	bench_task_opt = OptionButton.new()
	bench_task_opt.custom_minimum_size = Vector2(150, 28)
	toolbar.add_child(UiKit.label("任务", 12, UiKit.TEXT_DIM))
	toolbar.add_child(bench_task_opt)
	bench_btn = UiKit.button("运行 Benchmark", _run_benchmark, UiKit.ACCENT_GREEN)
	toolbar.add_child(bench_btn)
	toolbar.add_child(UiKit.button("刷新", _load_benchmarks))
	pages["Benchmark"] = holder


## 第 7 个分页：课程（GET /api/courses，按 level 分组，16 课/4 阶段）。
func _build_course_page() -> void:
	var extra := VBoxContainer.new()
	extra.add_theme_constant_override("separation", 4)
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 8)
	row.add_child(UiKit.label("总进度", 12, UiKit.TEXT_DIM))
	course_progress = ProgressBar.new()
	course_progress.custom_minimum_size = Vector2(0, 18)
	course_progress.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	course_progress.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	course_progress.show_percentage = true
	course_progress.min_value = 0.0
	course_progress.max_value = 16.0
	course_progress.value = 0.0
	var bar_bg := StyleBoxFlat.new()
	bar_bg.bg_color = UiKit.BG_INPUT
	bar_bg.set_corner_radius_all(4)
	course_progress.add_theme_stylebox_override("background", bar_bg)
	var bar_fill := StyleBoxFlat.new()
	bar_fill.bg_color = UiKit.ACCENT_GREEN
	bar_fill.set_corner_radius_all(4)
	course_progress.add_theme_stylebox_override("fill", bar_fill)
	course_progress.add_theme_color_override("font_color", UiKit.TEXT)
	row.add_child(course_progress)
	extra.add_child(row)
	course_status = UiKit.label("系统内建 16 节实操课程（4 个阶段），每课可随时检查当前完成度。",
		11, UiKit.TEXT_DIM)
	course_status.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	extra.add_child(course_status)
	var holder := _make_page("课程", extra)
	var toolbar: HBoxContainer = holder["toolbar"]
	toolbar.add_child(UiKit.button("刷新课程", _load_courses, UiKit.ACCENT_GREEN))
	pages["课程"] = holder


# ------------------------------------------------------------------ 表格
func _fill_table(key: String, headers: Array, widths: Array, rows: Array, empty_text: String) -> void:
	if not pages.has(key):
		return
	var holder: Dictionary = pages[key]
	var table: VBoxContainer = holder.get("table", null)
	var summary: Label = holder.get("summary", null)
	if table == null:
		return
	for c in table.get_children():
		table.remove_child(c)
		c.queue_free()
	if summary != null:
		summary.text = "%d 条记录" % rows.size()
	if rows.is_empty():
		table.add_child(UiKit.dim(empty_text, 12))
		return
	var grid := GridContainer.new()
	grid.columns = headers.size()
	grid.add_theme_constant_override("h_separation", 10)
	grid.add_theme_constant_override("v_separation", 2)
	for i in range(headers.size()):
		var h := UiKit.label(str(headers[i]), 12, UiKit.ACCENT)
		h.custom_minimum_size = Vector2(float(widths[i]), 0)
		grid.add_child(h)
	for row in rows:
		var cells: Array = row
		for i in range(headers.size()):
			var text := str(cells[i]) if i < cells.size() else ""
			var l := UiKit.label(text, 11, UiKit.TEXT)
			l.custom_minimum_size = Vector2(float(widths[i]), 0)
			l.clip_text = true
			l.tooltip_text = text
			grid.add_child(l)
	table.add_child(grid)


# ------------------------------------------------------------------ 读取
func refresh_all() -> void:
	await _load_experiments()
	await _load_runs()
	await _load_demos()
	await _load_models()
	await _load_training()
	await _load_benchmarks()
	await _load_courses()


func _load_experiments() -> void:
	var r: Dictionary = await ApiUtil.fetch_array("/api/experiments")
	if not bool(r.get("ok", false)):
		_fill_table("实验", ["id", "名称", "备注", "创建时间", "更新时间"],
			[26, 84, 104, 114, 114], [], "读取失败：%s" % ApiUtil.error_text(r))
		return
	var rows: Array = []
	for item in (r.get("items", []) as Array):
		if typeof(item) != TYPE_DICTIONARY:
			continue
		var d: Dictionary = item
		rows.append([ApiUtil.fmt_id(d.get("id", null)), str(d.get("name", "")), str(d.get("notes", "")),
			ApiUtil.fmt_time(float(d.get("created_at", 0.0))),
			ApiUtil.fmt_time(float(d.get("updated_at", 0.0)))])
	_fill_table("实验", ["id", "名称", "备注", "创建时间", "更新时间"],
		[26, 84, 104, 114, 114], rows, "还没有实验记录：填写名称与备注后点「新建实验」。")


func _create_experiment() -> void:
	var name := exp_name.text.strip_edges()
	if name == "":
		exp_note.text = "请先填写实验名称。"
		exp_note.add_theme_color_override("font_color", UiKit.ERROR)
		return
	exp_note.text = "正在新建实验…"
	exp_note.add_theme_color_override("font_color", UiKit.WARN)
	var r: Dictionary = await Api.post_json("/api/experiments",
		{"name": name, "notes": exp_notes.text.strip_edges()})
	var err := ApiUtil.api_error(r)
	if err != "":
		exp_note.text = "新建实验失败：%s" % err
		exp_note.add_theme_color_override("font_color", UiKit.ERROR)
		return
	var res: Dictionary = r.get("result", {})
	exp_note.text = "已新建实验「%s」（id %s）。" % [str(res.get("name", name)), ApiUtil.fmt_id(res.get("id", null))]
	exp_note.add_theme_color_override("font_color", UiKit.ACCENT_GREEN)
	exp_name.text = ""
	exp_notes.text = ""
	await _load_experiments()


func _load_runs() -> void:
	var r: Dictionary = await ApiUtil.fetch_array("/api/runs")
	if not bool(r.get("ok", false)):
		_fill_table("运行记录", ["id", "类型", "标签", "开始", "结束", "成功", "指标"],
			[40, 80, 120, 125, 125, 48, 200], [], "读取失败：%s" % ApiUtil.error_text(r))
		return
	var rows: Array = []
	for item in (r.get("items", []) as Array):
		if typeof(item) != TYPE_DICTIONARY:
			continue
		var d: Dictionary = item
		var ended = d.get("ended_at", null)
		var metrics: Dictionary = {}
		if typeof(d.get("metrics", null)) == TYPE_DICTIONARY:
			metrics = d.get("metrics", {})
		rows.append([ApiUtil.fmt_id(d.get("id", null)), str(d.get("kind", "")), str(d.get("label", "")),
			ApiUtil.fmt_time(float(d.get("started_at", 0.0))),
			"进行中" if ended == null else ApiUtil.fmt_time(float(ended)),
			"—" if d.get("success", null) == null else ("成功" if bool(d.get("success")) else "失败"),
			ApiUtil.fmt_num(metrics, 3)])
	_fill_table("运行记录", ["id", "类型", "标签", "开始", "结束", "成功", "指标"],
		[40, 80, 120, 125, 125, 48, 200], rows, "还没有运行记录。")


func _load_demos() -> void:
	var r: Dictionary = await ApiUtil.fetch_array("/api/demos")
	if not bool(r.get("ok", false)):
		_fill_table("示教", ["id", "名称", "任务", "帧数", "时长", "成功", "创建时间"],
			[40, 160, 90, 60, 80, 48, 130], [], "读取失败：%s" % ApiUtil.error_text(r))
		return
	var rows: Array = []
	for item in (r.get("items", []) as Array):
		if typeof(item) != TYPE_DICTIONARY:
			continue
		var d: Dictionary = item
		rows.append([ApiUtil.fmt_id(d.get("id", null)), str(d.get("name", "")), str(d.get("task", "")),
			str(int(d.get("n_frames", 0))),
			ApiUtil.fmt_duration(float(d.get("duration_s", 0.0))),
			"是" if bool(d.get("success", false)) else "否",
			ApiUtil.fmt_time(float(d.get("created_at", 0.0)))])
	_fill_table("示教", ["id", "名称", "任务", "帧数", "时长", "成功", "创建时间"],
		[40, 160, 90, 60, 80, 48, 130], rows, "还没有示教记录：到「示教系统」录制一段。")


func _load_models() -> void:
	var r: Dictionary = await ApiUtil.fetch_array("/api/models")
	if not bool(r.get("ok", false)):
		_fill_table("模型", ["id", "名称", "kind", "epochs", "train_loss", "val_loss", "创建时间"],
			[40, 150, 60, 70, 90, 90, 130], [], "读取失败：%s" % ApiUtil.error_text(r))
		return
	var rows: Array = []
	for item in (r.get("items", []) as Array):
		if typeof(item) != TYPE_DICTIONARY:
			continue
		var d: Dictionary = item
		rows.append([ApiUtil.fmt_id(d.get("id", null)), str(d.get("name", "")), str(d.get("kind", "")),
			ApiUtil.fmt_num(d.get("epochs", null), 0),
			ApiUtil.fmt_num(d.get("train_loss", null), 6),
			ApiUtil.fmt_num(d.get("val_loss", null), 6),
			ApiUtil.fmt_time(float(d.get("created_at", 0.0)))])
	_fill_table("模型", ["id", "名称", "kind", "epochs", "train_loss", "val_loss", "创建时间"],
		[40, 150, 60, 70, 90, 90, 130], rows, "模型库为空：完成一次训练并落库后会出现。")


func _load_training() -> void:
	var r: Dictionary = await ApiUtil.fetch_array("/api/training/runs")
	if not bool(r.get("ok", false)):
		_fill_table("训练", ["id", "状态", "开始", "结束", "模型", "train_loss", "val_loss", "曲线点数"],
			[40, 80, 125, 125, 60, 90, 90, 70], [], "读取失败：%s" % ApiUtil.error_text(r))
		return
	var rows: Array = []
	for item in (r.get("items", []) as Array):
		if typeof(item) != TYPE_DICTIONARY:
			continue
		var d: Dictionary = item
		var ended = d.get("ended_at", null)
		var curve: Array = []
		if typeof(d.get("curve", null)) == TYPE_ARRAY:
			curve = d.get("curve", [])
		rows.append([ApiUtil.fmt_id(d.get("id", null)), str(d.get("status", "")),
			ApiUtil.fmt_time(float(d.get("started_at", 0.0))),
			"—" if ended == null else ApiUtil.fmt_time(float(ended)),
			ApiUtil.fmt_num(d.get("model_id", null), 0),
			ApiUtil.fmt_num(d.get("final_train_loss", null), 6),
			ApiUtil.fmt_num(d.get("final_val_loss", null), 6),
			str(curve.size())])
	_fill_table("训练", ["id", "状态", "开始", "结束", "模型", "train_loss", "val_loss", "曲线点数"],
		[40, 80, 125, 125, 60, 90, 90, 70], rows, "还没有训练记录。")


func _load_benchmarks() -> void:
	var r: Dictionary = await Api.get_json("/api/benchmarks")
	var err := ApiUtil.api_error(r)
	if err != "":
		_fill_table("Benchmark", ["任务", "名称", "尝试", "成功", "成功率", "平均耗时", "最快成功"],
			[100, 130, 60, 60, 80, 90, 100], [], "读取失败：%s" % err)
		return
	var tasks: Array = []
	if typeof(r.get("tasks", null)) == TYPE_ARRAY:
		tasks = r.get("tasks", [])
	var records: Array = []
	if typeof(r.get("records", null)) == TYPE_ARRAY:
		records = r.get("records", [])
	var stats: Dictionary = {}
	if typeof(r.get("stats", null)) == TYPE_DICTIONARY:
		stats = r.get("stats", {})
	if not tasks.is_empty():
		_bench_tasks = tasks
		var keep := bench_task_opt.selected
		bench_task_opt.clear()
		for t in tasks:
			if typeof(t) != TYPE_DICTIONARY:
				continue
			var td: Dictionary = t
			bench_task_opt.add_item("%s（%s）" % [str(td.get("name", "")), str(td.get("key", ""))])
			bench_task_opt.set_item_metadata(bench_task_opt.item_count - 1, str(td.get("key", "")))
		if keep >= 0 and keep < bench_task_opt.item_count:
			bench_task_opt.selected = keep
	var rows: Array = []
	for t in tasks:
		if typeof(t) != TYPE_DICTIONARY:
			continue
		var td: Dictionary = t
		var key := str(td.get("key", ""))
		var st: Dictionary = {}
		if typeof(stats.get(key, null)) == TYPE_DICTIONARY:
			st = stats.get(key, {})
		var attempts := int(st.get("attempts", 0))
		var rate := "—" if attempts == 0 else "%s%%" % ApiUtil.fmt_num(
			float(st.get("success_rate", 0.0)) * 100.0, 1)
		var avg := "—" if attempts == 0 else ApiUtil.fmt_duration(float(st.get("avg_duration_s", 0.0)))
		var best = st.get("best_duration_s", null)
		rows.append([key, str(td.get("name", "")), str(attempts),
			str(int(st.get("successes", 0))), rate, avg,
			"—" if best == null else ApiUtil.fmt_duration(float(best))])
	_fill_table("Benchmark", ["任务", "名称", "尝试", "成功", "成功率", "平均耗时", "最快成功"],
		[100, 130, 60, 60, 80, 90, 100], rows, "后端未返回 Benchmark 任务列表。")
	# 历史记录接在统计表后面
	var holder: Dictionary = pages.get("Benchmark", {})
	var table: VBoxContainer = holder.get("table", null)
	if table == null or records.is_empty():
		return
	table.add_child(UiKit.separator())
	table.add_child(UiKit.label("历史记录（最近 %d 条）" % records.size(), 12, UiKit.ACCENT))
	var grid := GridContainer.new()
	grid.columns = 6
	grid.add_theme_constant_override("h_separation", 10)
	grid.add_theme_constant_override("v_separation", 2)
	for header in ["id", "任务", "结果", "耗时", "误差", "时间"]:
		var h := UiKit.label(str(header), 12, UiKit.ACCENT)
		h.custom_minimum_size = Vector2(100, 0)
		grid.add_child(h)
	for item in records:
		if typeof(item) != TYPE_DICTIONARY:
			continue
		var d: Dictionary = item
		var err_m = d.get("error_m", null)
		var cells := [ApiUtil.fmt_id(d.get("id", null)), str(d.get("task", "")),
			"成功" if bool(d.get("success", false)) else "失败",
			ApiUtil.fmt_duration(float(d.get("duration_s", 0.0))),
			"—" if err_m == null else ApiUtil.fmt_mm(float(err_m), 1),
			ApiUtil.fmt_time(float(d.get("created_at", 0.0)))]
		for i in range(cells.size()):
			var l := UiKit.label(str(cells[i]), 11, UiKit.TEXT)
			l.custom_minimum_size = Vector2(100, 0)
			l.clip_text = true
			grid.add_child(l)
	table.add_child(grid)


func _run_benchmark() -> void:
	if _busy_bench:
		return
	var idx := bench_task_opt.selected
	if idx < 0 or idx >= bench_task_opt.item_count:
		bench_note.text = "请先选择要运行的 Benchmark 任务。"
		bench_note.add_theme_color_override("font_color", UiKit.ERROR)
		return
	var meta = bench_task_opt.get_item_metadata(idx)
	var task := "" if meta == null else str(meta)
	if task == "":
		return
	_busy_bench = true
	bench_btn.disabled = true
	bench_note.text = "Benchmark「%s」进行中：后端会加载场景、真实抓取/放置并统计结果，可能需要数十秒到数分钟…" % task
	bench_note.add_theme_color_override("font_color", UiKit.WARN)
	for c in bench_result.get_children():
		bench_result.remove_child(c)
		c.queue_free()
	var r: Dictionary = await ApiUtil.post("/api/benchmarks/run", {"task": task}, ApiUtil.LONG_TIMEOUT)
	_busy_bench = false
	bench_btn.disabled = false
	if not bool(r.get("ok", false)):
		bench_note.text = "Benchmark 运行失败：%s" % ApiUtil.error_text(r)
		bench_note.add_theme_color_override("font_color", UiKit.ERROR)
		return
	var res := ApiUtil.result_of(r)
	var success := bool(res.get("success", false))
	bench_note.text = "Benchmark「%s」完成：%s，耗时 %s。" % [
		task, "成功" if success else "失败",
		ApiUtil.fmt_duration(float(res.get("duration_s", 0.0)))]
	bench_note.add_theme_color_override("font_color", UiKit.ACCENT_GREEN if success else UiKit.WARN)
	var summary_lbl := UiKit.label("任务：%s（%s）· 误差：%s" % [
		str(res.get("name", task)), task,
		"—" if res.get("error_m", null) == null else ApiUtil.fmt_mm(float(res.get("error_m")), 1)],
		12, UiKit.TEXT)
	summary_lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	summary_lbl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	bench_result.add_child(summary_lbl)
	var metrics: Dictionary = {}
	if typeof(res.get("metrics", null)) == TYPE_DICTIONARY:
		metrics = res.get("metrics", {})
	if not metrics.is_empty():
		for key in metrics.keys():
			var ml := UiKit.label("metrics.%s = %s" % [str(key),
				_format_metric_value(str(key), metrics[key])], 11, UiKit.TEXT_DIM)
			ml.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
			ml.size_flags_horizontal = Control.SIZE_EXPAND_FILL
			bench_result.add_child(ml)
	var stats: Dictionary = {}
	if typeof(res.get("stats", null)) == TYPE_DICTIONARY:
		stats = res.get("stats", {})
	if not stats.is_empty():
		var attempts := int(stats.get("attempts", 0))
		var rate := 0.0 if attempts == 0 else float(stats.get("success_rate", 0.0)) * 100.0
		var st_lbl := UiKit.label("该任务累计：%d 次尝试 · %d 次成功 · 成功率 %s%% · 平均耗时 %s" % [
			attempts, int(stats.get("successes", 0)), ApiUtil.fmt_num(rate, 1),
			ApiUtil.fmt_duration(float(stats.get("avg_duration_s", 0.0)))], 12, UiKit.TEXT_DIM)
		st_lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		st_lbl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		bench_result.add_child(st_lbl)
	await _load_benchmarks()
	await _load_runs()


func _format_metric_value(key: String, val) -> String:
	if key == "task_eval" and typeof(val) == TYPE_DICTIONARY:
		var ev: Dictionary = val
		var ok_txt := "通过" if bool(ev.get("satisfied", false)) else "未通过"
		var prog := int(round(float(ev.get("progress", 0.0)) * 100.0))
		var details := PackedStringArray()
		var preds = ev.get("predicates", [])
		if typeof(preds) == TYPE_ARRAY:
			for p in preds:
				if typeof(p) == TYPE_DICTIONARY:
					var pd: Dictionary = p
					var d := str(pd.get("detail", "")).strip_edges()
					if d != "":
						details.append(("%s %s" % ["✓" if bool(pd.get("passed", false)) else "✗", d]))
		if details.is_empty():
			return "%s（进度 %d%%）" % [ok_txt, prog]
		return "%s（进度 %d%%）：%s" % [ok_txt, prog, "；".join(details)]
	if typeof(val) == TYPE_DICTIONARY or typeof(val) == TYPE_ARRAY:
		var s := JSON.stringify(val)
		return s.substr(0, 180) + "…" if s.length() > 180 else s
	return ApiUtil.fmt_num(val, 4)


func _on_connection(connected: bool) -> void:
	if connected:
		refresh_all()


# ------------------------------------------------------------------ 课程
## GET /api/courses → {lessons:[{id,level,title,goal,steps[],passed,evidence}]}
func _load_courses() -> void:
	var r: Dictionary = await ApiUtil.fetch_dict("/api/courses")
	var table: VBoxContainer = _course_table()
	if table == null:
		return
	if not bool(r.get("ok", false)):
		course_lessons = []
		_clear_courses()
		var msg := ApiUtil.error_text(r)
		course_status.text = "读取课程失败：%s" % msg
		course_status.add_theme_color_override("font_color", UiKit.ERROR)
		table.add_child(UiKit.dim("读取失败：%s" % msg, 12))
		_update_course_progress()
		return
	var data: Dictionary = r.get("data", {})
	var lessons: Array = []
	if typeof(data.get("lessons", null)) == TYPE_ARRAY:
		lessons = data.get("lessons", [])
	course_lessons = lessons
	_render_courses()
	course_status.text = "课程已刷新：%d 课 · %d 个阶段。点每课的「检查完成情况」会用后端统计实时判定。" % [
		course_lessons.size(), course_stage_headers.size()]
	course_status.add_theme_color_override("font_color", UiKit.TEXT_DIM)


func _course_table() -> VBoxContainer:
	var holder: Dictionary = pages.get("课程", {})
	if holder.is_empty():
		return null
	return holder.get("table", null)


func _clear_courses() -> void:
	course_rows.clear()
	course_stage_headers.clear()
	var table := _course_table()
	if table == null:
		return
	for c in table.get_children():
		table.remove_child(c)
		c.queue_free()


func _render_courses() -> void:
	var table := _course_table()
	if table == null:
		return
	_clear_courses()
	if course_lessons.is_empty():
		table.add_child(UiKit.dim("后端没有返回课程数据。", 12))
		_update_course_progress()
		return
	var stage_index := 0
	var current_level := ""
	var stage_box: VBoxContainer = null
	for item in course_lessons:
		if typeof(item) != TYPE_DICTIONARY:
			continue
		var d: Dictionary = item
		var level := str(d.get("level", "未分组"))
		if level != current_level:
			current_level = level
			stage_index += 1
			if stage_index > 1:
				table.add_child(UiKit.spacer(6))
			var header := HBoxContainer.new()
			header.add_theme_constant_override("separation", 10)
			header.add_child(UiKit.label("阶段 %d · %s" % [stage_index, level], 13, UiKit.ACCENT))
			var count := UiKit.label("", 11, UiKit.TEXT_DIM)
			header.add_child(count)
			course_stage_headers[level] = count
			table.add_child(header)
			stage_box = VBoxContainer.new()
			stage_box.add_theme_constant_override("separation", 3)
			stage_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
			table.add_child(stage_box)
		if stage_box == null:
			continue
		stage_box.add_child(_make_lesson_card(d))
	_update_course_progress()


func _make_lesson_card(d: Dictionary) -> PanelContainer:
	var lesson_id := str(d.get("id", ""))
	var passed := bool(d.get("passed", false))
	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 2)

	var head := HBoxContainer.new()
	head.add_theme_constant_override("separation", 8)
	var badge := UiKit.label("● 已通过" if passed else "○ 未通过", 12,
		UiKit.ACCENT_GREEN if passed else UiKit.TEXT_DIM)
	badge.custom_minimum_size = Vector2(66, 0)
	head.add_child(badge)
	head.add_child(UiKit.label(str(d.get("title", "")), 13,
		UiKit.ACCENT_GREEN if passed else UiKit.TEXT))
	head.add_child(UiKit.label("(%s)" % lesson_id, 10, UiKit.TEXT_DIM))
	var flex := Control.new()
	flex.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	head.add_child(flex)
	var check_btn := UiKit.button("检查完成情况", func() -> void: _check_course(lesson_id), UiKit.ACCENT)
	check_btn.custom_minimum_size = Vector2(104, 26)
	head.add_child(check_btn)
	box.add_child(head)

	var goal := UiKit.label("目标：%s" % str(d.get("goal", "")), 11, UiKit.TEXT_DIM)
	goal.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	box.add_child(goal)

	var steps: Array = []
	if typeof(d.get("steps", null)) == TYPE_ARRAY:
		steps = d.get("steps", [])
	if not steps.is_empty():
		var lines := PackedStringArray()
		for i in steps.size():
			lines.append("  %d) %s" % [i + 1, str(steps[i])])
		var steps_label := UiKit.label("\n".join(lines), 11, UiKit.TEXT_DIM)
		steps_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		box.add_child(steps_label)

	var evidence := UiKit.label("证据：%s" % str(d.get("evidence", "—")), 11,
		UiKit.ACCENT_GREEN if passed else UiKit.WARN)
	evidence.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	box.add_child(evidence)

	course_rows[lesson_id] = {
		"badge": badge, "evidence": evidence, "button": check_btn, "passed": passed,
	}
	return UiKit.panel(box, 6)


## POST /api/courses/{id}/check → {id,title,passed,evidence}，只刷新该行。
func _check_course(lesson_id: String) -> void:
	if lesson_id == "" or _busy_course.has(lesson_id):
		return
	_busy_course[lesson_id] = true
	var row: Dictionary = course_rows.get(lesson_id, {})
	var btn: Button = row.get("button", null)
	if btn != null:
		btn.disabled = true
	course_status.text = "正在检查课程 %s …" % lesson_id
	course_status.add_theme_color_override("font_color", UiKit.WARN)
	var r: Dictionary = await ApiUtil.post("/api/courses/%s/check" % lesson_id, {})
	_busy_course.erase(lesson_id)
	if btn != null and is_instance_valid(btn):
		btn.disabled = false
	var res: Dictionary = ApiUtil.result_of(r)
	if res.is_empty():
		var msg := ApiUtil.error_text(r)
		course_status.text = "检查课程 %s 失败：%s" % [lesson_id, msg]
		course_status.add_theme_color_override("font_color", UiKit.ERROR)
		var ev: Label = row.get("evidence", null)
		if ev != null and is_instance_valid(ev):
			ev.text = "检查失败：%s" % msg
			ev.add_theme_color_override("font_color", UiKit.ERROR)
		return
	_apply_lesson_result(lesson_id, res)
	var ok := bool(res.get("passed", false))
	course_status.text = "课程「%s」%s · 证据：%s" % [
		str(res.get("title", lesson_id)), "已通过" if ok else "未通过",
		str(res.get("evidence", ""))]
	course_status.add_theme_color_override("font_color",
		UiKit.ACCENT_GREEN if ok else UiKit.WARN)


func _apply_lesson_result(lesson_id: String, res: Dictionary) -> void:
	var passed := bool(res.get("passed", false))
	for item in course_lessons:
		if typeof(item) == TYPE_DICTIONARY and str((item as Dictionary).get("id", "")) == lesson_id:
			var d: Dictionary = item
			d["passed"] = passed
			d["evidence"] = str(res.get("evidence", ""))
			break
	var row: Dictionary = course_rows.get(lesson_id, {})
	if not row.is_empty():
		var badge: Label = row.get("badge", null)
		if badge != null and is_instance_valid(badge):
			badge.text = "● 已通过" if passed else "○ 未通过"
			badge.add_theme_color_override("font_color",
				UiKit.ACCENT_GREEN if passed else UiKit.TEXT_DIM)
		var ev: Label = row.get("evidence", null)
		if ev != null and is_instance_valid(ev):
			ev.text = "证据：%s" % str(res.get("evidence", "—"))
			ev.add_theme_color_override("font_color",
				UiKit.ACCENT_GREEN if passed else UiKit.WARN)
		row["passed"] = passed
	_update_course_progress()


func _update_course_progress() -> void:
	var total := course_lessons.size()
	var passed := 0
	var per_level: Dictionary = {}
	for item in course_lessons:
		if typeof(item) != TYPE_DICTIONARY:
			continue
		var d: Dictionary = item
		var level := str(d.get("level", ""))
		if not per_level.has(level):
			per_level[level] = [0, 0]
		var acc: Array = per_level[level]
		acc[1] = int(acc[1]) + 1
		if bool(d.get("passed", false)):
			acc[0] = int(acc[0]) + 1
			passed += 1
	if course_progress != null:
		course_progress.max_value = maxf(float(total), 1.0)
		course_progress.value = float(passed)
	var holder: Dictionary = pages.get("课程", {})
	var summary: Label = holder.get("summary", null)
	if summary != null:
		summary.text = "已通过 %d/%d 课" % [passed, total]
		summary.add_theme_color_override("font_color",
			UiKit.ACCENT_GREEN if total > 0 and passed >= total else UiKit.TEXT_DIM)
	for level in course_stage_headers.keys():
		var label: Label = course_stage_headers[level]
		if label == null or not is_instance_valid(label):
			continue
		var acc: Array = per_level.get(level, [0, 0])
		label.text = "本阶段 %d/%d" % [int(acc[0]), int(acc[1])]
		label.add_theme_color_override("font_color",
			UiKit.ACCENT_GREEN if int(acc[0]) >= int(acc[1]) and int(acc[1]) > 0 else UiKit.TEXT_DIM)
