extends Node
## godot --headless --path GodotClient res://tests/control_smoke.tscn
## 默认使用模拟快照。仅在独立的本地测试后端上设置 EAI_PORT 和 EAI_CONTROL_INTEGRATION=1。

var failures := 0

func check(condition: bool, description: String) -> void:
	if not condition:
		failures += 1
		push_error(description)

func _ready() -> void:
	var integration := OS.get_environment("EAI_CONTROL_INTEGRATION") == "1"
	if not integration:
		Api.set_process(false)
		Api._ws = null
		Api.host = "127.0.0.1"
		Api.port = 1
	elif Api.host != "127.0.0.1" or Api.port == Api.DEFAULT_PORT:
		push_error("联动测试需要独立的本地仿真端口")
		get_tree().quit(1)
		return
	OS.set_environment("EAI_NO_WELCOME", "1")
	var main = load("res://main.tscn").instantiate()
	add_child(main)
	var panel = main.tab_container.get_child(0).get_child(0)
	if integration:
		await _test_backend(main, panel)
	else:
		_test_controls(main, panel)
	await get_tree().create_timer(0.3).timeout
	print("CONTROL_SMOKE integration=", integration, " failures=", failures)
	get_tree().quit(1 if failures else 0)

func _test_controls(main, panel) -> void:
	var limits := []
	var joints := []
	for i in 6:
		limits.append({"min_rad": -2.96706, "max_rad": 2.96706})
		joints.append({"pos": 0.0, "vel": 0.0})
	var state := {"joints": joints}
	AppState._on_state(state)
	panel._on_model({"robot": {"joints": limits}})
	check(panel._live_pending < 0, "加载关节限位不应产生运动命令")
	panel.live_check.button_pressed = false
	check(panel.apply_btn.visible, "手动模式应显示应用按钮")
	panel.joint_sliders[0].value = 12.5
	panel.joint_spins[1].value = 24.0
	AppState._on_state(state)
	check(is_equal_approx(panel.joint_spins[0].value, 12.5), "手动模式应保留半度目标")
	check(is_equal_approx(panel.joint_sliders[1].value, 24.0), "多关节输入不应被快照覆盖")
	panel._sync_from_state()
	check(is_zero_approx(panel.joint_spins[0].value), "读取角度应放弃草稿")
	panel.live_check.button_pressed = true
	check(not panel.apply_btn.visible, "实时模式不需要应用按钮")
	panel.joint_sliders[0].value = 14.5
	panel.joint_sliders[1].value = 28.0
	AppState._on_state(state)
	check(is_equal_approx(panel.joint_spins[0].value, 14.5), "快速连续拖动时不得丢失前一个关节目标")
	check(panel._live_pending >= 0, "真实输入应产生待发送目标")
	Api.cmd("robot.stop", {})
	check(panel._live_pending < 0, "停止后不能再发送待处理目标")
	Api._set_connected(true)
	main._demo_motion()
	check(main._demo_running, "启动演示应提供停止入口")
	Api.cmd("sim.reset", {})
	check(not main._demo_running, "重置应中断演示")
	main._demo_motion()
	Api._set_connected(false)
	check(not main._demo_running, "断线后演示应立即取消")
	main._set_cam("top")
	main._on_model({"display": {}})
	check(main.lab_view.cam_mode == "top", "收到模型不能覆盖选定视角")
	var steps := [{"key": "move", "done": true}, {"key": "fk", "done": false}]
	main._apply_progress({"steps": steps})
	main.quest_action.pressed.emit()
	check(main.tab_container.current_tab == 1, "正运动学任务应打开运动学页")
	steps[1].done = true
	main._apply_progress({"steps": steps})
	main.quest_action.pressed.emit()
	check(main.tab_container.current_tab == 9, "完成任务后应前往数据页")

func _test_backend(main, panel) -> void:
	var deadline := Time.get_ticks_msec() + 5000
	while Api.state_count < 4 and Time.get_ticks_msec() < deadline:
		await get_tree().process_frame
	check(Api.connected and Api.state_count >= 4, "没有收到仿真快照")
	if failures:
		return
	var before := await Api.get_json("/api/progress")
	check(not before.get("steps", []).is_empty(), "无法读取初始进度")
	if failures:
		return
	var count := int(before.steps[0].count)
	panel.live_check.button_pressed = false
	panel.joint_sliders[0].value = 7.5
	await get_tree().create_timer(0.4).timeout
	check(is_equal_approx(panel.joint_spins[0].value, 7.5), "手动目标被实时快照重置")
	await panel._apply_all()
	await get_tree().create_timer(1.0).timeout
	var actual := rad_to_deg(float(AppState.joints()[0].pos))
	check(absf(actual - 7.5) < 0.6, "仿真未到达手动目标")
	main.demo_btn.pressed.emit()
	await get_tree().create_timer(0.25).timeout
	main.stop_btn.pressed.emit()
	await get_tree().create_timer(1.7).timeout
	var after := await Api.get_json("/api/progress")
	var delta_count := int(after.steps[0].count) - count
	print("J1=", actual, " motion_count_delta=", delta_count)
	check(delta_count == 2, "应只有一次手动应用和一次演示运动")
	check(not AppState.motion().get("active", true), "停止后不应继续演示")
