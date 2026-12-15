extends Node3D
## 3D 实验室显示门面（LabView，轻量协调层 <250 行）。
## 所有物理位姿均来自后端 MuJoCo（本端零物理计算、零运动预测），内部职责由
## GodotClient/render/ 子系统承载：EnvironmentBuilder / SceneGraphRenderer /
## StateInterpolator / RenderPipelineManager / CameraRig / PhysicsDebugOverlay / ViewportInteraction。

signal cameras_changed(camera_names: Array)
signal object_picked(object_id: String)

const Coord = preload("res://render/coordinate_bridge.gd")
const EnvBuilderScript = preload("res://render/environment_builder.gd")
const SceneGraphScript = preload("res://render/scene_graph_renderer.gd")
const InterpolatorScript = preload("res://render/state_interpolator.gd")
const PipelineScript = preload("res://render/render_pipeline_manager.gd")
const CameraRigScript = preload("res://render/camera_rig.gd")
const DebugOverlayScript = preload("res://render/physics_debug_overlay.gd")
const InteractionScript = preload("res://render/viewport_interaction.gd")

# 公开兼容属性（与既有 main.gd / 测试脚本完全兼容）
var body_nodes: Dictionary:
	get: return scene_graph.body_nodes if scene_graph != null else {}
var body_specs: Array:
	get: return scene_graph.body_specs if scene_graph != null else []
var show_labels: bool:
	get: return scene_graph.show_labels if scene_graph != null else false
	set(v): set_labels_visible(v)
var camera: Camera3D:
	get: return camera_rig.camera if camera_rig != null else null
var wrist_cam: Camera3D:
	get: return camera_rig.wrist_cam if camera_rig != null else null
var cam_mode: String:
	get: return str(camera_rig.cam_mode) if camera_rig != null else "orbit"
	set(v): set_camera_mode(v)

var last_state: Dictionary = {}
var env_builder: Node3D = null
var scene_graph: Node3D = null
var interpolator: RefCounted = null
var pipeline: RefCounted = null
var camera_rig: Node3D = null
var debug_overlay: Node3D = null
var interaction: Node3D = null


func _ready() -> void:
	env_builder = EnvBuilderScript.new()
	env_builder.name = "EnvironmentBuilder"
	add_child(env_builder)
	scene_graph = SceneGraphScript.new()
	scene_graph.name = "SceneGraph"
	add_child(scene_graph)
	camera_rig = CameraRigScript.new()
	camera_rig.name = "CameraRig"
	camera_rig.cameras_changed.connect(func(names: Array): cameras_changed.emit(names))
	add_child(camera_rig)
	debug_overlay = DebugOverlayScript.new()
	debug_overlay.name = "PhysicsDebugOverlay"
	add_child(debug_overlay)
	debug_overlay.bind_scene_graph(scene_graph)
	interaction = InteractionScript.new()
	interaction.name = "ViewportInteraction"
	interaction.object_picked.connect(func(oid: String):
		AppState.select_object(oid)
		object_picked.emit(oid))
	add_child(interaction)
	interaction.bind(scene_graph, camera_rig)
	interpolator = InterpolatorScript.new()
	pipeline = PipelineScript.new()
	pipeline.setup(get_viewport(), env_builder.get_environment(), env_builder.get_key_light(),
		Callable(scene_graph, "set_contact_shadows_enabled"))


func build(display: Dictionary, scene: Dictionary) -> void:
	if scene_graph == null or env_builder == null or camera_rig == null:
		return
	var prev_mode: String = str(camera_rig.cam_mode)
	if debug_overlay != null:
		debug_overlay.clear_scene_refs()
	camera_rig.clear_mujoco_cameras()
	scene_graph.build(display, scene)
	env_builder.build_table_frame(scene)
	camera_rig.mount_mujoco_cameras(display.get("cameras", []), scene_graph.body_nodes, self)
	if interaction != null:
		interaction.update_scene_bounds(scene)
	if interpolator != null:
		interpolator.reset()
	camera_rig.set_mode(prev_mode)


func apply_state(state: Dictionary, snap: bool = false) -> void:
	last_state = state
	if env_builder != null:
		env_builder.update_status_ring(state)
	if debug_overlay != null:
		debug_overlay.update_from_state(state)
	if interpolator != null:
		interpolator.push_state(state, -1.0, snap)
		if snap or not interpolator.enabled or bool(state.get("paused", false)):
			var sampled: Dictionary = interpolator.sample()
			if not sampled.is_empty():
				_apply_sampled(sampled)


func apply_replay_state(frame: Dictionary) -> void:
	apply_state({
		"bodies": frame.get("bodies", []),
		"tcp": frame.get("tcp", {}),
		"objects": frame.get("objects", []),
		"paused": true,
	}, true)


func _apply_sampled(sampled: Dictionary) -> void:
	if scene_graph == null:
		return
	var bodies_pose: Dictionary = sampled.get("bodies", {})
	if not bodies_pose.is_empty():
		scene_graph.apply_poses(bodies_pose)
	if bool(sampled.get("has_tcp", false)):
		scene_graph.update_tcp(sampled["tcp_pos"] as Vector3)


static func mj_transform(pos: Array, quat: Array) -> Transform3D:
	return Coord.mj_body_transform(pos, quat)


func set_labels_visible(on: bool) -> void:
	if scene_graph != null: scene_graph.set_labels_visible(on)


func set_collision_wireframe(on: bool) -> void:
	if scene_graph != null: scene_graph.set_collision_wireframe(on)


func set_debug_option(key: String, on: bool) -> void:
	match key:
		"collision_wireframe": set_collision_wireframe(on)
		"contacts":
			if debug_overlay != null: debug_overlay.set_contacts_visible(on)
			Api.send_subscribe({"contacts": on})
		"collision_highlight":
			if debug_overlay != null: debug_overlay.set_collision_highlight_enabled(on)
		"gizmos":
			if debug_overlay != null: debug_overlay.set_gizmos_visible(on)
		"trajectory":
			if debug_overlay != null:
				debug_overlay.set_trajectory_visible(on)
				debug_overlay.set_rl_target_visible(on)
		"interpolation": set_interpolation_enabled(on)


func set_debug_markers(markers: Dictionary) -> void:
	if debug_overlay != null: debug_overlay.set_debug_markers(markers)


func set_planned_trajectory(tcp_path_mj: Array) -> void:
	if debug_overlay != null: debug_overlay.set_planned_trajectory(tcp_path_mj)


func select_object(object_id: String) -> void:
	if interaction != null: interaction.set_selected_object(object_id)


func set_interpolation_enabled(on: bool) -> void:
	if interpolator != null: interpolator.set_enabled(on)


func is_interpolation_enabled() -> bool:
	return interpolator.enabled if interpolator != null else true


func set_environment_style(style: String) -> void:
	if env_builder != null: env_builder.set_style(style)


func set_quality_preset(level: int, manual: bool = true) -> int:
	return pipeline.set_preset(level, manual) if pipeline != null else clampi(level, 0, 3)


func quality_preset() -> int:
	return pipeline.preset() if pipeline != null else 1


func sync_low_end_mode(low_end: bool, force: bool = true) -> int:
	return pipeline.sync_low_end_mode(low_end, force) if pipeline != null else (0 if low_end else 1)


func is_low_end() -> bool:
	return quality_preset() == 0


func apply_performance_profile(low_end: bool) -> void:
	sync_low_end_mode(low_end, true)


func set_gi_quality(level: int) -> int: return set_quality_preset(level, true)
func gi_quality() -> int: return quality_preset()
func set_camera_mode(mode: String) -> void:
	if camera_rig != null: camera_rig.set_mode(mode)
func camera_mode_name() -> String:
	return camera_rig.mode_label() if camera_rig != null else "orbit"
func mujoco_camera_names() -> Array[String]:
	return camera_rig.mujoco_camera_names() if camera_rig != null else []
func reset_camera_view() -> void:
	if camera_rig != null: camera_rig.reset_view()


func focus_selected_or_workspace() -> void:
	if camera_rig == null:
		return
	var sel = interaction.selected_world_pos() if interaction != null else null
	camera_rig.focus_point(sel as Vector3 if sel != null else Vector3(0.32, 0.16, 0.0),
		0.55 if sel != null else 1.15)


func _process(delta: float) -> void:
	if env_builder != null: env_builder.tick(delta)
	if interpolator != null:
		var sampled: Dictionary = interpolator.sample()
		if not sampled.is_empty():
			_apply_sampled(sampled)
	if camera_rig != null: camera_rig.tick(delta)
	if debug_overlay != null: debug_overlay.tick(delta)
	if interaction != null: interaction.tick(delta)


func _input(event: InputEvent) -> void:
	if camera_rig != null: camera_rig.handle_global_input(event)
	if interaction != null: interaction.handle_global_input(event)


func handle_viewport_input(event: InputEvent, container_size: Vector2 = Vector2.ZERO) -> void:
	if interaction != null and interaction.handle_viewport_input(event, container_size):
		return
	if camera_rig != null:
		camera_rig.handle_viewport_input(event)
