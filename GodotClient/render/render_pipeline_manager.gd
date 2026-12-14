extends RefCounted
## 统一渲染画质与管线管理器（RenderPipelineManager）。
##
## 彻底消除 project.godot / main.gd / lab_view.gd 间的 MSAA+FXAA / 阴影 / GI 冲突，
## 统一提供 4 档画质预设并自动适配 Forward+ 与 GL Compatibility 后端：
##   0 · 极速（Low）     : 0.85x + FXAA(关MSAA) + 1024 Hard + 关GI/SSAO/SSR/Glow + 开接触阴影
##   1 · 均衡（Balanced）: 1.0x  + MSAA 2x      + 2048 SoftLow + SSAO + 轻Glow   + 关接触阴影（默认）
##   2 · 真实（High）    : 1.0x  + MSAA 4x      + 2048 PCSS Med + SDFGI(2)+SSAO+SSR(24)+Glow
##   3 · 影视（Ultra）   : 1.0x  + MSAA 4x      + 4096 PCSS High + SDFGI(4)+SSIL+SSAO+SSR(48)+Glow

const PRESET_LOW := 0
const PRESET_BALANCED := 1
const PRESET_HIGH := 2
const PRESET_ULTRA := 3

const PRESET_LABELS: Array[String] = [
	"画质·极速",
	"画质·均衡",
	"画质·真实",
	"画质·影视",
]

var _viewport: Viewport = null
var _env: Environment = null
var _key_light: DirectionalLight3D = null
var _contact_shadow_cb: Callable = Callable()
var _preset: int = PRESET_BALANCED
var _rendering_method: String = "forward_plus"
var _contact_shadows_active: bool = false
var _manual_override: bool = false


func setup(
	viewport: Viewport,
	env: Environment,
	key_light: DirectionalLight3D,
	contact_shadow_cb: Callable = Callable()
) -> void:
	_viewport = viewport
	_env = env
	_key_light = key_light
	_contact_shadow_cb = contact_shadow_cb
	_rendering_method = RenderingServer.get_current_rendering_method()

	# 允许通过 EAI_QUALITY（新，0..3）或 EAI_GI（旧，0..3）环境变量覆盖默认预设
	var env_q := OS.get_environment("EAI_QUALITY").strip_edges()
	if env_q == "":
		env_q = OS.get_environment("EAI_GI").strip_edges()
	if env_q != "" and env_q.is_valid_int():
		_preset = clampi(env_q.to_int(), PRESET_LOW, PRESET_ULTRA)
		_manual_override = true
	elif _is_compatibility():
		_preset = PRESET_LOW
	else:
		_preset = PRESET_BALANCED
	apply()


func preset() -> int:
	return _preset


func rendering_method() -> String:
	return _rendering_method


func contact_shadows_enabled() -> bool:
	return _contact_shadows_active


func set_preset(level: int, manual: bool = true) -> int:
	_preset = clampi(level, PRESET_LOW, PRESET_ULTRA)
	if manual:
		_manual_override = true
	apply()
	return _preset


## 与后端 settings.low_end_mode 联动（主动切换低配模式时自动切到极速/均衡，仍允许手动再覆盖）。
func sync_low_end_mode(low_end: bool, force: bool = true) -> int:
	if not force and _manual_override:
		return _preset
	_preset = PRESET_LOW if low_end else PRESET_BALANCED
	if _is_compatibility() and _preset > PRESET_LOW:
		_preset = PRESET_LOW
	apply()
	return _preset


func _is_compatibility() -> bool:
	return _rendering_method == "gl_compatibility"


func _is_dummy_or_headless() -> bool:
	return DisplayServer.get_name() == "headless" or _rendering_method == ""


func apply() -> void:
	var compat := _is_compatibility()
	var eff := PRESET_LOW if compat else _preset

	if _viewport != null and is_instance_valid(_viewport):
		match eff:
			PRESET_LOW:
				_viewport.scaling_3d_mode = Viewport.SCALING_3D_MODE_BILINEAR
				_viewport.scaling_3d_scale = 0.85
				_viewport.msaa_3d = Viewport.MSAA_DISABLED
				_viewport.screen_space_aa = Viewport.SCREEN_SPACE_AA_FXAA
			PRESET_BALANCED:
				_viewport.scaling_3d_mode = Viewport.SCALING_3D_MODE_BILINEAR
				_viewport.scaling_3d_scale = 1.0
				_viewport.msaa_3d = Viewport.MSAA_2X
				_viewport.screen_space_aa = Viewport.SCREEN_SPACE_AA_DISABLED
			PRESET_HIGH, PRESET_ULTRA:
				_viewport.scaling_3d_mode = Viewport.SCALING_3D_MODE_BILINEAR
				_viewport.scaling_3d_scale = 1.0
				_viewport.msaa_3d = Viewport.MSAA_4X
				_viewport.screen_space_aa = Viewport.SCREEN_SPACE_AA_DISABLED

	# 阴影分辨率与软阴影滤波（无头 dummy 驱动下跳过 RenderingServer 阴影贴图重建）
	if not _is_dummy_or_headless():
		match eff:
			PRESET_LOW:
				RenderingServer.directional_shadow_atlas_set_size(1024, true)
				RenderingServer.directional_soft_shadow_filter_set_quality(
					RenderingServer.SHADOW_QUALITY_HARD)
				RenderingServer.positional_soft_shadow_filter_set_quality(
					RenderingServer.SHADOW_QUALITY_HARD)
			PRESET_BALANCED:
				RenderingServer.directional_shadow_atlas_set_size(2048, true)
				RenderingServer.directional_soft_shadow_filter_set_quality(
					RenderingServer.SHADOW_QUALITY_SOFT_LOW)
				RenderingServer.positional_soft_shadow_filter_set_quality(
					RenderingServer.SHADOW_QUALITY_SOFT_LOW)
			PRESET_HIGH:
				RenderingServer.directional_shadow_atlas_set_size(2048, true)
				RenderingServer.directional_soft_shadow_filter_set_quality(
					RenderingServer.SHADOW_QUALITY_SOFT_MEDIUM)
				RenderingServer.positional_soft_shadow_filter_set_quality(
					RenderingServer.SHADOW_QUALITY_SOFT_MEDIUM)
			PRESET_ULTRA:
				RenderingServer.directional_shadow_atlas_set_size(4096, true)
				RenderingServer.directional_soft_shadow_filter_set_quality(
					RenderingServer.SHADOW_QUALITY_SOFT_HIGH)
				RenderingServer.positional_soft_shadow_filter_set_quality(
					RenderingServer.SHADOW_QUALITY_SOFT_HIGH)

	if _key_light != null and is_instance_valid(_key_light):
		match eff:
			PRESET_LOW:
				_key_light.shadow_enabled = true
				_key_light.set("light_angular_distance", 0.0)
			PRESET_BALANCED:
				_key_light.shadow_enabled = true
				_key_light.set("light_angular_distance", 0.22)
			PRESET_HIGH:
				_key_light.shadow_enabled = true
				_key_light.set("light_angular_distance", 0.35)
			PRESET_ULTRA:
				_key_light.shadow_enabled = true
				_key_light.set("light_angular_distance", 0.45)

	if _env != null:
		# SSAO
		_env.ssao_enabled = (eff >= PRESET_BALANCED) and not compat
		if _env.ssao_enabled:
			_env.ssao_radius = 0.45
			_env.ssao_intensity = 1.6 if eff == PRESET_BALANCED else 1.85
			_env.ssao_power = 1.5
			_env.ssao_detail = 0.65

		# Glow
		_env.glow_enabled = (eff >= PRESET_BALANCED) and not compat
		if _env.glow_enabled:
			_env.glow_intensity = 0.30 if eff == PRESET_BALANCED else 0.45
			_env.glow_bloom = 0.05 if eff == PRESET_BALANCED else 0.08
			_env.glow_hdr_threshold = 0.96

		# SSR
		_env.ssr_enabled = (eff >= PRESET_HIGH) and not compat
		if _env.ssr_enabled:
			_env.ssr_max_steps = 48 if eff == PRESET_ULTRA else 24
			_env.ssr_fade_in = 0.10
			_env.ssr_fade_out = 2.0
			_env.ssr_depth_tolerance = 0.4

		# SDFGI & SSIL
		var sdfgi_on := (eff >= PRESET_HIGH) and not compat
		_env.sdfgi_enabled = sdfgi_on
		_env.sdfgi_use_occlusion = sdfgi_on
		_env.sdfgi_read_sky_light = sdfgi_on
		if sdfgi_on:
			var ultra := eff == PRESET_ULTRA
			_env.sdfgi_cascades = 4 if ultra else 2
			_env.sdfgi_cascade0_distance = 4.0 if ultra else 3.0
			_env.sdfgi_min_cell_size = 0.06 if ultra else 0.10
			_env.sdfgi_max_distance = 12.0 if ultra else 8.0
			_env.sdfgi_bounce_feedback = 1.0 if ultra else 0.6
			_env.sdfgi_y_scale = 2 if ultra else 0
			_env.sdfgi_energy = 1.0
		_env.ssil_enabled = (eff == PRESET_ULTRA) and not compat
		if _env.ssil_enabled:
			_env.ssil_radius = 0.35
			_env.ssil_intensity = 1.2

	# 仅在极速档或 Compatibility 后端开启假接触阴影贴片，Forward+ 均衡及以上用真实阴影 + SSAO
	_contact_shadows_active = (eff == PRESET_LOW) or compat
	if _contact_shadow_cb.is_valid():
		_contact_shadow_cb.call(_contact_shadows_active)

	if OS.get_environment("EAI_PROPS_DEBUG") != "":
		print("RenderPipeline preset=%d(%s) method=%s contact_shadows=%s" % [
			_preset, PRESET_LABELS[_preset], _rendering_method, str(_contact_shadows_active)])
