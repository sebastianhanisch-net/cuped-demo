"""Presets: Vollständigkeit, gültige Werte, Einrasten der Permalink-Werte."""

import cup_constants as C
import cup_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP) == set(C.PRESET_ORDER)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_slider_bounds_and_on_the_grid():
    for preset in C.PRESETS.values():
        assert C.Z_MIN <= preset["z"] <= C.Z_MAX
        assert abs((preset["z"] - C.Z_MIN) / C.Z_STEP - round((preset["z"] - C.Z_MIN) / C.Z_STEP)) < 1e-9
        assert C.N_MIN <= preset["n"] <= C.N_MAX and (preset["n"] - C.N_MIN) % C.N_STEP == 0
        assert C.L_MIN <= preset["l"] <= C.L_MAX
        assert 0 <= preset["pop"] < len(C.POPULATIONS) and 0 <= preset["cov"] < len(C.COV_MODES)
        assert 0 <= preset["seed"] <= C.SEED_MAX


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_labels_are_complete():
    assert set(C.POPULATION_LABELS) == set(C.POPULATION_SHAPES) == set(C.POPULATIONS)
    assert set(C.COV_LABELS) == set(C.COV_MODES)


def test_permalink_values_are_clamped_and_snapped_to_the_slider_grid():
    z_spec = P.SETTING_SPECS["z_slider"]
    assert P.clamp_to_spec(z_spec, 1.27) == 1.2 or P.clamp_to_spec(z_spec, 1.27) == 1.4
    assert P.clamp_to_spec(z_spec, 9.0) == 1.8 and P.clamp_to_spec(z_spec, 0.1) == 1.0
    n_spec = P.SETTING_SPECS["n_slider"]
    assert P.clamp_to_spec(n_spec, 33) == 30 and P.clamp_to_spec(n_spec, 1) == 10 and P.clamp_to_spec(n_spec, 9999) == 100
    l_spec = P.SETTING_SPECS["l_slider"]
    assert P.clamp_to_spec(l_spec, 0) == 1 and P.clamp_to_spec(l_spec, 99) == 6
    assert P.clamp_to_spec(P.SETTING_SPECS["pop_radio"], 7) == 2
