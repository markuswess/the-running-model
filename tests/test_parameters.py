from the_running_model.parameters import Parameters


def test_parameter_values_are_converted_to_float():
    params = Parameters()
    params.pace.value = "5"
    assert params.pace.value == 5.0
    assert params.values()["pace"] == 5.0


def test_invalid_parameter_value_keeps_previous_value():
    params = Parameters()
    params.tau.value = ""
    assert params.tau.value == 0.5
    params.tau.value = "not a number"
    assert params.tau.value == 0.5


def test_parameters_share_one_observable_per_key():
    params = Parameters()
    assert params["pace"] is params.pace
    assert params.value("h_start") == 50.0
