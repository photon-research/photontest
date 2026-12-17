from photontest.app_services.services.expression_validator import validate_expression


def test_validator_accepts_aggregate_functions():
    r = validate_expression("#rank(MA(V*C,30)) > 10")
    assert r.valid is True
    assert not any("Unknown function" in w.message for w in r.warnings)


def test_validator_accepts_grouped_aggregate_functions():
    r = validate_expression("#bysect(#rank(MA(V*C,30))) <= 10 & #oneperdate(BarDate) > 0")
    assert r.valid is True
    assert not any("Unknown function" in w.message for w in r.warnings)








