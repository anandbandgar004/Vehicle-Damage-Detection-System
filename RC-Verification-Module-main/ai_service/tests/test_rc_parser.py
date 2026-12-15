from app.rc_parser import parse


def test_parse_template_fields():
    result = parse([
        "Registration Certificate",
        "Vehicle No: MH12AB1234",
        "Owner: Rahul Sharma",
        "Brand: Honda",
        "Model: City",
        "Color: White",
        "Chassis: MAKH1234567890123",
    ])

    assert result == {
        "vehicle_number": "MH12AB1234",
        "owner_name": "Rahul Sharma",
        "brand": "Honda",
        "model": "City",
        "color": "White",
        "chassis_number": "MAKH1234567890123",
    }


def test_parse_rejects_invalid_vehicle_and_chassis_values():
    result = parse([
        "Vehicle No: invalid",
        "Chassis: too-short",
    ])

    assert result["vehicle_number"] is None
    assert result["chassis_number"] is None


def test_parse_accepts_synthetic_registration_value():
    result = parse(["Vehicle No: KAZORV2558"])

    assert result["vehicle_number"] == "KAZORV2558"


def test_parse_normalises_plate_digit_substitution():
    result = parse(["Vehicle No: PB02PCS686"])

    assert result["vehicle_number"] == "PB02PC9686"


def test_parse_normalises_separated_chassis_number():
    result = parse(["Chassis: VWU8SDY/72TLRTKASV"])

    assert result["chassis_number"] == "VWU8SDY72TLRTKASV"


def test_parse_normalises_ambiguous_vin_characters():
    result = parse(["Chassis: CSG7OSY72TLRTKASV"])

    assert result["chassis_number"] == "CSG70SY72TLRTKASV"


def test_parse_returns_last_six_for_incomplete_labelled_chassis():
    result = parse(["Chassis: PRST/3JCEWTCJ1VZP"])

    assert result["chassis_number"] == "CJ1VZP"


def test_parse_ensemble_votes_across_variants():
    from app.rc_parser import parse_ensemble

    result = parse_ensemble({
        "enhanced": ["Vehicle No: MH12AB1234", "Brand: Honda"],
        "clahe": ["Vehicle No: MH12AB1234", "Brand: Honda"],
        "binarized": ["Vehicle No: MH12AB1234", "Brand: Tata"],
    })

    assert result["vehicle_number"] == "MH12AB1234"
    assert result["brand"] == "Honda"
