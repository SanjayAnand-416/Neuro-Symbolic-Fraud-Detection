from localization.interval_decoder import IntervalDecoder


def test_timestamp_conversion_maps_last_index_to_reference_day():
    start, end = IntervalDecoder.convert_to_timestamps(0, 119, "2025-06-30", 120)
    assert start == "2025-03-03"
    assert end == "2025-06-30"
