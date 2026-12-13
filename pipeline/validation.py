
import math
from numbers import Real

from pipeline.features import BASE_FEATURES


def validate_input(data):

    for feature in BASE_FEATURES:

        if feature not in data:
            raise ValueError(
                f"Missing feature: {feature}"
            )

        value = data[feature]

        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
        ):
            raise ValueError(
                f"{feature} must be a finite number"
            )

        if value < 0:
            raise ValueError(
                f"{feature} cannot be negative"
            )

        if value > 1_000_000:
            raise ValueError(
                f"{feature} exceeds input limit"
            )

    if data["daily_demand"] <= 0:
        raise ValueError(
            "daily_demand must be greater than zero"
        )

    if not 1 <= data["lead_time_days"] <= 365:
        raise ValueError(
            "lead_time_days must be between 1 and 365"
        )

    if data["lead_time_days"] % 1 != 0:
        raise ValueError(
            "lead_time_days must be an integer"
        )

    return True
