# Ocean: errors

Every error sesmax-ocean raises is a `SesmaxOceanError`, named by what failed. Each is also a `ValueError`, and an unknown name is a `KeyError` too, so code that catches the built-in exceptions keeps working.

::: sesmax_ocean.errors
