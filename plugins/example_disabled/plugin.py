"""A minimal, working plugin. Switched off by the DISABLED file next to it.

Copy this folder, drop the DISABLED file, and you have a plugin.
"""


def setup(registry):
    @registry.scheduler("example_linear")
    def example_linear(steps: int, sigma_min: float, sigma_max: float):
        """A schedule that walks linearly from sigma_max down to sigma_min."""
        if steps < 2:
            return [sigma_max, 0.0]
        span = sigma_max - sigma_min
        return [
            sigma_max - span * (i / (steps - 1)) for i in range(steps)
        ] + [0.0]

    @registry.ui_panel("example_panel")
    def example_panel():
        return {
            "title": "Example",
            "tab": "txt2img",
            "fields": [
                {"name": "greeting", "type": "text", "default": "hello"},
            ],
        }
