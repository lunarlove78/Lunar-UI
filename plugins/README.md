# Plugins

Lunar has no extensions tab and no installer, on purpose. A plugin is a folder
you drop in here.

```
plugins/
  my_plugin/
    plugin.py        <- required
    ...anything else you need
```

`plugin.py` must define one module-level function:

```python
def setup(registry):
    ...
```

It is called once at server start. A plugin that raises on import or in
`setup()` is logged and skipped, and anything it managed to register is rolled
back: a broken plugin can never take Lunar down.

## Registries

`registry` exposes one decorator per extension point:

| Decorator | Registry | For |
| --- | --- | --- |
| `registry.model_arch(name)` | `model_archs` | new model families |
| `registry.sampler(name)` | `samplers` | samplers |
| `registry.scheduler(name)` | `schedulers` | sigma schedules |
| `registry.script(name)` | `scripts` | txt2img / img2img scripts (X/Y/Z plot and friends) |
| `registry.ui_panel(name)` | `ui_panels` | extra UI panels |
| `registry.api_route(name)` | `api_routes` | extra REST routes |

```python
def setup(registry):
    @registry.sampler("euler_smooth")
    def euler_smooth(model, x, sigmas, **kwargs):
        ...

    @registry.ui_panel("euler_smooth_options")
    def panel():
        return {"title": "Euler Smooth", "fields": [...]}
```

Pass `replace=True` to override something that already exists. Without it,
registering a name twice raises, and your plugin is skipped.

## Disabling one

Rename the folder with a leading `_`, or drop an empty file called `DISABLED`
inside it. `example_disabled/` in this folder is a working minimal plugin kept
switched off; copy it as a starting point.

## Phase 1 note

The registries exist and are populated at start-up, but nothing consumes them
yet. ControlNet, MultiDiffusion and IP-Adapter ship as plugins in phase 6.
