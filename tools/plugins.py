"""
Plugin system — user-installable custom tools.
Our addition: not in Rust project (which has a more complex plugin system).

Simple approach: plugins are Python files in ~/.agent/plugins/
Each file defines a function and a PLUGIN_SPEC dict.

Example plugin (my_tool.py):
    PLUGIN_SPEC = {
        "name": "my_tool",
        "description": "Does something custom",
        "schema": {
            "type": "object",
            "properties": {"input": {"type": "string"}},
            "required": ["input"]
        }
    }

    def run(input: str) -> str:
        return f"Custom result: {input}"
"""

import importlib.util
import json
from dataclasses import dataclass, field
from pathlib import Path


PLUGINS_DIR = Path.home() / ".agent" / "plugins"


@dataclass
class Plugin:
    name:        str
    description: str
    schema:      dict
    module_path: str
    _module      = None   # loaded on first use

    def execute(self, input_dict: dict) -> str:
        if self._module is None:
            spec   = importlib.util.spec_from_file_location(self.name, self.module_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self._module = module

        if not hasattr(self._module, "run"):
            raise RuntimeError(f"Plugin '{self.name}' has no run() function")

        result = self._module.run(**input_dict)
        return str(result) if result is not None else "(no output)"


class PluginRegistry:
    """
    Manages user-installed plugins.
    Loads from ~/.agent/plugins/ directory.
    """

    def __init__(self):
        self._plugins: dict[str, Plugin] = {}

    def load_all(self) -> list[str]:
        """Scan plugins dir and load all valid plugins."""
        if not PLUGINS_DIR.exists():
            return []

        loaded = []
        for py_file in PLUGINS_DIR.glob("*.py"):
            try:
                plugin = self._load_plugin(py_file)
                if plugin:
                    self._plugins[plugin.name] = plugin
                    loaded.append(plugin.name)
            except Exception as e:
                print(f"[plugins] Failed to load {py_file.name}: {e}")

        return loaded

    def _load_plugin(self, path: Path) -> Plugin | None:
        """Load a plugin from a Python file."""
        spec   = importlib.util.spec_from_file_location(path.stem, str(path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        plugin_spec = getattr(module, "PLUGIN_SPEC", None)
        if not plugin_spec:
            return None

        return Plugin(
            name        = plugin_spec["name"],
            description = plugin_spec.get("description", ""),
            schema      = plugin_spec.get("schema", {"type": "object", "properties": {}}),
            module_path = str(path),
        )

    def get(self, name: str) -> Plugin | None:
        return self._plugins.get(name)

    def all_plugins(self) -> list[Plugin]:
        return list(self._plugins.values())

    def install(self, source_path: str) -> str:
        """Copy a plugin file to the plugins directory."""
        src = Path(source_path).expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(f"Plugin file not found: {source_path}")
        if src.suffix != ".py":
            raise ValueError("Plugin must be a .py file")

        PLUGINS_DIR.mkdir(parents=True, exist_ok=True)
        dst = PLUGINS_DIR / src.name
        dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

        # try to load it
        plugin = self._load_plugin(dst)
        if not plugin:
            dst.unlink()
            raise ValueError(f"Plugin file has no PLUGIN_SPEC — not a valid plugin")

        self._plugins[plugin.name] = plugin
        return f"Installed plugin '{plugin.name}' from {src.name}"

    def uninstall(self, name: str) -> str:
        """Remove a plugin."""
        plugin = self._plugins.get(name)
        if not plugin:
            return f"Plugin '{name}' not found"

        path = Path(plugin.module_path)
        if path.exists():
            path.unlink()

        del self._plugins[name]
        return f"Uninstalled plugin '{name}'"

    def format_list(self) -> str:
        if not self._plugins:
            return (
                "No plugins installed.\n"
                f"Install by placing .py files in: {PLUGINS_DIR}\n"
                "Or use: /plugin install <path>"
            )
        lines = [f"Installed plugins ({len(self._plugins)}):"]
        for p in self._plugins.values():
            lines.append(f"  • {p.name}: {p.description[:60]}")
        return "\n".join(lines)


# Global plugin registry
_global_plugins: PluginRegistry | None = None


def get_plugin_registry() -> PluginRegistry:
    global _global_plugins
    if _global_plugins is None:
        _global_plugins = PluginRegistry()
        _global_plugins.load_all()
    return _global_plugins
