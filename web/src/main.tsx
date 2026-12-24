import { render } from "preact";
import { App } from "./app";
import { applyColors, cachedColors } from "./lib/theme";
// Self-hosted, bundled into dist: the UI never asks the network for a face.
import "@fontsource-variable/open-sans";
import "./styles.css";

// Before the first paint: the colours this browser last saw. The set from the
// server replaces them as soon as /api/settings answers.
applyColors(cachedColors());

const root = document.getElementById("app");
if (root) render(<App />, root);
