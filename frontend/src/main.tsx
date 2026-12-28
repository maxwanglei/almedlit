import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import { registerPreloadErrorHandler } from "./lib/preloadErrorRecovery";
import "@fontsource/inter/400.css";
import "@fontsource/inter/500.css";
import "@fontsource/inter/600.css";
import "@fontsource/inter/700.css";
import "@fontsource/jetbrains-mono/400.css";
import "@fontsource/jetbrains-mono/500.css";
import "@fontsource/jetbrains-mono/700.css";
import "./ui/aether-reset.css";
import "./ui/aether-tokens.css";
import "./ui/aether-primitives.css";
import "./styles.css";
import "./ui/aether-shell.css";
import "./ui/aether-flagship.css";
import "./ui/aether-index.css";
import "./ui/aether-consoles.css";
import "./ui/aether-workbench.css";

const unregisterPreloadErrorHandler = registerPreloadErrorHandler();
if (import.meta.hot) {
  import.meta.hot.dispose(unregisterPreloadErrorHandler);
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
