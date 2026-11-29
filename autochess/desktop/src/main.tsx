import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./index.css";
import { App } from "./App";
import { HudOverlayPage } from "./pages/HudOverlayPage";

const isHudRoute =
  window.location.hash.startsWith("#/hud") || window.location.pathname === "/hud";

createRoot(document.getElementById("root")!).render(
  <StrictMode>{isHudRoute ? <HudOverlayPage /> : <App />}</StrictMode>,
);
