"use client";

import { useSyncExternalStore } from "react";
import { flushSync } from "react-dom";
import { Moon, Sun } from "lucide-react";
import { themeKey } from "./theme-preference";

const themeEvent = "khaslana-theme-change";
let activeTransition: ViewTransition | undefined;

function getTheme() {
  return document.documentElement.dataset.theme === "light" ? "light" : "dark";
}

function subscribe(onChange: () => void) {
  function syncStorage(event: StorageEvent) {
    if (event.key !== themeKey && event.key !== null) return;
    document.documentElement.dataset.theme = event.newValue === "light" ? "light" : "dark";
    onChange();
  }
  window.addEventListener(themeEvent, onChange);
  window.addEventListener("storage", syncStorage);
  return () => {
    window.removeEventListener(themeEvent, onChange);
    window.removeEventListener("storage", syncStorage);
  };
}

export function ThemeToggle() {
  const theme = useSyncExternalStore(subscribe, getTheme, () => "dark");
  const nextTheme = theme === "dark" ? "light" : "dark";
  const Icon = theme === "dark" ? Sun : Moon;
  const label = `Switch to ${nextTheme} mode`;

  function toggle() {
    function applyTheme() {
      document.documentElement.dataset.theme = nextTheme;
      try {
        localStorage.setItem(themeKey, nextTheme);
      } catch {
        // The switch still works for this page if browser storage is unavailable.
      }
      window.dispatchEvent(new Event(themeEvent));
    }

    if (!document.startViewTransition || matchMedia("(prefers-reduced-motion: reduce)").matches) {
      applyTheme();
      return;
    }

    activeTransition?.skipTransition();
    const transition = document.startViewTransition(() => flushSync(applyTheme));
    activeTransition = transition;
    const clearTransition = () => {
      if (activeTransition === transition) activeTransition = undefined;
    };
    void transition.finished.then(clearTransition, clearTransition);
  }

  return <button type="button" className="theme-toggle" aria-label={label} title={label} onClick={toggle}>
    <Icon size={17} strokeWidth={1.7} />
  </button>;
}
