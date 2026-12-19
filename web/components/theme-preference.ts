export const themeKey = "khaslana-theme";

export const themeBootstrap = `
  try {
    if (localStorage.getItem(${JSON.stringify(themeKey)}) === "light") {
      document.documentElement.dataset.theme = "light";
    }
  } catch {}
`;
