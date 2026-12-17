/// <reference types="vite/client" />
/// <reference types="vite-plugin-pwa/client" />

interface ImportMetaEnv {
  /** Set to "on" to enable live-trading entry points (ActivityBar + Command Palette).
   *  Unset enables them by default; "off" or any other explicit value disables them. */
  readonly VITE_PHOTONDESK_LIVE?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
