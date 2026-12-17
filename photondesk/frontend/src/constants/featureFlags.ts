/**
 * Feature flags read from Vite environment variables.
 *
 * Using functions (rather than module-level constants) so that
 * `vi.stubEnv(...)` in tests takes effect at call-time.
 */

/** Live-trading entry points (ActivityBar button + Command Palette item).
 *  Enabled by default; set VITE_PHOTONDESK_LIVE to "off" to hide them.
 *  Other explicit values remain disabled. */
export const liveTradingEnabled = (): boolean => {
  const setting = import.meta.env.VITE_PHOTONDESK_LIVE;
  return setting === undefined || setting === "on";
};
